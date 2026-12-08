#!/usr/bin/env python3
"""ALS assembly trainer.

Projects each assembly step onto the table and uses Edge Impulse models
(.eim) on webcam frames to confirm the step was done before moving on.

Keys:  N / Space / Enter / ->  next or check     B / <-  previous step
       R  restart unit    S  skip check (if allowed)    D  debug view
       Ctrl+Q  quit (Esc also quits when windowed)
"""
import argparse
import csv
import json
import logging
import logging.handlers
import os
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np
import yaml

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera import Camera, crop, find_work_box  # noqa: E402
from eim_runner import EimError, EimRunner, score  # noqa: E402
from media import Player  # noqa: E402

log = logging.getLogger("trainer")

WHITE, GREY, DIM = (235, 235, 235), (150, 150, 150), (95, 95, 95)
GREEN, RED, AMBER, BLACK = (40, 220, 70), (245, 60, 50), (255, 180, 0), (0, 0, 0)
FONT_FILES = {
    True: ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
    False: ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
}
DEFAULT_HINT = {"key": "Press N when done", "key_check": "Press N to check", "auto_check": ""}


# ---------------------------------------------------------------- config
def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    root = os.path.dirname(os.path.abspath(path))
    cfg["_root"] = root
    models = {k: os.path.join(root, v) for k, v in (cfg.get("models") or {}).items()}
    cfg["models"] = models
    defaults = {"pass_label": "OK", "fail_label": "NO", "min_confidence": 0.6, "samples": 3, "required": 2,
                "sample_gap_ms": 150, "capture_delay_ms": 400, "interval_ms": 1000, "start_delay_ms": 1500}
    defaults.update(cfg.get("check_defaults") or {})
    problems, steps = [], []
    for i, raw in enumerate(cfg.get("steps") or [], 1):
        s = dict(raw)
        s.setdefault("title", f"Step {i}")
        items = []
        for m in s.get("media") or []:
            m = {"file": m} if isinstance(m, str) else dict(m)
            m["file"] = os.path.join(root, m["file"])
            if not m["file"].lower().endswith(".gif"):
                m.setdefault("hold_ms", 2000)
            if not os.path.isfile(m["file"]):
                problems.append(f"step {i}: media file not found: {m['file']}")
            items.append(m)
        if not items:
            problems.append(f"step {i}: no media")
        s["media"] = items
        s.setdefault("advance", "key")
        if s["advance"] not in DEFAULT_HINT:
            problems.append(f"step {i}: advance must be key, key_check or auto_check")
        if s["advance"] != "key":
            chk = dict(defaults)
            chk.update(s.get("check") or {})
            for k in ("pass_label", "fail_label"):
                if isinstance(chk.get(k), bool):
                    problems.append(f"step {i}: put quotes around {k} in config.yaml (YAML reads NO as false)")
            if chk.get("model") not in models:
                problems.append(f"step {i}: model '{chk.get('model')}' is not listed under models:")
            if chk.get("reject") is not None:
                # reject: a second model that must NOT see its label (e.g. ALS8 still sees the battery cable)
                rej = {"label": "OK", "max": 0.4}
                rej.update(chk["reject"] if isinstance(chk["reject"], dict) else {"model": chk["reject"]})
                if rej.get("model") not in models:
                    problems.append(f"step {i}: reject model '{rej.get('model')}' is not listed under models:")
                if isinstance(rej.get("label"), bool):
                    problems.append(f"step {i}: put quotes around the reject label in config.yaml")
                chk["reject"] = rej
            if int(chk["required"]) > int(chk["samples"]):
                problems.append(f"step {i}: check required ({chk['required']}) is more than samples ({chk['samples']})")
            s["check"] = chk
        else:
            s.pop("check", None)
        steps.append(s)
    if not steps:
        problems.append("no steps defined")
    cfg["steps"] = steps
    return cfg, problems


# ---------------------------------------------------------------- models
class Models:
    """Keeps a small, rolling set of .eim processes running.

    The NPU (FastRPC to the CDSP) accepts only ~7 client processes at once, so
    we run just the models of the next few steps plus 'pinned' ones, started
    one at a time (parallel starts also contend for the NPU), with retries.
    """

    def __init__(self, paths, log_dir, pinned=()):
        self.paths, self.log_dir, self.pinned = paths, log_dir, [p for p in pinned if p in paths]
        self.runners, self.status, self._events, self._want = {}, {}, {}, []
        self._cv = threading.Condition()
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="models", daemon=True)
        self._thread.start()

    def want(self, names):
        """Keep exactly these models (priority order) plus the pinned ones; stop the rest."""
        names = list(dict.fromkeys([n for n in names if n in self.paths] + self.pinned))
        with self._cv:
            self._want = names
            for n in list(self.status):
                if n not in names:
                    r = self.runners.pop(n, None)
                    self.status.pop(n, None)
                    self._events.pop(n).set()      # wake anyone waiting; wait() then raises
                    if r:
                        log.info("stopping model %s", n)
                        threading.Thread(target=r.stop, daemon=True).start()
            for n in names:
                if n not in self.status:
                    self.status[n] = "loading"
                    self._events[n] = threading.Event()
            self._cv.notify_all()

    def snapshot(self):
        with self._cv:
            return dict(self.status)

    def _loop(self):
        while True:
            with self._cv:
                while not self._stopped and not [n for n in self._want if n in self.status and n not in self.runners
                                                 and self.status[n] == "loading"]:
                    self._cv.wait()
                if self._stopped:
                    return
                name = next(n for n in self._want if self.status.get(n) == "loading" and n not in self.runners)
            runner, err = self._start(name)
            with self._cv:
                wanted = not self._stopped and name in self._want and name in self.status
                if wanted:
                    if runner:
                        self.runners[name], self.status[name] = runner, "ready"
                    else:
                        self.status[name] = f"error: {err}"
                    self._events[name].set()
            if runner and not wanted:   # no longer wanted, or the app is shutting down
                runner.stop()

    def _start(self, name, attempts=3):
        err = None
        for attempt in range(1, attempts + 1):
            if self._stopped:
                break
            r = EimRunner(name, self.paths[name], self.log_dir)
            try:
                t0 = time.time()
                r.start()
                # The first inference prepares the NPU graph (2-20 s); do it now, not on the first check.
                w, h = r.input_size
                r.classify(np.zeros((max(h, 1), max(w, 1), 3), np.uint8))
                log.info("%s ready in %.1fs", name, time.time() - t0)
                return r, None
            except Exception as exc:
                err = str(exc)
                log.warning("model %s start attempt %d failed: %s", name, attempt, exc)
                r.stop()
                time.sleep(2)
        log.error("model %s failed to start: %s", name, err)
        return None, err

    def wait(self, name, timeout=180):
        with self._cv:
            ev = self._events.get(name)
        if ev is None:
            raise EimError(f"model {name} is not loaded for this step")
        ev.wait(timeout)
        with self._cv:
            if name in self.runners:
                return self.runners[name]
            raise EimError(f"{name} {self.status.get(name, 'was unloaded')}")

    def stop(self, timeout=30):
        with self._cv:
            self._stopped = True
            runners = list(self.runners.values())
            self.runners.clear()
            self._cv.notify_all()
        for r in runners:
            r.stop()
        # A model still starting would be left running without us: let it come up, then stop it cleanly.
        self._thread.join(timeout)


# ---------------------------------------------------------------- checker
def annotate(img_rgb, result, passed, width=300):
    img = img_rgb.copy()
    for b in result.get("bounding_boxes") or []:
        col = (40, 220, 70) if b.get("label") == "OK" else (245, 60, 50)
        x, y, w, h = (int(b.get(k, 0)) for k in ("x", "y", "width", "height"))
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.putText(img, f"{b.get('label')} {float(b.get('value', 0)):.2f}", (x + 2, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    s = width / img.shape[1]
    img = cv2.resize(img, (width, int(img.shape[0] * s)))
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (40, 220, 70) if passed else (245, 60, 50), 3)
    return img


class Checker(threading.Thread):
    """Runs one check at a time: grab N fresh frames, run the model, vote."""

    def __init__(self, camera, models, results, capture_dir, save_mode, roi=None, ref_size=(1280, 720)):
        super().__init__(name="checker", daemon=True)
        self.camera, self.models, self.results = camera, models, results
        self.capture_dir, self.save_mode = capture_dir, save_mode
        self.roi, self.ref_size = roi, ref_size
        self.jobs = queue.Queue()

    def submit(self, job):
        self.jobs.put(job)

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            t0 = time.time()
            try:
                res = self._check(job)
            except Exception as exc:
                log.warning("check %s failed: %s", job["model"], exc)
                res = {"passed": False, "error": str(exc), "ok": 0.0, "no": 0.0, "passes": 0, "samples": 0}
            res["job"], res["ms"] = job, int((time.time() - t0) * 1000)
            self.results.put(res)

    def _check(self, job):
        chk = job["check"]
        runner = self.models.wait(chk["model"])
        rej = chk.get("reject")
        rej_runner = self.models.wait(rej["model"]) if rej else None
        n, need = int(chk["samples"]), int(chk["required"])
        t = job["not_before"]
        if t > time.time():
            time.sleep(t - time.time())
        passes, best_ok, best_no, first, shown, done = 0, 0.0, 0.0, None, None, 0
        rej_max = 0.0
        model_ms = []

        def ms(r):
            tm = r.last_timing or {}
            return sum(v for k, v in tm.items() if k in ("dsp", "classification") and isinstance(v, (int, float)))

        for i in range(n):
            frame = self.camera.frame_after(t, timeout=3)
            if frame is None:
                raise RuntimeError(f"camera: {self.camera.error or 'no frame'}")
            frame = crop(frame, self.roi, self.ref_size)
            if first is None:
                first = frame
            result, img = runner.classify(frame)
            spent = ms(runner)
            ok, no = score(result, chk["pass_label"], chk["fail_label"])
            good = ok >= float(chk["min_confidence"]) and ok > no
            if rej_runner:   # the same frame must not show the reject model's label
                r_ok, _ = score(rej_runner.classify(frame)[0], rej["label"], None)
                spent += ms(rej_runner)
                rej_max = max(rej_max, r_ok)
                good = good and r_ok < float(rej["max"])
            model_ms.append(spent)
            passes += int(good)
            best_ok, best_no, done = max(best_ok, ok), max(best_no, no), i + 1
            shown = (img, result, good)
            if passes >= need or passes + (n - i - 1) < need:
                break
            t = time.time() + chk["sample_gap_ms"] / 1000.0
        passed = passes >= need
        image = None
        if self.save_mode == "all" or (self.save_mode == "decisions" and (passed or job["trigger"] == "key")):
            day = time.strftime("%Y%m%d")
            os.makedirs(os.path.join(self.capture_dir, day), exist_ok=True)
            image = os.path.join(self.capture_dir, day, f"{time.strftime('%H%M%S')}_u{job['unit']}_s{job['step_no']}"
                                 f"_{chk['model']}_{'PASS' if passed else 'FAIL'}.jpg")
            cv2.imwrite(image, first)
        return {"passed": passed, "ok": best_ok, "no": best_no, "passes": passes, "samples": done,
                "model_ms": int(sum(model_ms) / len(model_ms)) if model_ms else 0,
                "reject": (rej["model"], rej_max) if rej else None,
                "preview": annotate(*shown), "image": image}


# ---------------------------------------------------------------- app
class App:
    NEXT = {pygame.K_n, pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RIGHT, pygame.K_PAGEDOWN}
    BACK = {pygame.K_b, pygame.K_LEFT, pygame.K_BACKSPACE, pygame.K_PAGEUP}

    def __init__(self, cfg, args):
        self.cfg, self.steps, root = cfg, cfg["steps"], cfg["_root"]
        disp = cfg.get("display") or {}
        self.W, self.H = disp.get("canvas", [1920, 1080])
        self.rotate = int(disp.get("rotate", 0)) % 360
        self.flip = (bool(disp.get("flip_horizontal")), bool(disp.get("flip_vertical")))
        self.fullscreen = fullscreen = bool(disp.get("fullscreen", True)) and not args.windowed

        pygame.display.init()
        pygame.font.init()
        size = (self.H, self.W) if self.rotate in (90, 270) else (self.W, self.H)
        flags = pygame.FULLSCREEN if fullscreen else 0
        try:
            self.screen = pygame.display.set_mode(size, flags | pygame.SCALED)
        except pygame.error:
            self.screen = pygame.display.set_mode(size, flags)
        pygame.display.set_caption("ALS Trainer")
        pygame.mouse.set_visible(not fullscreen)
        self.transformed = bool(self.rotate or any(self.flip))
        self.canvas = pygame.Surface((self.W, self.H)) if self.transformed else self.screen
        self._fonts, self._texts = {}, {}

        ov = cfg.get("overlay") or {}
        self.work = pygame.Rect(ov.get("work_area", [622, 534, 752, 485]))
        self.status_y = int(ov.get("status_y", 24))
        self.info_y = int(ov.get("info_y", 1060))   # centre line of the step label (left) and score (right)
        self.show_label = ov.get("show_step_label", True)
        self.show_keys = ov.get("show_key_hints", True)
        self.show_score = ov.get("show_score", True)
        tm = cfg.get("timing") or {}
        self.pass_hold = tm.get("pass_hold_ms", 1200) / 1000
        self.fail_hold = tm.get("fail_hold_ms", 2500) / 1000
        lg = cfg.get("logging") or {}
        self.allow_skip = lg.get("allow_skip", True)

        self.log_dir = os.path.join(root, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        ev_path = os.path.join(self.log_dir, "events.csv")
        new = not os.path.exists(ev_path)
        self._ev_fh = open(ev_path, "a", newline="")
        self._ev = csv.writer(self._ev_fh)
        if new:
            self._ev.writerow(["time", "unit", "step", "title", "event", "model", "trigger", "result",
                               "ok_conf", "no_conf", "passes", "samples", "ms", "image", "note"])

        cam = dict(cfg.get("camera") or {})
        if args.fake_camera:
            cam["device"] = "fake"
        self.camera = Camera(cam.get("device", 0), int(cam.get("width", 1280)), int(cam.get("height", 720)),
                             int(cam.get("fps", 30)), cam.get("fourcc", "MJPG")).start()
        rt = cfg.get("runtime") or {}
        self.model_window = int(rt.get("model_window", 3))
        self.models = Models(cfg["models"], self.log_dir, rt.get("pinned_models", ["ALS1"]))
        self.results = queue.Queue()
        self.roi = cam.get("roi")
        self.cam_size = (int(cam.get("width", 1280)), int(cam.get("height", 720)))
        ref = cam.get("roi_reference") or {}
        self.roi_ref_size, self.roi_ref_box = ref.get("size", [418, 280]), ref.get("box", [4, 16, 406, 264])
        self.calib_file = os.path.join(root, "calibration.json")
        try:
            with open(self.calib_file) as f:
                self.roi = json.load(f)["roi"]
            log.info("camera crop from calibration.json: %s", self.roi)
        except (OSError, ValueError, KeyError):
            pass
        self.calib = None
        self.checker = Checker(self.camera, self.models, self.results, os.path.join(root, "captures"),
                               lg.get("save_captures", "decisions"), self.roi, self.cam_size)
        self.checker.start()

        self.cmd_file = os.path.join(root, "control.cmd")
        self._cmd_t = 0.0
        try:
            os.remove(self.cmd_file)  # ignore commands left from a previous run
        except OSError:
            pass
        self.debug = args.debug
        self.last_preview = self.last_preview_np = None
        self.last_text = ""
        self._cam_surf, self._cam_t = None, 0.0
        self.running = True
        self.exit_code = 0
        self.player = None
        self.token = 0
        self.unit = 1
        self.unit_started = time.time()
        self.go_to(max(0, min(len(self.steps) - 1, args.start_step - 1)))

    # ------------------------------------------------------------ helpers
    def font(self, size, bold=True):
        key = (size, bold)
        if key not in self._fonts:
            path = next((p for p in FONT_FILES[bold] if os.path.exists(p)), None)
            self._fonts[key] = pygame.font.Font(path, size)
        return self._fonts[key]

    def text(self, s, size, color, bold=True, max_w=None):
        key = (s, size, color, bold, max_w)
        surf = self._texts.get(key)
        if surf is None:
            sz = size
            surf = self.font(sz, bold).render(s, True, color)
            while max_w and surf.get_width() > max_w and sz > 14:
                sz -= 2
                surf = self.font(sz, bold).render(s, True, color)
            if len(self._texts) > 300:
                self._texts.clear()
            self._texts[key] = surf
        return surf

    def event(self, kind, model="", trigger="", result="", res=None, note=""):
        r = res or {}
        step_no = self.idx + 1 if self.step else ""
        title = self.step["title"] if self.step else ""
        if res and "job" in res:
            step_no, title = res["job"]["step_no"], res["job"]["title"]
        self._ev.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.unit, step_no, title, kind, model, trigger,
                           result, f"{r.get('ok', '')}"[:5], f"{r.get('no', '')}"[:5], r.get("passes", ""),
                           r.get("samples", ""), r.get("ms", ""), r.get("image") or "", note])
        self._ev_fh.flush()

    # ------------------------------------------------------------ flow
    def go_to(self, idx):
        if self.player:
            self.player.close()
            self.player = None
        self.token += 1
        self.idx = idx
        self.phase, self.phase_until = "run", 0.0
        self.pending = None          # trigger of the check in flight ("auto"/"key") or None
        self.note = None             # (text, colour) shown instead of the hint
        self.score = None            # last check result of this step (shown bottom right)
        self.dirty = True
        self.models.want(self.upcoming_models(idx))
        if idx >= len(self.steps):
            self.step = None
            dur = time.time() - self.unit_started
            self.event("UNIT_DONE", note=f"{dur:.0f}s")
            log.info("unit %d complete in %.0fs", self.unit, dur)
            return
        self.step = self.steps[idx]
        chk = self.step.get("check")
        self.next_auto_at = time.time() + (chk["start_delay_ms"] / 1000 if chk else 0)
        log.info("step %d/%d: %s", idx + 1, len(self.steps), self.step["title"])
        self.event("STEP")
        self.player = Player(self.step["media"], (self.W, self.H), on_enter=self._media_enter)

    def upcoming_models(self, idx):
        """Models of the next `model_window` checked steps from idx on, wrapping into the next unit."""
        out, n = [], len(self.steps)
        for k in range(n):
            chk = self.steps[(idx + k) % n].get("check") or {}
            for m in (chk.get("model"), (chk.get("reject") or {}).get("model")):
                if m and m not in out:
                    out.append(m)
            if len(out) >= self.model_window:
                break
        return out

    def _on_media_index(self):
        chk = self.step.get("check") if self.step else None
        if chk and self.step["advance"] == "auto_check" and chk.get("on_media") is not None:
            return int(chk["on_media"])
        return None

    def _media_enter(self, player, index):
        if self.phase == "run" and self._on_media_index() == index and self.request_check("auto"):
            player.hold = True

    def request_check(self, trigger):
        if self.pending or not self.step or "check" not in self.step:
            return False
        chk = self.step["check"]
        self.pending = trigger
        self.dirty = True
        self.checker.submit({"token": self.token, "unit": self.unit, "step_no": self.idx + 1,
                             "title": self.step["title"], "model": chk["model"], "trigger": trigger,
                             "check": chk, "not_before": time.time() + chk["capture_delay_ms"] / 1000})
        return True

    def handle_result(self, res):
        job = res["job"]
        if job["token"] != self.token:
            # The step changed while this check was running (its model may have been stopped mid-run).
            log.info("step %s %s: %s result discarded (step changed)", job["step_no"], job["trigger"], job["model"])
            return
        trigger = "key" if self.pending == "key" else job["trigger"]   # N pressed while it ran counts as N
        verdict = "ERROR" if res.get("error") else ("PASS" if res["passed"] else "FAIL")
        rj = res.get("reject")
        rj_txt = f"{rj[0]} {rj[1]:.2f}" if rj else ""          # gate model's best score, e.g. "ALS8 0.88"
        self.event("CHECK", job["model"], trigger, verdict, res, res.get("error") or rj_txt)
        if res.get("preview") is not None:
            p = self.last_preview_np = res["preview"]
            self.last_preview = pygame.image.frombuffer(p.tobytes(), (p.shape[1], p.shape[0]), "RGB")
        self.last_text = (f"{job['model']} {verdict}  OK {res['ok']:.2f} / NO {res['no']:.2f}  "
                          + (f"gate {rj_txt}  " if rj else "")
                          + f"{res['passes']}/{res['samples']}  model {res.get('model_ms', 0)} ms  check {res['ms']} ms")
        log.info("step %s %s: %s", job["step_no"], trigger, self.last_text + (f" {res['error']}" if res.get("error") else ""))
        self.score = res
        self.pending = None
        self.dirty = True
        if self.player:
            self.player.hold = False
        now = time.time()
        gap = self.step["check"]["interval_ms"] / 1000
        if res["passed"]:
            self.phase, self.phase_until = "pass", now + self.pass_hold
        elif trigger == "key":
            self.phase, self.phase_until = "fail", now + self.fail_hold
            self.note = (f"Check error: {res['error']}" if res.get("error") else
                         self.step.get("fail_message", "Not detected - please repeat this step"), RED)
            self.next_auto_at = self.phase_until + gap      # auto steps resume checking after the message
        else:
            self.next_auto_at = now + (max(gap, 3.0) if res.get("error") else gap)
            self.note = (f"Check error: {res['error']}", RED) if res.get("error") else None

    def on_next(self):
        if self.step is None:
            self.unit += 1
            self.unit_started = time.time()
            self.go_to(0)
            return
        if self.phase == "pass":
            self.go_to(self.idx + 1)
            return
        if self.phase == "fail":
            return
        adv = self.step["advance"]
        if adv == "key":
            self.go_to(self.idx + 1)
            return
        # Check steps: N checks now (auto steps also check on their own). A failed N check shows the
        # step's fail message; a passed one moves on.
        if self.pending == "auto":
            self.pending = "key"         # a check is already running: report its result like an N press
            self.dirty = True
            return
        k = self._on_media_index()
        if self.request_check("key") and k is not None:
            if self.player.index != k:
                self.player.jump(k)      # the photo is taken on the configured image (e.g. image 2)
            self.player.hold = True

    def on_key(self, key, mods=0):
        if (key == pygame.K_q and mods & pygame.KMOD_CTRL) or (key == pygame.K_ESCAPE and not self.fullscreen):
            self.running = False
        elif key == pygame.K_d:
            self.debug = not self.debug
            self.dirty = True
        elif key in self.NEXT:
            self.on_next()
        elif key in self.BACK:
            self.go_to(max(0, self.idx - 1))
        elif key == pygame.K_r:
            self.unit_started = time.time()
            self.event("RESTART")
            self.go_to(0)
        elif key == pygame.K_s and self.allow_skip and self.step and "check" in self.step:
            self.event("SKIP", self.step["check"]["model"], "key", "SKIP")
            self.go_to(self.idx + 1)
        elif key == pygame.K_c and not self.calib:
            self.calib = {"capture_at": time.time() + 1.0}
            self.event("CALIBRATE")
            self.dirty = True

    # ------------------------------------------------------------ camera calibration
    def update_calibration(self, now):
        """Returns True while the calibration pattern is on screen (normal flow paused)."""
        c = self.calib
        if "result" in c:
            if now >= c["until"]:
                self.calib = None
                self.dirty = True
            return False
        if now < c["capture_at"]:
            return True
        frame, stamp = self.camera.latest()
        if frame is None or stamp < c["capture_at"]:
            if now > c["capture_at"] + 3:
                c.update(result=("Calibration failed: no camera frame", RED), until=now + 4)
                self.dirty = True
            return True
        c.update(result=self.calibrate_from(frame), until=now + 5)
        self.dirty = True
        return False

    def calibrate_from(self, frame):
        """Find the projected work box and place the crop around it the way the training crops were."""
        out = os.path.join(self.cfg["_root"], "captures")
        os.makedirs(out, exist_ok=True)
        rx, ry, rw, rh = self.roi_ref_box
        box = find_work_box(frame, aspect=rw / rh)
        if not box:
            cv2.imwrite(os.path.join(out, "calibration.jpg"), frame)
            self.event("CALIBRATE_FAIL")
            return ("Calibration failed: the camera cannot find the work box", RED)
        fh, fw = frame.shape[:2]
        sx, sy = box[2] / rw, box[3] / rh
        x0, y0 = box[0] - rx * sx, box[1] - ry * sy
        x1, y1 = x0 + self.roi_ref_size[0] * sx, y0 + self.roi_ref_size[1] * sy
        edge = (min(box[0], box[1]) <= 2 or box[0] + box[2] >= fw - 2 or box[1] + box[3] >= fh - 2
                or x0 < 0 or y0 < 0 or x1 > fw or y1 > fh)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
        kx, ky = self.cam_size[0] / fw, self.cam_size[1] / fh
        roi = [int(round(x0 * kx)), int(round(y0 * ky)), int(round((x1 - x0) * kx)), int(round((y1 - y0) * ky))]
        self.roi = self.checker.roi = roi
        with open(self.calib_file, "w") as f:
            json.dump({"roi": roi, "box": list(box), "frame": [fw, fh], "edge": edge,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        dbg = frame.copy()
        cv2.rectangle(dbg, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 255, 0), 2)
        cv2.rectangle(dbg, (int(x0), int(y0)), (int(x1), int(y1)), (0, 180, 255), 2)
        cv2.imwrite(os.path.join(out, "calibration.jpg"), dbg)
        log.info("calibrated: work box %s -> camera crop %s%s", box, roi, " (box at frame edge)" if edge else "")
        self.event("CALIBRATED", note=f"crop {roi} box {list(box)}")
        if edge:
            return ("Calibrated, but the work box is at the edge of the camera view - re-aim the camera", AMBER)
        return (f"Camera calibrated - crop {roi[2]}x{roi[3]} at {roi[0]},{roi[1]}", GREEN)

    def poll_commands(self, now):
        """Remote control: write words to <app>/control.cmd, e.g.  echo next > ~/als-trainer/control.cmd
        next | back | restart | skip | debug | calibrate | snap | step:N | quit (restart app) | stop"""
        if now - self._cmd_t < 0.25:
            return
        self._cmd_t = now
        try:
            with open(self.cmd_file) as f:
                words = f.read().split()
            os.remove(self.cmd_file)
        except OSError:
            return
        keys = {"next": pygame.K_n, "back": pygame.K_b, "restart": pygame.K_r, "skip": pygame.K_s, "debug": pygame.K_d,
                "calibrate": pygame.K_c}
        for w in words:
            log.info("remote command: %s", w)
            if w in keys:
                self.on_key(keys[w])
            elif w in ("quit", "stop"):   # quit: restart (reloads code); stop: end the session
                self.exit_code = 10 if w == "stop" else 0
                self.running = False
            elif w.startswith("step:") and w[5:].isdigit():
                self.go_to(max(0, min(len(self.steps) - 1, int(w[5:]) - 1)))
            elif w == "snap":
                out = os.path.join(self.cfg["_root"], "captures")
                os.makedirs(out, exist_ok=True)
                self.render(now)
                pygame.image.save(self.canvas, os.path.join(out, "screen.png"))
                frame, _ = self.camera.latest()
                if frame is not None:
                    cv2.imwrite(os.path.join(out, "camera.jpg"), frame)
                    cv2.imwrite(os.path.join(out, "camera_roi.jpg"), crop(frame, self.roi, self.cam_size))
                if self.last_preview_np is not None:  # what the model saw on the last check, with its boxes
                    cv2.imwrite(os.path.join(out, "last_check.jpg"), cv2.cvtColor(self.last_preview_np, cv2.COLOR_RGB2BGR))

    def update(self, now):
        self.poll_commands(now)
        while True:
            try:
                self.handle_result(self.results.get_nowait())
            except queue.Empty:
                break
        if self.calib and self.update_calibration(now):
            return
        if self.step is None:
            return
        if self.phase == "pass" and now >= self.phase_until:
            self.go_to(self.idx + 1)
            return
        if self.phase == "fail" and now >= self.phase_until:
            self.phase, self.note = "run", None
            self.player.restart()
            self.dirty = True
        if (self.phase == "run" and self.step["advance"] == "auto_check" and self._on_media_index() is None
                and not self.pending and now >= self.next_auto_at):
            self.request_check("auto")
        if self.player.update(now):
            self.dirty = True

    # ------------------------------------------------------------ drawing
    def blit_center(self, surf, cx, cy):
        self.canvas.blit(surf, surf.get_rect(center=(cx, cy)))

    def render(self, now):
        c = self.canvas
        c.fill(BLACK)
        if self.calib and "result" not in self.calib:
            # calibration pattern: only the work-box outline, so the camera can find it
            pygame.draw.rect(c, WHITE, self.work, 3)
            self.blit_center(self.text("Calibrating camera...", 40, AMBER), self.work.centerx, self.status_y)
        elif self.step is None:
            self.draw_done(c)
        else:
            if self.player and self.player.surface:
                c.blit(self.player.surface, (0, 0))
            self.draw_status(c, now)
        self.draw_corners(c)
        if self.debug:
            self.draw_debug(c, now)
        if self.transformed:
            out = pygame.transform.flip(c, *self.flip) if any(self.flip) else c
            if self.rotate:
                out = pygame.transform.rotate(out, -self.rotate)
            self.screen.blit(out, (0, 0))
        pygame.display.flip()

    def draw_status(self, c, now):
        # Nothing is drawn on or around the work box while the camera may be capturing:
        # the models were trained without overlays there. Borders only show results.
        s = self.step
        maxw = 740
        border = None
        if self.calib and "result" in self.calib:
            msg = self.calib["result"]
        elif self.phase == "pass":
            border, msg = GREEN, (s.get("pass_message", "Done"), GREEN)
        elif self.phase == "fail":
            border, msg = RED, self.note
        elif self.pending == "key":
            msg = ("Checking...", AMBER)
        elif self.note:
            msg = self.note
        else:
            msg = (s.get("hint", DEFAULT_HINT[s["advance"]]), WHITE)
            chk = s.get("check") or {}
            snap, st, mname = self.models.snapshot(), "ready", None
            for m in (chk.get("model"), (chk.get("reject") or {}).get("model")):
                if m and snap.get(m, "loading") != "ready":
                    st, mname = snap.get(m, "loading"), m
                    break
            if st == "loading":
                msg = (f"Loading model {mname}...", AMBER)
            elif st != "ready":
                msg = (f"Model {mname} failed - press S to skip", RED)
        if border:
            pygame.draw.rect(c, border, self.work.inflate(16, 16), 8, border_radius=14)
        if msg and msg[0]:
            self.blit_center(self.text(msg[0], 40, msg[1], max_w=maxw), self.work.centerx,
                             int(s.get("status_y", self.status_y)))

    def draw_corners(self, c):
        # Step label bottom left, score bottom right: in the black strip under the part trays and
        # beside the work box, so the camera crop (x ~607-1381) never sees them.
        if self.show_label and self.step:
            t = self.text(f"STEP {self.idx + 1}/{len(self.steps)}   {self.step['title']}", 24, GREY, max_w=575)
            c.blit(t, t.get_rect(midleft=(16, self.info_y)))
        models = self.models.snapshot()
        failed = [n for n, st in models.items() if st.startswith("error")]
        chk = self.step.get("check") if self.step else None
        msg = None
        if failed:
            msg = (f"Model failed: {', '.join(failed)} (see logs)", RED)
        elif self.camera.error:
            msg = ("Camera not available", RED)
        elif self.show_score and chk and self.score:
            r = self.score
            col = RED if r.get("error") else (GREEN if r["passed"] else WHITE)
            rj = r.get("reject")
            msg = (f"{r['job']['model']}  OK {r['ok']:.2f}  NO {r['no']:.2f}  "
                   + (f"{rj[0]} {rj[1]:.2f}  " if rj else "")
                   + f"{r['passes']}/{r['samples']}  {r.get('model_ms', 0)} ms", col)
        elif self.show_score and chk:
            msg = (f"{chk['model']}  waiting for first check", GREY)
        if msg:
            t = self.text(msg[0], 24, msg[1], max_w=490)
            r = c.blit(t, t.get_rect(midright=(self.W - 16, self.info_y)))
            if self.pending:  # a check is running
                pygame.draw.circle(c, AMBER, (r.left - 16, r.centery), 7)
        if self.show_keys and not chk:  # the hint line sits just past the work box: keep it out of the camera crop
            keys = "N next     B back     R restart" + ("     S skip check" if self.allow_skip else "") + "     C calibrate"
            self.blit_center(self.text(keys, 22, DIM, bold=False), self.W // 2, self.H - 22)

    def draw_done(self, c):
        pygame.draw.rect(c, GREEN, self.work.inflate(16, 16), 8, border_radius=14)
        cx, cy = self.work.center
        dur = time.time() - self.unit_started
        self.blit_center(self.text("All steps complete", 60, GREEN), cx, cy - 70)
        self.blit_center(self.text(f"Unit {self.unit}   {int(dur // 60)}m {int(dur % 60):02d}s", 40, WHITE), cx, cy + 10)
        self.blit_center(self.text("Press N for the next unit", 30, GREY, bold=False), cx, cy + 80)

    def draw_debug(self, c, now):
        x0, y0, w = self.W - 500, 50, 480
        if now - self._cam_t > 0.2:
            frame, _ = self.camera.latest()
            if frame is not None:
                small = cv2.cvtColor(cv2.resize(frame, (w, int(w * frame.shape[0] / frame.shape[1]))), cv2.COLOR_BGR2RGB)
                if self.roi:  # show the region the models look at
                    s = w / self.cam_size[0]
                    x, y, rw, rh = (int(v * s) for v in self.roi)
                    cv2.rectangle(small, (x, y), (x + rw, y + rh), (255, 180, 0), 2)
                self._cam_surf = pygame.image.frombuffer(small.tobytes(), (small.shape[1], small.shape[0]), "RGB")
            self._cam_t = now
        lines = [ln for ln in [self.last_text] + [f"{n}: {st}" for n, st in sorted(self.models.snapshot().items())] if ln]
        h = (self._cam_surf.get_height() + 8 if self._cam_surf else 0) + \
            (self.last_preview.get_height() + 6 if self.last_preview else 0) + 24 * len(lines)
        panel = pygame.Surface((w + 20, h + 20), pygame.SRCALPHA)
        panel.fill((20, 20, 20, 225))
        c.blit(panel, (x0 - 10, y0 - 10))
        y = y0
        if self._cam_surf:
            c.blit(self._cam_surf, (x0, y))
            y += self._cam_surf.get_height() + 8
        if self.last_preview:
            c.blit(self.last_preview, (x0, y))
            y += self.last_preview.get_height() + 6
        for line in lines:
            c.blit(self.text(line, 18, WHITE, bold=False, max_w=w), (x0, y))
            y += 24
        self.dirty = True

    # ------------------------------------------------------------ main loop
    def run(self):
        clock = pygame.time.Clock()
        last_draw = 0.0
        while self.running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.running = False
                elif ev.type == pygame.KEYDOWN:
                    self.on_key(ev.key, ev.mod)
            now = time.time()
            self.update(now)
            if self.dirty and now - last_draw >= 1 / 30:
                self.render(now)
                self.dirty, last_draw = False, now
            clock.tick(60)
        self.shutdown()

    def shutdown(self):
        log.info("shutting down")
        if self.player:
            self.player.close()
        self.checker.submit(None)
        self.camera.stop()
        self.models.stop()
        self._ev_fh.close()
        pygame.quit()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="ALS assembly trainer")
    ap.add_argument("--config", default=os.path.join(here, "..", "config.yaml"))
    ap.add_argument("--windowed", action="store_true", help="run in a window instead of fullscreen")
    ap.add_argument("--fake-camera", action="store_true", help="use synthetic frames instead of the webcam")
    ap.add_argument("--debug", action="store_true", help="start with the debug panel visible (toggle with D)")
    ap.add_argument("--start-step", type=int, default=1)
    args = ap.parse_args()

    cfg, problems = load_config(args.config)
    log_dir = os.path.join(cfg["_root"], "logs")
    os.makedirs(log_dir, exist_ok=True)
    handlers = [logging.StreamHandler(),
                logging.handlers.RotatingFileHandler(os.path.join(log_dir, "trainer.log"), maxBytes=2_000_000, backupCount=3)]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers)
    for p in problems:
        log.error("config: %s", p)
    if problems:
        sys.exit(2)

    app = App(cfg, args)

    def stop(*_):
        app.running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, stop)   # xinit hangs up its client on shutdown: exit cleanly, closing the models
    app.run()
    sys.exit(app.exit_code)


if __name__ == "__main__":
    main()
