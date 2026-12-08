"""Minimal client for Edge Impulse .eim model files.

An .eim is a standalone Linux executable. We start it with a Unix-socket path,
then talk JSON over that socket ("hello" -> model info, "classify" -> result).
Same protocol as the official edge_impulse_linux Python SDK, without its
pip dependencies (PyAudio, etc.).
"""
import json
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("eim")


class EimError(RuntimeError):
    pass


class EimRunner:
    def __init__(self, name, model_path, log_dir=None):
        self.name = name
        self.model_path = model_path
        self.log_dir = log_dir
        self.info = None
        self.params = {}
        self._proc = None
        self._sock = None
        self._tmp = None
        self._log_fh = None
        self._msg_id = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def start(self, timeout=90):
        if not os.path.isfile(self.model_path):
            raise EimError(f"model file not found: {self.model_path}")
        if not os.access(self.model_path, os.X_OK):
            try:
                os.chmod(self.model_path, 0o755)
            except OSError as exc:
                raise EimError(f"model is not executable: {self.model_path} ({exc})")

        self._tmp = tempfile.mkdtemp(prefix=f"eim_{self.name}_")
        sock_path = os.path.join(self._tmp, "runner.sock")
        out = subprocess.DEVNULL
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            self._log_fh = open(os.path.join(self.log_dir, f"eim_{self.name}.log"), "ab")
            out = self._log_fh
        # Own session: signals sent to the app's process group (Ctrl+C, xinit's SIGHUP) must not reach
        # the model - see stop().
        self._proc = subprocess.Popen([self.model_path, sock_path], stdout=out, stderr=subprocess.STDOUT,
                                      start_new_session=True)

        deadline = time.time() + timeout
        while not os.path.exists(sock_path):
            if self._proc.poll() is not None:
                raise EimError(f"{self.name}: model process exited with code {self._proc.returncode} "
                               f"(see logs/eim_{self.name}.log)")
            if time.time() > deadline:
                raise EimError(f"{self.name}: timed out waiting for model to start")
            time.sleep(0.05)

        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(60)
        for _ in range(100):  # socket file can appear slightly before it accepts
            try:
                self._sock.connect(sock_path)
                break
            except (ConnectionRefusedError, FileNotFoundError):
                time.sleep(0.05)
        else:
            raise EimError(f"{self.name}: could not connect to model socket")

        self.info = self._send({"hello": 1})
        self.params = self.info.get("model_parameters", {})
        log.info("%s ready: %s input %sx%s, labels=%s, resize=%s", self.name,
                 self.params.get("model_type"), self.params.get("image_input_width"),
                 self.params.get("image_input_height"), self.params.get("labels"),
                 self.params.get("image_resize_mode"))
        return self.info

    def stop(self, timeout=5):
        """End the model by closing its socket: the runner then exits cleanly (code 0, ~0.2 s).
        Signals are only a fallback: on the IQ8 a model ended by SIGTERM/SIGINT/SIGKILL leaks
        ~100 MB of NPU (fastrpc) memory in the kernel, which only a reboot gives back."""
        got = self._lock.acquire(timeout=timeout)   # let a classify in flight finish first
        try:
            if self._sock:
                self._sock.close()
        except OSError:
            pass
        finally:
            if got:
                self._lock.release()
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                log.warning("%s did not exit after its socket closed; terminating it", self.name)
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        if self._log_fh:
            self._log_fh.close()
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
        self._sock = self._proc = self._log_fh = self._tmp = None

    # -------------------------------------------------------------- protocol
    def _send(self, msg):
        if not self._sock:
            raise EimError(f"{self.name}: not started")
        with self._lock:
            self._msg_id += 1
            msg["id"] = self._msg_id
            self._sock.sendall(json.dumps(msg).encode("utf-8"))
            buf = bytearray()
            while True:
                chunk = self._sock.recv(65536)
                if not chunk:
                    raise EimError(f"{self.name}: model process closed the connection")
                buf += chunk
                if buf.endswith(b"\x00"):
                    break
        resp = json.loads(buf[:-1].decode("utf-8"))
        if not resp.get("success", False):
            raise EimError(f"{self.name}: {resp.get('error', 'unknown error')}")
        return resp

    # -------------------------------------------------------------- inference
    @property
    def input_size(self):
        return int(self.params.get("image_input_width", 0)), int(self.params.get("image_input_height", 0))

    def prepare(self, bgr):
        """Resize/crop a BGR camera frame the same way Edge Impulse Studio does.
        Returns (features list, rgb image the model actually sees)."""
        w, h = self.input_size
        mode = self.params.get("image_resize_mode", "fit-shortest")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        if mode == "squash":
            img = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        elif mode == "fit-longest":
            s = min(w / iw, h / ih)
            rw, rh = max(1, round(iw * s)), max(1, round(ih * s))
            small = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
            img = np.zeros((h, w, 3), dtype=np.uint8)
            x0, y0 = (w - rw) // 2, (h - rh) // 2
            img[y0:y0 + rh, x0:x0 + rw] = small
        else:  # fit-shortest (Studio default): scale to cover, centre-crop
            s = max(w / iw, h / ih)
            rw, rh = int(np.ceil(iw * s)), int(np.ceil(ih * s))
            big = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
            x0, y0 = (rw - w) // 2, (rh - h) // 2
            img = big[y0:y0 + h, x0:x0 + w]

        if int(self.params.get("image_channel_count", 3)) == 1:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.int32)
            feats = (g << 16) | (g << 8) | g
        else:
            px = img.astype(np.int32)
            feats = (px[..., 0] << 16) | (px[..., 1] << 8) | px[..., 2]
        return feats.ravel().tolist(), img

    def classify(self, bgr):
        """Run the model on a BGR frame. Returns (result dict, model-input rgb image)."""
        t0 = time.time()
        feats, img = self.prepare(bgr)
        resp = self._send({"classify": feats})
        self.last_ms = int((time.time() - t0) * 1000)
        self.last_timing = resp.get("timing", {})
        return resp.get("result", {}), img


def score(result, pass_label="OK", fail_label="NO"):
    """Best confidence for the pass and fail labels, for detection or classification output."""
    ok = no = 0.0
    boxes = result.get("bounding_boxes")
    if boxes is not None:
        for b in boxes:
            v = float(b.get("value", 0))
            if b.get("label") == pass_label:
                ok = max(ok, v)
            elif b.get("label") == fail_label:
                no = max(no, v)
    cls = result.get("classification")
    if isinstance(cls, dict):
        ok = max(ok, float(cls.get(pass_label, 0)))
        no = max(no, float(cls.get(fail_label, 0)))
    return ok, no
