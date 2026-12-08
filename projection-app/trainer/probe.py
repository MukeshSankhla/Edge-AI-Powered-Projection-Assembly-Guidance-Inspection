#!/usr/bin/env python3
"""Command-line model tester (no display needed, works over SSH).

  python3 trainer/probe.py info ALS1            # input size, labels, resize mode
  python3 trainer/probe.py test ALS2            # grab webcam frames and run the model
  python3 trainer/probe.py test ALS2 --image some.jpg
  python3 trainer/probe.py snap                 # save one webcam frame to captures/snap.jpg
"""
import argparse
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import annotate, load_config  # noqa: E402
from camera import Camera, crop  # noqa: E402
from eim_runner import EimRunner, score  # noqa: E402


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["info", "test", "snap"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--config", default=os.path.join(here, "..", "config.yaml"))
    ap.add_argument("--image")
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--full", action="store_true", help="use the whole camera frame (ignore camera.roi)")
    a = ap.parse_args()
    cfg, _ = load_config(a.config)
    out_dir = os.path.join(cfg["_root"], "captures")
    os.makedirs(out_dir, exist_ok=True)
    cc = cfg.get("camera") or {}

    if a.cmd == "snap":
        cam = Camera(cc.get("device", 0), cc.get("width", 1280), cc.get("height", 720), cc.get("fps", 30),
                     cc.get("fourcc", "MJPG")).start()
        f = cam.frame_after(time.time() + 1.0, timeout=8)  # skip the first second (auto exposure)
        if f is None:
            sys.exit(f"no frame: {cam.error}")
        p = os.path.join(out_dir, "snap.jpg")
        cv2.imwrite(p, f)
        print(f"saved {p} ({f.shape[1]}x{f.shape[0]})")
        if cc.get("roi"):
            roi_img = crop(f, cc["roi"], (cc.get("width", 1280), cc.get("height", 720)))
            cv2.imwrite(os.path.join(out_dir, "snap_roi.jpg"), roi_img)
            print(f"saved {os.path.join(out_dir, 'snap_roi.jpg')} (model region {roi_img.shape[1]}x{roi_img.shape[0]})")
        cam.stop()
        return

    if a.model not in cfg["models"]:
        sys.exit(f"unknown model {a.model}; known: {', '.join(cfg['models'])}")
    t0 = time.time()
    r = EimRunner(a.model, cfg["models"][a.model], os.path.join(cfg["_root"], "logs"))
    r.start()
    print(f"started in {time.time() - t0:.1f}s")
    if a.cmd == "info":
        print(json.dumps(r.info.get("model_parameters", r.info), indent=2))
        print(json.dumps(r.info.get("project", {}), indent=2))
        r.stop()
        return

    chk = dict(cfg.get("check_defaults") or {})
    for s in cfg["steps"]:
        if s.get("check", {}).get("model") == a.model:
            chk = s["check"]
    pl, fl, mc = chk.get("pass_label", "OK"), chk.get("fail_label", "NO"), float(chk.get("min_confidence", 0.6))
    cam = None
    if not a.image:
        cam = Camera(cc.get("device", 0), cc.get("width", 1280), cc.get("height", 720), cc.get("fps", 30),
                     cc.get("fourcc", "MJPG")).start()
        time.sleep(1.0)
    for i in range(1 if a.image else a.count):
        frame = cv2.imread(a.image) if a.image else cam.frame_after(time.time(), timeout=5)
        if frame is None:
            sys.exit("could not read image / camera frame")
        if not a.image and not a.full:  # same crop the trainer uses
            frame = crop(frame, cc.get("roi"), (cc.get("width", 1280), cc.get("height", 720)))
        result, img = r.classify(frame)
        ok, no = score(result, pl, fl)
        good = ok >= mc and ok > no
        boxes = [f"{b['label']} {b['value']:.2f} @({b['x']},{b['y']},{b['width']}x{b['height']})"
                 for b in result.get("bounding_boxes") or []]
        print(f"[{i + 1}] {'PASS' if good else 'FAIL'}  OK={ok:.2f} NO={no:.2f}  boxes={boxes or '-'}  "
              f"total {r.last_ms} ms (model {r.last_timing.get('classification', '?')} ms)")
        p = os.path.join(out_dir, f"probe_{a.model}_{i + 1}.jpg")
        cv2.imwrite(p, cv2.cvtColor(annotate(img, result, good, width=640), cv2.COLOR_RGB2BGR))
        time.sleep(0.3)
    print(f"annotated images in {out_dir}/probe_{a.model}_*.jpg")
    r.stop()
    if cam:
        cam.stop()


if __name__ == "__main__":
    main()
