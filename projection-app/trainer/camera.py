"""Webcam grabber: a background thread keeps only the newest frame,
so a check always looks at what is on the table *now*, not a stale buffer."""
import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("camera")


def crop(frame, roi, ref_size):
    """Cut the region of interest [x, y, w, h] (given for a ref_size=(w, h) frame) out of a frame."""
    if not roi:
        return frame
    fh, fw = frame.shape[:2]
    sx, sy = fw / ref_size[0], fh / ref_size[1]
    x, y, w, h = (int(round(v)) for v in (roi[0] * sx, roi[1] * sy, roi[2] * sx, roi[3] * sy))
    x, y = max(0, min(x, fw - 1)), max(0, min(y, fh - 1))
    return frame[y:y + h, x:x + w]


def find_work_box(frame, aspect=406 / 264, min_frac=0.15):
    """Find the projected work-box outline (a thin bright rectangle) in a camera frame.
    Returns (x, y, w, h) or None."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    _, bw = cv2.threshold(tophat, 25, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < frame.shape[1] * min_frac or abs(w / max(h, 1) - aspect) > 0.35:
            continue
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, w, h)
    return best


class Camera:
    def __init__(self, device=0, width=1280, height=720, fps=30, fourcc="MJPG"):
        self.device = device
        self.width, self.height, self.fps, self.fourcc = width, height, fps, fourcc
        self.error = None
        self._frame = None
        self._stamp = 0.0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        """Stop and wait for the grab thread: exiting while it is inside
        cv2's read() aborts Python ("FATAL: exception not rethrown")."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3)

    def _open(self):
        if self.device in (None, "none", "fake"):
            return None  # synthetic frames (for testing without a webcam)
        dev = self.device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2) if hasattr(cv2, "CAP_V4L2") else cv2.VideoCapture(dev)
        if not cap.isOpened():
            cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device}")
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        log.info("camera %s opened at %dx%d", self.device,
                 int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return cap

    def _run(self):
        cap = None
        while not self._stop.is_set():
            try:
                if cap is None:
                    cap = self._open()
                    if cap is None:
                        self._fake_loop()
                        return
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("camera read failed")
                with self._cond:
                    self._frame, self._stamp = frame, time.time()
                    self.error = None
                    self._cond.notify_all()
            except Exception as exc:  # unplugged / busy: keep retrying
                if self.error != str(exc):
                    log.warning("camera: %s", exc)
                self.error = str(exc)
                if cap is not None:
                    cap.release()
                    cap = None
                time.sleep(2)
        if cap is not None:
            cap.release()

    def _fake_loop(self):
        while not self._stop.is_set():
            frame = np.full((self.height, self.width, 3), 60, np.uint8)
            cv2.putText(frame, time.strftime("FAKE CAMERA %H:%M:%S"), (40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            with self._cond:
                self._frame, self._stamp = frame, time.time()
                self._cond.notify_all()
            time.sleep(1 / max(1, self.fps))

    def latest(self):
        with self._cond:
            return self._frame, self._stamp

    def frame_after(self, t, timeout=3.0):
        """Block until a frame captured at or after time t is available."""
        end = time.time() + timeout
        with self._cond:
            while self._stamp < t:
                left = end - time.time()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return self._frame.copy()
