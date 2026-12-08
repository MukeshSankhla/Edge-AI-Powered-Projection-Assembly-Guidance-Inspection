"""Step media: still images (PNG/JPG) and animated GIFs.

GIFs are decoded on the fly by a background thread (a 1080p frame is ~6 MB,
so caching whole 80-frame GIFs would cost GBs of RAM). Still images are cached.
"""
import logging
import os
import queue
import threading
import time

import pygame
from PIL import Image

log = logging.getLogger("media")
_still_cache = {}


def _fit(img, size):
    if size and img.size != tuple(size):
        img = img.resize(tuple(size), Image.BILINEAR)
    return img


def load_still(path, size):
    key = (path, tuple(size))
    if key not in _still_cache:
        with Image.open(path) as im:
            img = _fit(im.convert("RGB"), size)
            _still_cache[key] = pygame.image.frombytes(img.tobytes(), img.size, "RGB")
    return _still_cache[key]


class GifStream:
    """Decodes a GIF in a thread, endlessly looping. get() returns
    (surface, duration_ms, is_last_frame_of_loop) or None if not ready yet."""

    def __init__(self, path, size, ahead=6):
        self.path, self.size = path, tuple(size)
        self._q = queue.Queue(maxsize=ahead)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name=f"gif:{os.path.basename(path)}", daemon=True)
        self._t.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                with Image.open(self.path) as im:
                    n = getattr(im, "n_frames", 1)
                    for i in range(n):
                        if self._stop.is_set():
                            return
                        im.seek(i)
                        dur = int(im.info.get("duration", 100) or 100)
                        rgb = _fit(im.convert("RGB"), self.size)
                        item = (rgb.tobytes(), rgb.size, max(20, dur), i == n - 1)
                        while not self._stop.is_set():
                            try:
                                self._q.put(item, timeout=0.2)
                                break
                            except queue.Full:
                                pass
        except Exception:
            log.exception("GIF decode failed: %s", self.path)

    def get(self):
        try:
            data, size, dur, last = self._q.get_nowait()
        except queue.Empty:
            return None
        return pygame.image.frombuffer(data, size, "RGB"), dur, last

    def close(self):
        self._stop.set()


class Player:
    """Plays a step's media list in order, looping. Each entry is
    {"file": path, "hold_ms": ms}. Stills stay for hold_ms; a GIF plays
    one full loop (or hold_ms, if longer). `hold` freezes on the current entry."""

    def __init__(self, items, size, on_enter=None):
        self.items, self.size, self.on_enter = items, size, on_enter
        self.index = -1
        self.surface = None
        self.hold = False
        self._gif = None
        self._enter(0)

    def _enter(self, index):
        self.close()
        self.index = index
        it = self.items[index]
        self.entered_at = time.time()
        self._loop_done = False
        self._frame_due = 0.0
        self._pending_last = False
        if it["file"].lower().endswith(".gif"):
            self._gif = GifStream(it["file"], self.size)
            first = self._wait_first_frame()
            if first:
                self._show(first, time.time())
        else:
            self.surface = load_still(it["file"], self.size)
        if self.on_enter:
            self.on_enter(self, index)

    def _wait_first_frame(self, timeout=2.0):
        end = time.time() + timeout
        while time.time() < end:
            f = self._gif.get()
            if f:
                return f
            time.sleep(0.005)
        return None

    def _show(self, frame, now):
        self.surface, dur, last = frame
        self._frame_due = now + dur / 1000.0
        self._pending_last = last

    def restart(self):
        self.hold = False
        self._enter(0)

    def jump(self, index):
        self.hold = False
        self._enter(index % len(self.items))

    def update(self, now):
        """Advance playback; returns True if the picture changed."""
        changed = False
        it = self.items[self.index]
        if self._gif is not None and now >= self._frame_due:
            if self._pending_last:
                self._loop_done = True
            frame = self._gif.get()
            if frame:
                self._show(frame, now)
                changed = True
        finished = (self._loop_done if self._gif is not None else True) and \
            (now - self.entered_at) * 1000 >= it.get("hold_ms", 0)
        if finished and not self.hold and len(self.items) > 1:
            self._enter((self.index + 1) % len(self.items))
            changed = True
        return changed

    def close(self):
        if self._gif:
            self._gif.close()
            self._gif = None
