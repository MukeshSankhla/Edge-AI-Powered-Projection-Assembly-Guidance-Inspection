from __future__ import annotations

"""
Camera stream and capture handler with V4L2 /dev/video0 support and fallback mock mode.
Threaded capture ensures minimal latency for live streaming and instant captures.
"""

import os
import re
import sys
import time
import math
import logging
import threading
from typing import Optional, Tuple, Dict, Any

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    np = None

logger = logging.getLogger("camera")


def parse_device_id(device_str: str) -> Any:
    """
    Parse a camera device string.
    Converts '/dev/video0' -> 0, '/dev/video2' -> 2, '0' -> 0.
    If it's a file path or URL, returns it as-is.
    """
    if str(device_str).isdigit():
        return int(device_str)
    
    match = re.search(r"/dev/video(\d+)$", str(device_str))
    if match:
        return int(match.group(1))
    
    return device_str


class CameraStream:
    """
    Thread-safe camera stream manager.
    Continuously reads frames from /dev/video0 (or mock) in a daemon thread.
    """

    def __init__(self, device: str = "/dev/video0", width: int = 1280, height: int = 720, fps: int = 30):
        self.device_str = device
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps

        self.cap = None
        self.is_running = False
        self.thread = None
        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_timestamp = 0.0
        self.actual_width = width
        self.actual_height = height
        self.is_mock = False
        self.fps_counter = 0.0
        self.frame_count = 0
        self._last_fps_calc = time.time()
        self._fps_frames = 0
        self.error_message = None

        self.start()

    def _open_camera(self) -> bool:
        """Attempt to open hardware camera via OpenCV."""
        if not CV2_AVAILABLE:
            self.error_message = "OpenCV (cv2) is not installed in the Python environment."
            logger.warning(self.error_message)
            return False

        device_id = parse_device_id(self.device_str)
        logger.info(f"Opening camera: raw='{self.device_str}', parsed={device_id}")

        # On Linux, try V4L2 backend first for /dev/video* devices
        cap = None
        if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
            try:
                cap = cv2.VideoCapture(device_id, cv2.CAP_V4L2)
                if not cap.isOpened() and isinstance(device_id, int):
                    # Try direct device path string if int failed
                    cap = cv2.VideoCapture(f"/dev/video{device_id}", cv2.CAP_V4L2)
            except Exception as e:
                logger.warning(f"Failed to open with CAP_V4L2: {e}")

        # Fallback to default backend if V4L2 didn't open or not on Linux
        if cap is None or not cap.isOpened():
            try:
                cap = cv2.VideoCapture(device_id)
            except Exception as e:
                logger.warning(f"Failed to open with default backend: {e}")

        if cap is None or not cap.isOpened():
            self.error_message = f"Could not open camera device '{self.device_str}'."
            logger.warning(self.error_message)
            return False

        # Set resolution and MJPEG format for fast USB camera streaming
        try:
            if hasattr(cv2, "VideoWriter_fourcc"):
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                cap.set(cv2.CAP_PROP_FOURCC, fourcc)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
            cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
            # Reduce internal buffer to minimize latency
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception as e:
            logger.warning(f"Could not apply camera properties: {e}")

        # Test read
        ret, frame = cap.read()
        if not ret or frame is None:
            self.error_message = f"Camera device opened, but failed to read initial frame from '{self.device_str}'."
            logger.warning(self.error_message)
            cap.release()
            return False

        self.cap = cap
        self.actual_height, self.actual_width = frame.shape[:2]
        self.is_mock = False
        self.error_message = None
        logger.info(f"Camera opened successfully! Actual resolution: {self.actual_width}x{self.actual_height}")
        return True

    def _generate_mock_frame(self) -> Optional[Any]:
        """
        Generate a synthetic frame when physical camera is unavailable.
        Helpful for testing on Mac/Windows/headless server without hardware webcam.
        """
        if not CV2_AVAILABLE or np is None:
            return None

        w, h = self.requested_width, self.requested_height
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Gradient background
        t = time.time()
        c_shift = int((math.sin(t) + 1) * 25)
        frame[:, :] = (30 + c_shift, 35, 45)

        # Grid lines
        grid_size = 80
        for x in range(0, w, grid_size):
            cv2.line(frame, (x, 0), (x, h), (55, 60, 75), 1)
        for y in range(0, h, grid_size):
            cv2.line(frame, (0, y), (w, y), (55, 60, 75), 1)

        # Center target
        cx, cy = w // 2, h // 2
        cv2.circle(frame, (cx, cy), 120, (0, 165, 255), 2)
        cv2.circle(frame, (cx, cy), 40, (0, 220, 100), 2)
        cv2.line(frame, (cx - 150, cy), (cx + 150, cy), (0, 165, 255), 1)
        cv2.line(frame, (cx, cy - 150), (cx, cy + 150), (0, 165, 255), 1)

        # Bouncing sample object (simulating ML training subject)
        bx = int(cx + math.sin(t * 1.5) * (w // 4))
        by = int(cy + math.cos(t * 1.8) * (h // 4))
        cv2.rectangle(frame, (bx - 40, by - 40), (bx + 40, by + 40), (255, 120, 40), -1)
        cv2.putText(frame, "Sample Target", (bx - 55, by - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Status banners
        cv2.rectangle(frame, (20, 20), (w - 20, 95), (20, 25, 35), -1)
        cv2.rectangle(frame, (20, 20), (w - 20, 95), (255, 180, 0), 2)
        
        cv2.putText(frame, "DEMO / MOCK CAMERA MODE", (35, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Physical device '{self.device_str}' not active. Connect camera and click 'Reconnect'.",
                    (35, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Timestamp and resolution overlay
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, f"{ts_str} | Res: {w}x{h} | FPS: {self.fps_counter:.1f}", (30, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 180), 2, cv2.LINE_AA)

        return frame

    def _update_fps(self):
        """Calculate actual streaming FPS."""
        self._fps_frames += 1
        now = time.time()
        dt = now - self._last_fps_calc
        if dt >= 1.0:
            self.fps_counter = self._fps_frames / dt
            self._fps_frames = 0
            self._last_fps_calc = now

    def _capture_loop(self):
        """Continuous frame acquisition thread."""
        logger.info("Camera background thread started.")
        target_sleep = 1.0 / max(1, self.requested_fps)

        while self.is_running:
            loop_start = time.time()

            if not self.is_mock and self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self.lock:
                        self.latest_frame = frame
                        self.latest_timestamp = loop_start
                        self.actual_height, self.actual_width = frame.shape[:2]
                    self._update_fps()
                else:
                    logger.warning("Failed to read frame from hardware camera. Switching to mock.")
                    self.is_mock = True
            else:
                # Mock camera loop
                if CV2_AVAILABLE:
                    frame = self._generate_mock_frame()
                    with self.lock:
                        self.latest_frame = frame
                        self.latest_timestamp = loop_start
                        self.actual_height, self.actual_width = frame.shape[:2]
                    self._update_fps()

            elapsed = time.time() - loop_start
            sleep_time = max(0.001, target_sleep - elapsed)
            time.sleep(sleep_time)

        if self.cap is not None:
            self.cap.release()
            self.cap = None
        logger.info("Camera background thread stopped.")

    def start(self):
        """Start the video capture thread."""
        if self.is_running:
            return

        success = self._open_camera()
        if not success:
            logger.info("Hardware camera unavailable; starting with synthetic mock generator.")
            self.is_mock = True

        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop video capture."""
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def reconnect(self, device: Optional[str] = None, width: Optional[int] = None, height: Optional[int] = None) -> bool:
        """Reconnect or switch camera device/resolution."""
        logger.info("Reconnecting camera...")
        if device is not None:
            self.device_str = device
        if width is not None:
            self.requested_width = width
        if height is not None:
            self.requested_height = height

        self.stop()
        self.start()
        return not self.is_mock

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the latest raw frame."""
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def get_jpeg(self, quality: int = 80) -> Optional[bytes]:
        """Encode the latest frame as JPEG bytes for streaming."""
        frame = self.get_latest_frame()
        if frame is None or not CV2_AVAILABLE:
            return None

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        ret, buffer = cv2.imencode(".jpg", frame, encode_param)
        if not ret:
            return None
        return buffer.tobytes()

    def capture_crop(
        self,
        crop_box: Optional[Dict[str, float]] = None,
        normalized: bool = True,
        quality: int = 95
    ) -> Tuple[Optional[bytes], Optional[np.ndarray], Dict[str, int]]:
        """
        Capture a frame and crop to the specified region of interest (ROI).

        crop_box format:
          { 'x': float, 'y': float, 'w': float, 'h': float }
          If normalized=True, values are in [0.0, 1.0].
          If normalized=False, values are pixel coordinates.
          If crop_box is None or w==0 or h==0, captures full frame.

        Returns:
          (jpeg_bytes, cropped_numpy_array, actual_pixel_crop_dict)
        """
        frame = self.get_latest_frame()
        if frame is None or not CV2_AVAILABLE:
            return None, None, {}

        img_h, img_w = frame.shape[:2]

        if crop_box and crop_box.get("w", 0) > 0 and crop_box.get("h", 0) > 0:
            if normalized:
                nx = max(0.0, min(1.0, float(crop_box["x"])))
                ny = max(0.0, min(1.0, float(crop_box["y"])))
                nw = max(0.0, min(1.0 - nx, float(crop_box["w"])))
                nh = max(0.0, min(1.0 - ny, float(crop_box["h"])))

                px = int(round(nx * img_w))
                py = int(round(ny * img_h))
                pw = int(round(nw * img_w))
                ph = int(round(nh * img_h))
            else:
                px = int(crop_box["x"])
                py = int(crop_box["y"])
                pw = int(crop_box["w"])
                ph = int(crop_box["h"])

            # Ensure valid bounds
            px = max(0, min(img_w - 1, px))
            py = max(0, min(img_h - 1, py))
            pw = max(1, min(img_w - px, pw))
            ph = max(1, min(img_h - py, ph))

            cropped = frame[py : py + ph, px : px + pw]
            actual_box = {"x": px, "y": py, "w": pw, "h": ph, "orig_w": img_w, "orig_h": img_h}
        else:
            cropped = frame
            actual_box = {"x": 0, "y": 0, "w": img_w, "h": img_h, "orig_w": img_w, "orig_h": img_h}

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        ret, buffer = cv2.imencode(".jpg", cropped, encode_param)
        jpeg_bytes = buffer.tobytes() if ret else None

        return jpeg_bytes, cropped, actual_box

    def get_status(self) -> Dict[str, Any]:
        """Return camera status dictionary."""
        return {
            "device": self.device_str,
            "is_mock": self.is_mock,
            "width": self.actual_width,
            "height": self.actual_height,
            "fps": round(self.fps_counter, 1),
            "error": self.error_message,
            "cv2_available": CV2_AVAILABLE,
        }
