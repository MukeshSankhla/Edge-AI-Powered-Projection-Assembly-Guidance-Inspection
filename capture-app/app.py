#!/usr/bin/env python3
"""
WebCam ML Dataset Collector Web App
Designed for Ubuntu Server with /dev/video0 webcam and remote browser access.
Provides live stream, interactive crop (ROI), prefix/index naming, train/test 80:20 split indicator,
and one-click capture.
"""

import os
import sys
import time
import socket
import logging
import argparse
from typing import Generator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("app")

# Ensure required libraries or print clear instructions
try:
    from flask import Flask, render_template, Response, request, jsonify, send_from_directory, send_file
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    logger.error("Flask is not installed. Please install dependencies: pip install -r requirements.txt")

from camera import CameraStream
from dataset_manager import DatasetManager


def get_lan_ip() -> str:
    """Detect the local LAN IP address of this machine for remote access instructions."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Doesn't actually send data, just routes to determine local interface IP
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def create_app(
    camera_device: str = "/dev/video0",
    dataset_dir: str = "dataset",
    width: int = 1280,
    height: int = 720
) -> "Flask":
    """Application factory for the Flask app."""
    if not FLASK_AVAILABLE:
        raise RuntimeError("Flask must be installed to run the dataset collector app.")

    app = Flask(__name__, static_folder="static", template_folder="templates")

    # Initialize Camera & Dataset manager
    camera = CameraStream(device=camera_device, width=width, height=height)
    dataset = DatasetManager(base_dir=dataset_dir)

    @app.route("/")
    def index():
        """Render the main dataset collection web interface."""
        return render_template("index.html")

    def generate_mjpeg_stream() -> Generator[bytes, None, None]:
        """Generate multipart MJPEG frames for live camera preview."""
        while True:
            jpeg_bytes = camera.get_jpeg(quality=75)
            if jpeg_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg_bytes)).encode() + b"\r\n\r\n"
                    + jpeg_bytes + b"\r\n"
                )
            # ~30 fps frame pacing
            time.sleep(0.033)

    @app.route("/video_feed")
    def video_feed():
        """MJPEG streaming endpoint for low-latency browser preview."""
        return Response(
            generate_mjpeg_stream(),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    @app.route("/api/camera_status")
    def camera_status():
        """Return camera info: resolution, FPS, device, mock mode."""
        status = camera.get_status()
        return jsonify(status)

    @app.route("/api/reconnect_camera", methods=["POST"])
    def reconnect_camera():
        """Reconnect or switch camera device."""
        data = request.get_json(silent=True) or {}
        new_device = data.get("device", camera_device)
        w = data.get("width", width)
        h = data.get("height", height)

        success = camera.reconnect(device=new_device, width=w, height=h)
        return jsonify({
            "status": "success" if success else "mock_mode",
            "camera": camera.get_status()
        })

    @app.route("/api/stats")
    def get_stats():
        """Return live counts, ratios, and 80:20 indicators."""
        prefix = request.args.get("prefix", "").strip()
        stats = dataset.get_stats(active_prefix=prefix if prefix else None)
        return jsonify(stats)

    @app.route("/api/classes")
    def list_classes():
        """List distinct prefixes / classes in dataset."""
        classes = dataset.list_classes()
        return jsonify({"classes": classes})

    @app.route("/api/next_index")
    def next_index():
        """Get the next recommended index for a prefix and split."""
        prefix = request.args.get("prefix", "sample").strip()
        split = request.args.get("split", "train").strip()
        idx = dataset.get_next_index(prefix, split)
        return jsonify({"prefix": prefix, "next_index": idx})

    @app.route("/api/recent")
    def recent_captures():
        """Return the recent captures list."""
        return jsonify({"recent": dataset.recent_captures})

    @app.route("/api/capture", methods=["POST"])
    def capture_image():
        """
        Capture current frame from webcam, crop ROI, and save to train/test folder.
        Payload:
        {
            "prefix": "Cover",
            "index": 1,
            "split": "train",  # or "test"
            "crop_box": {"x": 0.2, "y": 0.2, "w": 0.5, "h": 0.5},
            "normalized": true,
            "padding": 4,
            "extension": "jpg",
            "use_class_subfolder": true
        }
        """
        data = request.get_json(force=True)
        prefix = data.get("prefix", "sample").strip() or "sample"
        index = int(data.get("index", 1))
        split = data.get("split", "train").strip().lower()
        crop_box = data.get("crop_box")
        normalized = bool(data.get("normalized", True))
        padding = int(data.get("padding", 4))
        extension = data.get("extension", "jpg")
        use_subfolder = bool(data.get("use_class_subfolder", True))

        # Perform crop & capture directly from high-res camera frame
        jpeg_bytes, _, actual_box = camera.capture_crop(
            crop_box=crop_box,
            normalized=normalized,
            quality=95
        )

        if jpeg_bytes is None:
            return jsonify({"status": "error", "message": "Failed to grab frame from camera"}), 500

        # Save to disk
        record = dataset.save_image(
            image_bytes=jpeg_bytes,
            prefix=prefix,
            index=index,
            split=split,
            crop_box=actual_box,
            padding=padding,
            extension=extension,
            use_class_subfolder=use_subfolder
        )

        # Get updated ratio stats for this prefix
        stats = dataset.get_stats(active_prefix=prefix)
        next_idx = dataset.get_next_index(prefix, split)

        return jsonify({
            "status": "success",
            "image": record,
            "next_index": next_idx,
            "stats": stats
        })

    @app.route("/api/delete", methods=["POST"])
    def delete_image():
        """Delete an image file (e.g. if blurry or mislabeled)."""
        data = request.get_json(silent=True) or {}
        file_path = data.get("path") or data.get("web_url")
        if not file_path:
            return jsonify({"status": "error", "message": "Missing file path"}), 400

        success = dataset.delete_capture(file_path)
        prefix = data.get("prefix", "").strip()
        stats = dataset.get_stats(active_prefix=prefix if prefix else None)

        return jsonify({
            "status": "success" if success else "not_found",
            "deleted": success,
            "stats": stats
        })

    @app.route("/api/export_dataset")
    def export_dataset():
        """Download entire dataset as a zip archive."""
        zip_path = dataset.create_zip_archive()
        return send_file(zip_path, as_attachment=True, download_name="dataset_export.zip")

    @app.route("/dataset_files/<path:filename>")
    def serve_dataset_file(filename):
        """Serve captured images from the dataset folder."""
        return send_from_directory(dataset.base_dir, filename)

    return app


def main():
    parser = argparse.ArgumentParser(description="WebCam ML Dataset Collector Web App")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"), help="Host to bind (default: 0.0.0.0 for remote access)")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", 5000)), help="Port to listen on (default: 5000)")
    parser.add_argument("--device", default=os.getenv("CAMERA_DEVICE", "/dev/video0"), help="Camera device (default: /dev/video0)")
    parser.add_argument("--dir", default=os.getenv("DATASET_DIR", "dataset"), help="Dataset directory (default: dataset)")
    parser.add_argument("--width", type=int, default=1280, help="Camera capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Camera capture height (default: 720)")
    args = parser.parse_args()

    lan_ip = get_lan_ip()

    print("\n" + "=" * 68)
    print(" 📷  WebCam ML Dataset Collector - Ubuntu Server Edition")
    print("=" * 68)
    print(f"  • Camera Device:   {args.device}")
    print(f"  • Resolution:      {args.width}x{args.height}")
    print(f"  • Dataset Storage: {os.path.abspath(args.dir)}")
    print(f"  • Train:Test Rule: 80% Train : 20% Test Target")
    print("-" * 68)
    print("  🌐 ACCESS URLS FOR REMOTE CLIENTS:")
    print(f"     Local machine:  http://localhost:{args.port}")
    print(f"     Remote Network: http://{lan_ip}:{args.port}")
    print("=" * 68)
    print("  Press Ctrl+C to stop the server.\n")

    if not FLASK_AVAILABLE:
        print("\n[ERROR] Flask is not installed in this environment.")
        print("Please run:")
        print("    pip install -r requirements.txt")
        print("    or bash install.sh\n")
        sys.exit(1)

    app = create_app(
        camera_device=args.device,
        dataset_dir=args.dir,
        width=args.width,
        height=args.height
    )

    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
