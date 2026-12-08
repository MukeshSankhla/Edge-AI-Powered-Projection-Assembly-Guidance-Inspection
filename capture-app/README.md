# 📷 WebCam ML Dataset Collector (Ubuntu Server)

A modern, fast web application designed to capture, crop, and organize machine learning training datasets directly from a webcam connected to an **Ubuntu Server** (`/dev/video0`), accessible from any computer or browser on the network.

---

## ✨ Features

- **Live Ubuntu Webcam Preview**:
  - Low-latency MJPEG streaming directly from `/dev/video0` using Video4Linux2 (`cv2.CAP_V4L2`).
  - Threaded frame acquisition prevents camera buffer buildup.
  - Built-in Mock Camera fallback for testing when no physical camera is attached.
- **Interactive Crop Area (ROI Selection)**:
  - Drag and position the crop box anywhere on the live video.
  - 8 resize handles (4 corners + 4 edge midpoints) for pixel-precise framing.
  - Aspect ratio presets: **Freeform**, **1:1 Square** (standard for CNNs / YOLO / ViT), **4:3**, and **16:9**.
  - One-click *Center* and *Full Frame* buttons.
  - Lossless backend cropping from high-resolution source frames.
- **Image Naming (Prefix + Postfix Index)**:
  - **Prefix** (Free text): e.g., `Cover`, `housing`, `defect`, `normal`.
  - Quick-chips for fast class switching.
  - **Index No.** (Free text number): with `+` and `-` steppers.
  - Auto-increment toggle: automatically increments to the next number on capture (`0001` -> `0002` -> `0003`).
  - Configurable zero padding (`0001`, `001`, or raw `1`).
  - Live preview of the next file path (e.g., `dataset/train/Cover/Cover_0001.jpg`).
- **Train / Test Split & 80:20 Ratio Indicator**:
  - Segmented toggle to switch between **Train** and **Test** splits.
  - Saves into dedicated folders: `dataset/train/<prefix>/` and `dataset/test/<prefix>/`.
  - **Live 80:20 Ratio Indicator**: Visual progress bar comparing current train/test percentages against the target 80% Train : 20% Test ratio.
  - **Smart 80:20 Auto-Split Mode**: Automatically alternates 4 Train captures for every 1 Test capture to maintain the optimal 80:20 balance effortlessly!
- **One-Click / Hotkey Capture**:
  - Click **Capture Image** or press <kbd>Space</kbd> / <kbd>Enter</kbd>.
  - Visual shutter flash and audio click feedback.
  - Filmstrip gallery of recent captures with thumbnail inspection and quick delete for blurry shots.
  - One-click **Export Dataset (.zip)** download button in the browser.
- **Built for Ubuntu Server & Remote Access**:
  - Binds to `0.0.0.0` to allow browser access from laptops or phones on your local LAN / VPN.
  - Prints your server's exact IP address on startup.
  - Includes a systemd service file for 24/7 background operation.
  - Includes Docker & Docker Compose setup.

---

## 🚀 Quick Start on Ubuntu Server

### 1. Clone or Copy Files to Ubuntu Server
```bash
cd ~
git clone https://github.com/MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection.git
cd Edge-AI-Powered-Projection-Assembly-Guidance-Inspection/capture-app
```

### 2. Run the One-Click Installer
The installer installs required Ubuntu packages (`v4l-utils`, OpenGL libraries), adds your user to the `video` group, creates a Python virtual environment, and installs Python dependencies:
```bash
bash install.sh
```

> [!NOTE]
> If your user was just added to the `video` group, activate the new group permissions by running:
> ```bash
> newgrp video
> ```
> or log out and log back in.

### 3. Start the Web App
```bash
./run.sh
```

The script will detect your server's IP and display:
```
==========================================================
 🚀 Launching ML Dataset Collector Web App
==========================================================
  • Ubuntu Server IP:  192.168.1.150
  • Port:              5000
  • Webcam Device:     /dev/video0
----------------------------------------------------------
  🌐 Open this URL in your remote browser:
     👉 http://192.168.1.150:5000
==========================================================
```

Now open `http://<UBUNTU-SERVER-IP>:5000` in your web browser from any computer on your network!

---

## 🌐 Remote Access Configuration

### Method 1: Local Network (LAN) Access (Direct)
1. Find your server's local IP address:
   ```bash
   hostname -I
   ```
2. If Ubuntu's firewall (`ufw`) is enabled, allow incoming traffic on port 5000:
   ```bash
   sudo ufw allow 5000/tcp
   ```
3. Open `http://<SERVER-IP>:5000` in your browser.

### Method 2: SSH Port Forwarding (Most Secure)
If you are outside the local network or accessing via SSH:
```bash
ssh -L 5000:localhost:5000 username@your-ubuntu-server-ip
```
Then simply open `http://localhost:5000` on your client machine!

---

## ⌨️ Keyboard Shortcuts

Speed up high-volume dataset collection with keyboard shortcuts:

| Shortcut | Action |
| :--- | :--- |
| <kbd>Space</kbd> or <kbd>Enter</kbd> | **Capture image** with current crop & settings |
| <kbd>T</kbd> | Switch to **Train** set |
| <kbd>E</kbd> | Switch to **Test** set |
| <kbd>+</kbd> / <kbd>-</kbd> | Increment / decrement index number |
| <kbd>F</kbd> | Reset crop to **Full Frame** |
| <kbd>C</kbd> | **Center** crop box |
| <kbd>1</kbd> | Lock crop to **1:1 Square** (optimal for CNNs) |
| <kbd>Esc</kbd> | Close modal / settings dialog |

*(Shortcuts are disabled when typing inside text inputs).*

---

## 📁 Dataset Folder Structure

Captured images are saved in standard format ready for PyTorch (`ImageFolder`), TensorFlow/Keras, and YOLO:

```
dataset/
├── train/
│   ├── Cover/
│   │   ├── Cover_0001.jpg
│   │   ├── Cover_0002.jpg
│   │   └── ...
│   └── housing/
│       ├── housing_0001.jpg
│       └── ...
├── test/
│   ├── Cover/
│   │   ├── Cover_0005.jpg
│   │   └── ...
│   └── housing/
│       └── ...
└── metadata.jsonl      <-- Complete audit log (crop bounding box, size, timestamp)
```

Each image capture also logs a JSON line in `dataset/metadata.jsonl`:
```json
{
  "id": "1732000000000",
  "filename": "Cover_0001.jpg",
  "prefix": "Cover",
  "index": 1,
  "split": "train",
  "rel_path": "train/Cover/Cover_0001.jpg",
  "crop_box": {"x": 256, "y": 144, "w": 768, "h": 432, "orig_w": 1280, "orig_h": 720},
  "file_size": 145230,
  "timestamp": "2026-11-19 11:30:00"
}
```

---

## ⚙️ Running as a 24/7 Systemd Background Service

To have the app automatically start when the Ubuntu Server boots:

1. Open `dataset-cam.service` and verify paths and user name:
   ```ini
   User=ubuntu
   WorkingDirectory=/home/ubuntu/dataset-cam
   ExecStart=/home/ubuntu/dataset-cam/venv/bin/python app.py --host 0.0.0.0 --port 5000 --device /dev/video0
   ```
2. Copy and enable the service:
   ```bash
   sudo cp dataset-cam.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable dataset-cam
   sudo systemctl start dataset-cam
   ```
3. Check status:
   ```bash
   sudo systemctl status dataset-cam
   ```

---

## 🐳 Docker Deployment (Optional)

If you prefer running inside Docker:

```bash
docker compose up -d --build
```

The `docker-compose.yml` mounts `/dev/video0` directly into the container and binds port `5000`.

---

## 🔧 Troubleshooting

### 1. Permission Denied on `/dev/video0`
If you see `Permission denied: '/dev/video0'`:
```bash
sudo usermod -a -G video $USER
# Activate immediately in current shell:
newgrp video
```

### 2. Check Which Video Devices Exist
List all detected video capture devices on your Ubuntu server:
```bash
v4l2-ctl --list-devices
# or
ls -l /dev/video*
```

### 3. Camera Busy or In Use
Check if another process (e.g. ffmpeg, motion) is locking the camera:
```bash
sudo fuser /dev/video0
```

### 4. Custom Camera Resolution or Device Index
You can specify a different device (e.g. `/dev/video1`) or resolution via CLI flags:
```bash
./run.sh --device /dev/video1 --width 1920 --height 1080 --port 8080
```
Or switch it dynamically in the web app UI under **⚙️ Settings**.

---

## 📦 This project's dataset

`dataset/` holds the images captured for the ALS assembly trainer: 418x280 crops of the work
box from a Logitech C270 at 1280x720, split 80:20 into `train/` and `test/`. Upload `train/` to
Edge Impulse as **Training** data and `test/` as **Testing** data, one Edge Impulse project per model.

| Prefix | What the image shows | Step | Model | Train | Test |
|---|---|---|---|---|---|
| COK | cover placed correctly | 2 | ALS1 | 55 | 15 |
| CON | cover placed wrong | 2 | ALS1 | 42 | 11 |
| CA1O | BMS placed on the cover | 3-4 | ALS2 | 62 | 16 |
| CA2O | battery connected to the BMS | 5 | ALS3 | 39 | 10 |
| CA3O | output JST connector connected | 6 | ALS4 | 34 | 9 |
| H | housing the right way up | 7 | ALS5 | 27 | 7 |
| HN | housing upside down | 7 | ALS5 | 28 | 8 |
| HBN | buttons not inserted | 8 | ALS6 | 47 | 13 |
| HBO | buttons inserted | 8 | ALS6 | 23 | 7 |
| HUO | main board placed | 9 | ALS7 | 34 | 9 |
| HCUO | battery connected to the board (043-070: cover closed, used for ALS9) | 10-11 | ALS8, ALS9 | 59 | 15 |

The trained models are attached to the repo's v1.0 Release; see
[projection-app/eim/README.md](../projection-app/eim/README.md).
