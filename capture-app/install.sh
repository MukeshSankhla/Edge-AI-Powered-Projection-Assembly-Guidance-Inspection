#!/usr/bin/env bash
# ==============================================================================
# Installer Script for Ubuntu Server - WebCam ML Dataset Collector
# ==============================================================================

set -e

echo "=========================================================="
echo " 🛠️  Installing WebCam ML Dataset Collector for Ubuntu Server"
echo "=========================================================="

# 1. Check if running on Linux
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
  echo "[1/4] Installing system dependencies (Python venv, v4l-utils, OpenGL libs)..."
  if command -v apt-get &> /dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y python3-pip python3-venv v4l-utils libgl1 libglib2.0-0
  fi

  # 2. Add current user to video group for /dev/video0 permissions
  echo "[2/4] Ensuring user '$USER' has access to /dev/video* devices..."
  if ! groups "$USER" | grep &>/dev/null '\bvideo\b'; then
    sudo usermod -a -G video "$USER"
    echo "  -> Added $USER to 'video' group."
    echo "  -> Note: You may need to log out and log back in (or run 'newgrp video') for group changes to take effect."
  else
    echo "  -> User is already in 'video' group."
  fi
else
  echo "[1/4] Non-Linux system detected. Skipping apt system package installation."
fi

# 3. Create Python Virtual Environment
echo "[3/4] Setting up Python virtual environment (venv)..."
if [ ! -d "venv" ]; then
  python3 -m venv venv
  echo "  -> Created virtual environment at ./venv"
else
  echo "  -> Virtual environment already exists at ./venv"
fi

# 4. Install Python Dependencies
echo "[4/4] Installing Python packages from requirements.txt..."
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

chmod +x run.sh app.py 2>/dev/null || true

echo ""
echo "=========================================================="
echo " ✅ Installation Complete!"
echo "=========================================================="
echo "To start the application, run:"
echo "    ./run.sh"
echo ""
echo "Or with custom options:"
echo "    ./run.sh --port 5000 --device /dev/video0"
echo "=========================================================="
