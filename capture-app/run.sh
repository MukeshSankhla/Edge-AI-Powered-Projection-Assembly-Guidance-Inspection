#!/usr/bin/env bash
# ==============================================================================
# Launch Script for WebCam ML Dataset Collector
# Automatically binds to 0.0.0.0 and prints remote access URLs
# ==============================================================================

# Determine Python binary
if [ -f "./venv/bin/python" ]; then
  PYTHON="./venv/bin/python"
elif command -v python3 &> /dev/null; then
  PYTHON="python3"
else
  echo "[ERROR] Python 3 not found. Please run ./install.sh first."
  exit 1
fi

# Detect Local LAN IP for remote access instructions
SERVER_IP=""
if command -v hostname &> /dev/null; then
  SERVER_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
fi
if [ -z "$SERVER_IP" ] && command -v ip &> /dev/null; then
  SERVER_IP=$(ip route get 1 2>/dev/null | awk '{print $(NF-2);exit}')
fi
if [ -z "$SERVER_IP" ]; then
  SERVER_IP="<UBUNTU-SERVER-IP>"
fi

PORT="${PORT:-5000}"
DEVICE="${CAMERA_DEVICE:-/dev/video0}"

echo "=========================================================="
echo " 🚀 Launching ML Dataset Collector Web App"
echo "=========================================================="
echo "  • Ubuntu Server IP:  ${SERVER_IP}"
echo "  • Port:              ${PORT}"
echo "  • Webcam Device:     ${DEVICE}"
echo "----------------------------------------------------------"
echo "  🌐 Open this URL in your remote browser:"
echo "     👉 http://${SERVER_IP}:${PORT}"
echo "=========================================================="
echo ""

# Run Flask Application
exec "$PYTHON" app.py --host 0.0.0.0 --port "$PORT" --device "$DEVICE" "$@"
