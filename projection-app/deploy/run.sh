#!/usr/bin/env bash
# X session for the trainer. Started by the systemd service (via xinit),
# or by hand from SSH:  ./deploy/start.sh
# The app is restarted whenever it exits (Ctrl+Q, a crash, or "quit" in control.cmd,
# which is how updated code gets loaded). "stop" in control.cmd ends the session.
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
xset s off -dpms s noblank 2>/dev/null || true   # never blank the projector
cd "$APP_DIR"
while true; do
  python3 trainer/app.py "$@"
  [ $? -eq 10 ] && exit 0
  sleep 1
done
