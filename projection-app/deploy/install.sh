#!/usr/bin/env bash
# One-time setup on the IQ8 (Ubuntu 24.04 server).
#   cd ~/als-trainer && sudo ./deploy/install.sh
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_USER="${SUDO_USER:-ubuntu}"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }

echo "== apt base"
apt-get update
apt-get install -y software-properties-common

echo "== Qualcomm QNN runtime (TFLite QNN delegate used by the .eim models)"
if ! grep -rqs "ubuntu-qcom-iot/qcom-ppa" /etc/apt/sources.list.d/; then
  add-apt-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
  apt-get update
fi
apt-get install -y libqnn1 libqnn-dev || echo "WARNING: QNN packages could not be installed"

echo "== Python, camera tools, fonts"
apt-get install -y python3 python3-numpy python3-opencv python3-pygame python3-pil python3-yaml \
  fonts-dejavu-core v4l-utils rsync

echo "== Minimal X server for the projector (no desktop environment)"
apt-get install -y --no-install-recommends xserver-xorg-core xserver-xorg-input-libinput \
  xserver-xorg-legacy xinit x11-xserver-utils
cat > /etc/X11/Xwrapper.config <<EOF
allowed_users=anybody
needs_root_rights=yes
EOF
# Software drawing (Qualcomm's Adreno GL stack is not used by X) and never blank the projector
mkdir -p /etc/X11/xorg.conf.d
cat > /etc/X11/xorg.conf.d/10-als-trainer.conf <<EOF
Section "Device"
    Identifier "kms"
    Driver "modesetting"
    Option "AccelMethod" "none"
EndSection
Section "ServerFlags"
    Option "BlankTime" "0"
    Option "StandbyTime" "0"
    Option "SuspendTime" "0"
    Option "OffTime" "0"
EndSection
EOF
for g in video render input tty; do
  getent group "$g" >/dev/null && usermod -aG "$g" "$APP_USER"
done

chmod +x "$APP_DIR"/deploy/*.sh
if ls "$APP_DIR"/eim/*.eim >/dev/null 2>&1; then
  chmod +x "$APP_DIR"/eim/*.eim
else
  echo "WARNING: no models in $APP_DIR/eim yet (see eim/README.md)"
fi

echo "== systemd service (als-trainer)"
sed -e "s#@APP_DIR@#$APP_DIR#g" -e "s#@APP_USER@#$APP_USER#g" \
  "$APP_DIR/deploy/als-trainer.service" > /etc/systemd/system/als-trainer.service
systemctl daemon-reload

echo
echo "== QNN delegate check (should NOT say 'not found'):"
ldd "$APP_DIR/eim/als1.eim" | grep -i qnn || true
echo
echo "Done."
echo "  start now:      sudo systemctl start als-trainer"
echo "  start at boot:  sudo systemctl enable als-trainer"
echo "  logs:           journalctl -u als-trainer -f    and    $APP_DIR/logs/"
