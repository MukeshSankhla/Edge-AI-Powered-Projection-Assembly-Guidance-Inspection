#!/usr/bin/env bash
# Copy the trainer from this computer to the IQ8:
#   ./deploy/push.sh ubuntu@<iq8-address>
set -euo pipefail
TARGET="${1:?usage: deploy/push.sh user@host}"
cd "$(dirname "$0")/.."
rsync -avz --progress \
  --exclude '.DS_Store' --exclude 'logs/' --exclude 'captures/' --exclude '__pycache__/' \
  ./ "$TARGET:als-trainer/"
