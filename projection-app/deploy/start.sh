#!/usr/bin/env bash
# Start the trainer on the projector by hand (e.g. from SSH) without the service.
# Extra arguments go to app.py, e.g.  ./deploy/start.sh --debug --start-step 4
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${DISPLAY:-}" ]; then
  exec "$APP_DIR/deploy/run.sh" "$@"
fi
exec xinit "$APP_DIR/deploy/run.sh" "$@" -- :0 vt7 -nocursor -nolisten tcp
