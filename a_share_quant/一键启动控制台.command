#!/bin/zsh

set -u

SCRIPT_PATH="$0"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3)"
fi

# Cleanly retire the legacy launchd service before using the portable manager.
PLIST_ID="com.xingshu.quant.dashboard"
USER_ID="$(id -u)"
launchctl disable "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1 || true
launchctl bootout "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1 || true

exec "$PYTHON" -B "$PROJECT_DIR/scripts/dashboard_control.py" start --port 8770
