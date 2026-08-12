#!/bin/zsh

set -u

SCRIPT_PATH="$0"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
exec "$PROJECT_DIR/scripts/install_macos_service.command"
