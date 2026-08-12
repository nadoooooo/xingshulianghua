#!/bin/zsh

set -u

SCRIPT_PATH="$0"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
PLIST_ID="com.xingshu.quant.dashboard"
PORT="8770"
USER_ID="$(id -u)"
USER_HOME="$(dscl . -read "/Users/${USER}" NFSHomeDirectory 2>/dev/null | awk '{print $2}')"
USER_HOME="${USER_HOME:-/Users/${USER}}"
TARGET_DIR="${USER_HOME}/Library/LaunchAgents"
TARGET_PLIST="${TARGET_DIR}/${PLIST_ID}.plist"
SOURCE_PLIST="${PROJECT_DIR}/scripts/${PLIST_ID}.plist"
LOG_DIR="${PROJECT_DIR}/data/logs"

mkdir -p "$TARGET_DIR" "$LOG_DIR"

if [ ! -f "$SOURCE_PLIST" ]; then
  echo "找不到服务配置：$SOURCE_PLIST"
  exit 1
fi

if launchctl print "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1; then
  launchctl bootout "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1 || true
fi

for LISTENER_PID in $(lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null); do
  LISTENER_COMMAND="$(ps -p "$LISTENER_PID" -o command= 2>/dev/null || true)"
  if [[ "$LISTENER_COMMAND" == *"${PROJECT_DIR}/scripts/dashboard_server.py"* ]]; then
    kill "$LISTENER_PID" >/dev/null 2>&1 || true
    for _ in {1..20}; do
      if ! kill -0 "$LISTENER_PID" >/dev/null 2>&1; then
        break
      fi
      sleep 0.1
    done
  else
    echo "端口 ${PORT} 正被其他程序占用：$LISTENER_COMMAND"
    exit 1
  fi
done

cp "$SOURCE_PLIST" "$TARGET_PLIST"
if ! plutil -lint "$TARGET_PLIST" >/dev/null; then
  echo "服务配置校验失败：$TARGET_PLIST"
  exit 1
fi

launchctl enable "gui/${USER_ID}/${PLIST_ID}" >/dev/null 2>&1 || true
launchctl bootstrap "gui/${USER_ID}" "$TARGET_PLIST"
launchctl kickstart -k "gui/${USER_ID}/${PLIST_ID}"

URL="http://127.0.0.1:${PORT}"
READY=0
for _ in {1..30}; do
  if curl -fsS --max-time 3 "$URL/" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "常驻服务已提交，但控制台尚未就绪。"
  echo "日志：$LOG_DIR/dashboard_service.error.log"
  exit 1
fi

echo "星枢量化常驻服务已启动：$URL"
echo "关闭后台请运行：${PROJECT_DIR}/一键关闭后台.command"
/usr/bin/open "$URL"
