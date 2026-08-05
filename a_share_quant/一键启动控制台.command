#!/bin/zsh

set -u

SCRIPT_PATH="$0"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_PYTHON="${PROJECT_DIR}/.venv/bin/python"
PORT="8770"
URL="http://127.0.0.1:${PORT}"
LOG_FILE="/private/tmp/xingshu_quant_dashboard_${PORT}.log"
PID_FILE="/private/tmp/xingshu_quant_dashboard_${PORT}.pid"

if [ -x "$PROJECT_PYTHON" ]; then
  PYTHON_BIN="$PROJECT_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "启动失败：未找到可用的 Python 3。"
  echo "请安装 Python 3，或恢复项目目录中的 .venv 环境。"
  read -k 1 "?按任意键关闭窗口..."
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "启动失败：系统缺少 curl，无法检查控制台状态。"
  read -k 1 "?按任意键关闭窗口..."
  exit 1
fi

cd "$PROJECT_DIR" || exit 1

is_dashboard_ready() {
  curl -fsS --max-time 3 "${URL}/" >/dev/null 2>&1
}

if ! is_dashboard_ready; then
  echo "正在启动星枢量化服务……"
  : >"$LOG_FILE"
  nohup env PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" -B \
    "$PROJECT_DIR/scripts/dashboard_server.py" "$PORT" \
    >>"$LOG_FILE" 2>&1 </dev/null &
  SERVER_PID=$!
  echo "$SERVER_PID" >"$PID_FILE"
  disown "$SERVER_PID" 2>/dev/null || true

  READY=0
  for _ in {1..30}; do
    if is_dashboard_ready; then
      READY=1
      break
    fi
    sleep 1
  done

  if [ "$READY" -ne 1 ]; then
    echo "控制台启动失败，日志如下："
    echo "----------------------------------------"
    tail -n 40 "$LOG_FILE" 2>/dev/null || true
    echo "----------------------------------------"
    echo "完整日志：$LOG_FILE"
    read -k 1 "?按任意键关闭窗口..."
    exit 1
  fi
fi

echo "星枢量化已启动：${URL}"
echo "日志文件：${LOG_FILE}"
/usr/bin/open "$URL"
