from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.runtime_paths import cpu_environment, runtime_dirs, virtualenv_python


DIRS = runtime_dirs(ROOT)
PID_FILE = DIRS["runtime"] / "dashboard.pid"
STATE_FILE = DIRS["runtime"] / "dashboard.json"
LOG_FILE = DIRS["logs"] / "dashboard_service.log"
ERROR_LOG_FILE = DIRS["logs"] / "dashboard_service.error.log"


def _url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _ready(port: int, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"{_url(port)}/", timeout=timeout) as response:
            return 200 <= int(response.status) < 500
    except Exception:
        return False


def _read_pid() -> int | None:
    try:
        value = int(PID_FILE.read_text(encoding="utf-8").strip())
        return value if value > 0 else None
    except (OSError, ValueError):
        return None


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            check=False,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _write_state(pid: int, port: int) -> None:
    PID_FILE.write_text(str(pid), encoding="utf-8")
    STATE_FILE.write_text(
        json.dumps({"pid": pid, "port": port, "url": _url(port)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _clear_state() -> None:
    PID_FILE.unlink(missing_ok=True)
    STATE_FILE.unlink(missing_ok=True)


def start(port: int, open_browser: bool = True) -> int:
    if _ready(port):
        print(f"星枢量化已经在运行：{_url(port)}")
        if open_browser:
            webbrowser.open(_url(port))
        return 0

    old_pid = _read_pid()
    if old_pid and not _process_exists(old_pid):
        _clear_state()

    environment = dict(os.environ)
    environment.update(cpu_environment())
    command = [
        str(virtualenv_python(ROOT)),
        "-B",
        str(ROOT / "scripts" / "dashboard_server.py"),
        str(port),
    ]
    creationflags = 0
    popen_kwargs: dict = {}
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    with LOG_FILE.open("ab") as output, ERROR_LOG_FILE.open("ab") as error:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=error,
            **popen_kwargs,
        )
    _write_state(process.pid, port)

    for _ in range(40):
        if _ready(port):
            print(f"星枢量化已启动：{_url(port)}")
            if open_browser:
                webbrowser.open(_url(port))
            return 0
        if process.poll() is not None:
            break
        time.sleep(0.5)

    print(f"控制台未能启动，请查看日志：{ERROR_LOG_FILE}", file=sys.stderr)
    if process.poll() is not None:
        _clear_state()
    return 1


def stop() -> int:
    pid = _read_pid()
    if not pid:
        print("没有找到由便携启动器运行的星枢量化后台。")
        return 0
    if not _process_exists(pid):
        _clear_state()
        print("后台已经停止，已清理旧运行状态。")
        return 0

    if os.name == "nt":
        result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
        ok = result.returncode == 0
    else:
        try:
            os.kill(pid, signal.SIGTERM)
            ok = True
        except OSError:
            ok = False
    for _ in range(30):
        if not _process_exists(pid):
            _clear_state()
            print("星枢量化后台已关闭。")
            return 0
        time.sleep(0.2)
    if ok:
        print("已发送关闭指令，但进程仍在退出中。", file=sys.stderr)
    else:
        print("关闭后台失败。", file=sys.stderr)
    return 1


def status(port: int) -> int:
    pid = _read_pid()
    running = bool(pid and _process_exists(pid))
    ready = _ready(port)
    print(json.dumps({"running": running, "ready": ready, "pid": pid, "url": _url(port)}, ensure_ascii=False))
    return 0 if ready else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="星枢量化跨平台控制台管理器")
    parser.add_argument("action", choices=["start", "stop", "restart", "status"])
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.action == "start":
        return start(args.port, not args.no_browser)
    if args.action == "stop":
        return stop()
    if args.action == "restart":
        stop()
        return start(args.port, not args.no_browser)
    return status(args.port)


if __name__ == "__main__":
    raise SystemExit(main())

