import html
import datetime as dt
import hashlib
from importlib import import_module, util
import json
import math
import os
import re
import signal
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

ORIGINAL_SUBPROCESS_RUN = subprocess.run

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime_paths import configure_cpu_runtime, runtime_dirs, virtualenv_python

configure_cpu_runtime()

import yaml
import pandas as pd

from scripts.update_universe_lists import classify_etf, classify_stock, load_cached_stock_industries, write_markdown
from src.backtest_engine import (
    OUTCOME_LABELS,
    backtest_analysis_payload,
    backtest_dashboard_payload,
    update_backtest_results,
)
from src.email_notifications import (
    email_config_status,
    latest_portfolio_refresh,
    latest_report_entries,
    save_email_config,
    send_email_notification,
)
from src.cycle_engine import (
    CYCLE_FEATURE_COLUMNS,
    CYCLE_LABELS,
    CYCLE_MODEL_LABELS,
    active_cycle_manifest,
    cycle_status_payload as cycle_engine_status_payload,
    load_cycle_config,
    run_cycle_training,
    scan_cycle_predictions,
    validate_cycle_training_config,
)
from src.historical_experiment import (
    _metrics as historical_experiment_metrics,
    list_historical_experiments,
    load_historical_experiment,
    run_historical_experiment,
    validate_historical_experiment_config,
)
from src.ml_engine import (
    FEATURE_COLUMNS,
    MODEL_LABELS,
    PERIOD_HORIZONS,
    active_ml_manifest,
    load_ml_config,
    ml_status_payload as ml_engine_status_payload,
    run_ml_training,
    validate_ml_training_config,
)
from src.incremental_update import parse_date_value, read_json
from src.business_dates import latest_common_market_date
from src.model_governance import evaluate_challenger_promotion, model_governance_payload
from src.portfolio_engine import (
    build_executable_portfolio,
    delete_portfolio_holding,
    ensure_portfolio_schema,
    list_portfolio_holdings,
    set_portfolio_manual_selection,
    upsert_portfolio_holding,
)
from src.portfolio_validation import (
    industry_volume_ranking_payload,
    portfolio_pnl_calendar_payload,
    portfolio_profit_ranking_payload,
    portfolio_trade_detail_payload,
    portfolio_validation_payload,
    update_portfolio_validation,
)
from src.quant_app import (
    DATABASE_DISPLAY_NAME,
    DEFAULT_RECOMMENDATION_ALGORITHM,
    DEFAULT_REPORT_TITLE,
    PLATFORM_NAME,
    QuantApp,
    _configured_pool_path,
    _normalize_algorithm_key,
    _report_date_window,
)
from src.symbols import filter_non_beijing_stocks, is_beijing_stock


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"
BACKTEST_LOCK = threading.Lock()
REPORT_SYNC_LOCK = threading.Lock()
REPORT_BATCH_LOCK = threading.Lock()
DATA_REPORT_BACKFILL_LOCK = threading.Lock()
DATA_REPORT_BACKFILL_STATE_LOCK = threading.Lock()
POOL_WRITE_LOCK = threading.Lock()
DATA_UPDATE_LOCK = threading.Lock()
DATA_UPDATE_STATE_LOCK = threading.Lock()
TASK_HISTORY_LOCK = threading.Lock()
# SQLite 允许多读，但同一时刻只能有一个写事务。页面初始化会并发请求多个
# 接口，而这些接口会做建表、报告同步和任务状态清理，因此需要统一的进程内
# 写锁，并给跨进程（例如报告脚本）写入留出足够的 busy 等待时间。
DB_WRITE_LOCK = threading.RLock()
SQLITE_TIMEOUT_SECONDS = 60
SQLITE_BUSY_TIMEOUT_MS = 60000
DATA_UPDATE_TIMEOUT_SECONDS = 3 * 60 * 60
DATA_UPDATE_STATE = {
    "running": False,
    "command": None,
    "trigger": None,
    "requested_at": None,
    "started_at": None,
    "completed_at": None,
    "last_success_at": None,
    "last_error": None,
    "waiting_manual": 0,
}
DATA_REPORT_BACKFILL_STATE = {
    "running": False,
    "phase": "idle",
    "message": "尚未启动历史数据报告补齐",
    "percent": 0.0,
    "started_at": None,
    "completed_at": None,
    "task_id": None,
    "current_date": None,
    "total_days": 0,
    "completed_days": 0,
    "failed_days": 0,
    "dates": [],
    "results": [],
    "error": None,
}
DATA_UPDATE_SCHEDULER_STOP = threading.Event()
TASK_PROCESS_LOCK = threading.RLock()
TASK_PROCESS_IDS: dict[str, set[int]] = {}
TASK_PROCESSES: dict[str, dict[int, subprocess.Popen]] = {}
TASK_CANCEL_EVENTS: dict[str, threading.Event] = {}


def _task_cancel_event(task_id: str) -> threading.Event:
    key = str(task_id or "").strip()
    with TASK_PROCESS_LOCK:
        return TASK_CANCEL_EVENTS.setdefault(key, threading.Event())


def _register_task_process(task_id: str, pid: int, process: subprocess.Popen | None = None) -> None:
    if not task_id or not pid:
        return
    with TASK_PROCESS_LOCK:
        TASK_PROCESS_IDS.setdefault(str(task_id), set()).add(int(pid))
        if process is not None:
            TASK_PROCESSES.setdefault(str(task_id), {})[int(pid)] = process


def _unregister_task_process(task_id: str, pid: int) -> None:
    with TASK_PROCESS_LOCK:
        pids = TASK_PROCESS_IDS.get(str(task_id))
        if pids:
            pids.discard(int(pid))
            processes = TASK_PROCESSES.get(str(task_id))
            if processes:
                processes.pop(int(pid), None)
                if not processes:
                    TASK_PROCESSES.pop(str(task_id), None)
            if not pids:
                TASK_PROCESS_IDS.pop(str(task_id), None)


def _task_cancelled(task_id: str) -> bool:
    with TASK_PROCESS_LOCK:
        event = TASK_CANCEL_EVENTS.get(str(task_id))
    return bool(event and event.is_set())


def _terminate_task_processes(task_id: str, *, mark_cancel: bool = True) -> list[int]:
    with TASK_PROCESS_LOCK:
        event = TASK_CANCEL_EVENTS.setdefault(str(task_id), threading.Event())
        if mark_cancel:
            event.set()
        pids = sorted(TASK_PROCESS_IDS.get(str(task_id), set()))
    terminated: list[int] = []
    for pid in pids:
        stopped = False
        try:
            if os.name == "nt":
                result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
                if result.returncode == 0:
                    stopped = True
            else:
                os.kill(pid, signal.SIGTERM)
                stopped = True
        except (OSError, ValueError):
            pass
        if not stopped:
            with TASK_PROCESS_LOCK:
                process = TASK_PROCESSES.get(str(task_id), {}).get(pid)
            try:
                if process is not None:
                    process.kill()
                else:
                    os.kill(pid, signal.SIGTERM)
                stopped = True
            except (OSError, ValueError):
                pass
        if stopped:
            terminated.append(pid)
    return terminated


def _set_task_process_pid(task_id: str, pid: int | None, db_path: Path | None = None) -> None:
    """把当前任务的子进程 PID 镜像到任务历史，便于服务重载后仍可尝试终止。"""
    if not task_id:
        return
    try:
        with DB_WRITE_LOCK, open_dashboard_db(db_path or DB_PATH) as conn:
            conn.execute(
                "UPDATE system_task_runs SET process_id = ?, last_event_at = ? WHERE task_id = ? AND status = 'running'",
                (int(pid) if pid else None, dt.datetime.now().isoformat(timespec="seconds"), str(task_id)),
            )
    except Exception:
        # PID 镜像失败不应阻塞实际任务；内存登记仍可用于本进程内终止。
        pass


def _run_task_subprocess(task_id: str, command: list[str], *, cwd: str, timeout: int, env: dict, db_path: Path | None = None) -> tuple[int, str]:
    """运行可被任务历史按钮终止的子进程。"""
    if _task_cancelled(task_id):
        return 130, "任务已被用户终止"
    process = subprocess.Popen(
        command, cwd=cwd, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, env=env,
        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
    )
    _register_task_process(task_id, process.pid, process)
    _set_task_process_pid(task_id, process.pid, db_path)
    try:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _terminate_task_processes(task_id, mark_cancel=False)
            output, _ = process.communicate(timeout=10)
            return 124, f"{str(output or exc.stdout or '')[-12000:]}\n任务运行超过{timeout}秒，已终止。"
        if _task_cancelled(task_id):
            return 130, f"{str(output or '')[-12000:]}\n任务已被用户终止。"
        return int(process.returncode or 0), str(output or "")[-12000:]
    finally:
        _unregister_task_process(task_id, process.pid)
        _set_task_process_pid(task_id, None, db_path)


def open_dashboard_db(db_path: Path | None = None, *, timeout: float = SQLITE_TIMEOUT_SECONDS):
    """打开仪表盘 SQLite 连接并统一配置忙等待。"""
    selected_db = db_path or DB_PATH
    selected_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(selected_db, timeout=timeout)
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    return conn
HISTORICAL_EXPERIMENT_RUN_LOCK = threading.Lock()
HISTORICAL_EXPERIMENT_STATE_LOCK = threading.Lock()
HISTORICAL_EXPERIMENT_STATE = {
    "running": False,
    "phase": "idle",
    "message": "尚未启动历史随机截点盲测",
    "percent": 0.0,
    "started_at": None,
    "completed_at": None,
    "experiment_id": None,
    "output_dir": None,
    "error": None,
    "config": None,
    "result": None,
}
ML_TRAINING_RUN_LOCK = threading.Lock()
ML_TRAINING_STATE_LOCK = threading.Lock()
ML_TRAINING_STATE = {
    "running": False,
    "phase": "idle",
    "message": "尚未启动机器学习训练",
    "percent": 0.0,
    "started_at": None,
    "completed_at": None,
    "training_run_id": None,
    "output_dir": None,
    "error": None,
    "config": None,
    "result": None,
    "automatic": False,
}
ML_DATA_REVALIDATION_RUN_LOCK = threading.Lock()
ML_DATA_REVALIDATION_STATE_LOCK = threading.Lock()
ML_DATA_REVALIDATION_STATE = {
    "running": False,
    "phase": "idle",
    "message": "尚未启动数据更新并重新验证",
    "percent": 0.0,
    "started_at": None,
    "completed_at": None,
    "task_id": None,
    "data_update_run_id": None,
    "training_run_id": None,
    "error": None,
    "config": None,
    "result": None,
}
CYCLE_TRAINING_RUN_LOCK = threading.Lock()
CYCLE_TRAINING_STATE_LOCK = threading.Lock()
CYCLE_TRAINING_STATE = {
    "running": False,
    "phase": "idle",
    "message": "尚未启动周期顶底训练",
    "percent": 0.0,
    "started_at": None,
    "completed_at": None,
    "training_run_id": None,
    "output_dir": None,
    "error": None,
    "config": None,
    "result": None,
}
CYCLE_DATA_REVALIDATION_RUN_LOCK = threading.Lock()
CYCLE_DATA_REVALIDATION_STATE_LOCK = threading.Lock()
CYCLE_DATA_REVALIDATION_STATE = {
    "running": False,
    "phase": "idle",
    "message": "尚未启动周期顶底数据更新并重新验证",
    "percent": 0.0,
    "started_at": None,
    "completed_at": None,
    "task_id": None,
    "data_update_run_id": None,
    "training_run_id": None,
    "error": None,
    "config": None,
    "result": None,
}
PYTHON = virtualenv_python(ROOT)
runtime_dirs(ROOT)
FULL_TRAINING_MAX_ROWS = 500_000
FULL_VALIDATION_MAX_ROWS = 200_000

COMMANDS = {
    "update_all_data": [str(PYTHON), "-B", str(ROOT / "scripts" / "update_all_data.py")],
    "update_history_cache": [str(PYTHON), "-B", str(ROOT / "scripts" / "update_history_cache.py")],
    "update_market_snapshot": [str(PYTHON), "-B", str(ROOT / "scripts" / "update_market_snapshot.py")],
    "run_daily": [str(PYTHON), "-B", str(ROOT / "scripts" / "run_daily.py")],
    "run_weekly": [str(PYTHON), "-B", str(ROOT / "scripts" / "run_weekly.py")],
    "run_monthly": [str(PYTHON), "-B", str(ROOT / "scripts" / "run_monthly.py")],
    "test_vnpy": [str(PYTHON), "-B", str(ROOT / "scripts" / "test_vnpy_deploy.py")],
    "test_gateway": [str(PYTHON), "-B", str(ROOT / "scripts" / "test_vnpy_gateway.py")],
}
COMMAND_LABELS = {
    "update_all_data": "检查并更新增量数据",
    "update_history_cache": "补齐历史缺口（手动）",
    "update_market_snapshot": "刷新盘中实时行情",
    "run_daily": "生成日报",
    "run_weekly": "生成周报",
    "run_monthly": "生成月报",
    "run_all_reports": "一键生成所有报告",
    "backfill_data_reports": "一键补齐数据报告",
    "test_vnpy": "测试 vn.py 部署",
    "test_gateway": "测试网关安装",
}
GATEWAY_CANDIDATES = [
    ("vnpy_okx", "OkxGateway", "OKX", "本地已验证：可注册到MainEngine；需要OKX账号才能连接实盘行情/交易"),
    ("vnpy_xtp", "XtpGateway", "XTP", "A股股票/ETF网关；本机安装失败，缺少XTP原生SDK库xtpquoteapi"),
    ("vnpy_ctp", "CtpGateway", "CTP", "期货网关；不是A股股票/ETF网关"),
]
REPORT_COMMANDS = {"run_daily", "run_weekly", "run_monthly"}
VALID_SCOPES = {"all", "sh", "cyb", "kcb"}
REPORT_SCOPES = ("all", "sh", "cyb", "kcb")
BATCH_REPORT_SCOPES = ("all",)
REPORT_SCOPE_LABELS = {
    "all": "全部",
    "sh": "沪深股市",
    "cyb": "创业板",
    "kcb": "科创板",
}
REPORT_PERIOD_LABELS = {"daily": "日报", "weekly": "周报", "monthly": "月报"}
REPORT_PERIODS = tuple(REPORT_PERIOD_LABELS)
ALGORITHM_GUIDE_DIR = Path("docs") / "algorithm_guides"
ALGORITHM_GUIDE_LOCK = threading.Lock()
EXPLICIT_REPORT_PERIODS = {
    "balanced": frozenset(REPORT_PERIODS),
    "multi_timeframe_rotation": frozenset({"daily"}),
}
MARKDOWN_CATEGORIES = (
    ("all", "全部文档"),
    ("training", "训练报告"),
    ("historical", "历史盲测报告"),
    ("data_signal", "数据信号报告"),
    ("daily", "日报"),
    ("weekly", "周报"),
    ("monthly", "月报"),
    ("guide", "说明文档"),
    ("other", "其他"),
)
ASSET_TYPE_LABELS = {"stock": "个股", "etf": "ETF"}
SIGNAL_TYPE_LABELS = {
    "buy_watch": "买入观察",
    "watch": "观察",
    "grid_watch": "网格观察",
    "cycle_bottom_opportunity": "周期底部机会",
    "cycle_top_risk": "周期顶部风险",
}
STRATEGY_LABELS = {
    "trend_following": "趋势跟随",
    "mean_reversion": "均值回归/低吸",
    "stock_observation": "个股观察",
    "grid": "ETF 网格",
    "etf_rotation": "ETF 轮动",
    "etf_rotation_spot_fallback": "ETF 实时轮动观察",
    "daily_trigger": "日报趋势触发",
    "daily_low_buy": "日报低吸",
    "daily_etf_trigger": "日报 ETF 触发",
    "weekly_trend_continuation": "周报趋势延续",
    "weekly_etf_rotation": "周报 ETF 轮动",
    "monthly_core_allocation": "月报核心配置",
    "monthly_etf_allocation": "月报 ETF 配置",
    "mtf_stock_daily_setup": "多周期个股日报执行",
    "mtf_stock_weekly_rank": "多周期个股周度排名",
    "mtf_stock_monthly_core": "多周期个股月度核心池",
    "mtf_etf_daily_execution": "多周期 ETF 日报执行",
    "mtf_etf_weekly_rotation": "多周期 ETF 周度轮动",
    "mtf_etf_monthly_allocation": "多周期 ETF 月度方向",
    "cycle_short_bottom": "短周期底部机会",
    "cycle_medium_bottom": "中线周周期底部机会",
    "cycle_long_bottom": "长周期底部机会",
    "cycle_short_top": "短周期顶部风险",
    "cycle_medium_top": "中线周周期顶部风险",
    "cycle_long_top": "长周期顶部风险",
}
RECOMMENDATION_VOLUME_COLUMNS = {
    "data_trade_date": "TEXT",
    "daily_volume": "REAL",
    "daily_amount": "REAL",
    "volume_ratio_5": "REAL",
    "volume_ratio_20": "REAL",
    "amount_ratio_5": "REAL",
    "amount_ratio_20": "REAL",
    "turnover_rate": "REAL",
    "volume_strength": "REAL",
    "volume_score": "REAL NOT NULL DEFAULT 0",
    "volume_state": "TEXT",
    "cycle_used": "INTEGER NOT NULL DEFAULT 0",
    "cycle_key": "TEXT",
    "cycle_label": "TEXT",
    "cycle_signal": "TEXT",
    "cycle_model_key": "TEXT",
    "cycle_model_label": "TEXT",
    "cycle_training_run_id": "TEXT",
    "cycle_top_probability": "REAL",
    "cycle_bottom_probability": "REAL",
    "cycle_rule_top_probability": "REAL",
    "cycle_rule_bottom_probability": "REAL",
    "cycle_quality_score": "REAL",
    "cycle_confidence": "REAL",
    "cycle_explanation": "TEXT",
}
MARKDOWN_IGNORE_PARTS = {".git", ".venv", ".venv-windows", "lianghua-env", ".pytest_cache", "__pycache__"}
CONFIG_PATHS = {
    "data": ROOT / "configs" / "data.yaml",
    "strategy": ROOT / "configs" / "strategy.yaml",
    "risk": ROOT / "configs" / "risk.yaml",
    "report": ROOT / "configs" / "report.yaml",
}
CONFIG_LABELS = {
    "data": "数据与股票池参数",
    "strategy": "策略参数",
    "risk": "风控参数",
    "report": "报告与日期窗口参数",
}

POOL_ASSETS = {
    "stock": {
        "label": "个股",
        "config_key": "stock_pool_file",
        "default_path": "lists/stocks.csv",
        "spot_path": "data/cache/spot/stock_zh_a_spot_em.csv",
        "spot_table": "stock_spot",
        "pool_table": "stock_list",
        "columns": [
            "code", "name", "enabled", "market_cap", "float_market_cap", "amount",
            "price", "pct_change", "industry", "category", "note", "manual_added",
        ],
    },
    "etf": {
        "label": "ETF",
        "config_key": "etf_pool_file",
        "default_path": "lists/etfs.csv",
        "spot_path": "data/cache/spot/fund_etf_spot_em.csv",
        "spot_table": "etf_spot",
        "pool_table": "etf_list",
        "columns": [
            "code", "name", "enabled", "type", "category", "tracking", "scale",
            "amount", "price", "pct_change", "note", "manual_added",
        ],
    },
}


def load_config(root: Path = ROOT) -> dict:
    with (root / "configs" / "data.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def config_bundle_payload() -> dict:
    configs = {}
    for key, path in CONFIG_PATHS.items():
        configs[key] = {
            "label": CONFIG_LABELS[key],
            "path": path.relative_to(ROOT).as_posix(),
            "content": path.read_text(encoding="utf-8") if path.exists() else "",
        }
    return {
        "ok": True,
        "loaded_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "configs": configs,
        "pool_summary": pool_summary_payload(),
    }


def parse_config_texts(raw_configs: dict | None) -> tuple[dict[str, str], dict[str, dict]]:
    supplied = raw_configs if isinstance(raw_configs, dict) else {}
    texts: dict[str, str] = {}
    parsed: dict[str, dict] = {}
    errors = []
    for key, path in CONFIG_PATHS.items():
        content = supplied.get(key)
        if content is None:
            content = path.read_text(encoding="utf-8") if path.exists() else ""
        if not isinstance(content, str):
            errors.append(f"{CONFIG_LABELS[key]}：内容必须是 YAML 文本")
            continue
        if len(content.encode("utf-8")) > 2_000_000:
            errors.append(f"{CONFIG_LABELS[key]}：文件过大")
            continue
        texts[key] = content
        try:
            value = yaml.safe_load(content) or {}
        except yaml.YAMLError as exc:
            errors.append(f"{CONFIG_LABELS[key]}：YAML 语法错误：{exc}")
            continue
        if not isinstance(value, dict):
            errors.append(f"{CONFIG_LABELS[key]}：顶层必须是键值对")
            continue
        parsed[key] = value
    if errors:
        raise ValueError("\n".join(errors))
    return texts, parsed


def validate_config_values(parsed: dict[str, dict]) -> None:
    errors = []
    data_cfg = parsed.get("data", {})
    risk_cfg = parsed.get("risk", {})
    strategy_cfg = parsed.get("strategy", {})
    report_cfg = parsed.get("report", {})

    def number(value, label: str, minimum: float | None = None, maximum: float | None = None) -> float | None:
        try:
            result = float(value)
        except Exception:
            errors.append(f"{label}必须是数字")
            return None
        if minimum is not None and result < minimum:
            errors.append(f"{label}不能小于 {minimum}")
        if maximum is not None and result > maximum:
            errors.append(f"{label}不能大于 {maximum}")
        return result

    number(data_cfg.get("capital", 0), "data.capital", minimum=1)
    for key in ["min_market_cap", "min_etf_scale", "min_float_market_cap", "min_daily_amount", "min_etf_amount", "min_history_days", "lookback_days"]:
        if key in data_cfg:
            number(data_cfg[key], f"data.{key}", minimum=0)
    if "data_update_workers" in data_cfg:
        number(data_cfg["data_update_workers"], "data.data_update_workers", minimum=1, maximum=32)
    if "history_update_overlap_days" in data_cfg:
        number(data_cfg["history_update_overlap_days"], "data.history_update_overlap_days", minimum=1, maximum=120)
    if "history_start_date" in data_cfg:
        try:
            history_start = dt.date.fromisoformat(str(data_cfg["history_start_date"]))
            if history_start > dt.date.today():
                errors.append("data.history_start_date不能晚于今天")
        except ValueError:
            errors.append("data.history_start_date必须是 YYYY-MM-DD 格式日期")
    if "history_request_retries" in data_cfg:
        number(data_cfg["history_request_retries"], "data.history_request_retries", minimum=1, maximum=10)
    if "history_retry_delay_seconds" in data_cfg:
        number(data_cfg["history_retry_delay_seconds"], "data.history_retry_delay_seconds", minimum=0, maximum=30)
    if "data_update_timeout_hours" in data_cfg:
        number(data_cfg["data_update_timeout_hours"], "data.data_update_timeout_hours", minimum=0.25, maximum=12)
    for cooldown_key in [
        "history_retry_cooldown_minutes",
        "aux_retry_cooldown_minutes",
        "fundamental_retry_cooldown_minutes",
        "calendar_retry_cooldown_minutes",
        "snapshot_retry_cooldown_minutes",
    ]:
        if cooldown_key in data_cfg:
            number(data_cfg[cooldown_key], f"data.{cooldown_key}", minimum=0, maximum=1440)
    schedule_key = (
        "scheduled_incremental_update"
        if "scheduled_incremental_update" in data_cfg
        else "scheduled_full_update"
    )
    schedule_cfg = data_cfg.get(schedule_key, {})
    if not isinstance(schedule_cfg, dict):
        errors.append(f"data.{schedule_key}必须是键值对")
    else:
        schedule_times = schedule_cfg.get("times", [])
        if not isinstance(schedule_times, list):
            errors.append(f"data.{schedule_key}.times必须是时间列表")
        else:
            for raw_time in schedule_times:
                value = str(raw_time).strip()
                match = re.fullmatch(r"(\d{2}):(\d{2})", value)
                if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
                    errors.append(f"data.{schedule_key}.times包含无效时间：{value}")
        timezone_name = str(schedule_cfg.get("timezone", "Asia/Shanghai")).strip()
        try:
            ZoneInfo(timezone_name)
        except Exception:
            errors.append(f"data.{schedule_key}.timezone无效：{timezone_name}")
    for key, default, label in [
        ("stock_pool_file", "lists/stocks.csv", "个股池文件"),
        ("etf_pool_file", "lists/etfs.csv", "ETF 池文件"),
    ]:
        path = _configured_pool_path(ROOT, data_cfg, key, default)
        if not path.exists() or not path.is_file():
            errors.append(f"data.{key}：{label}不存在：{path}")

    for key, value in risk_cfg.items():
        if key.endswith("_pct"):
            number(value, f"risk.{key}", minimum=0, maximum=1)
    if "portfolio_correlation_threshold" in risk_cfg:
        number(
            risk_cfg["portfolio_correlation_threshold"],
            "risk.portfolio_correlation_threshold",
            minimum=-1,
            maximum=1,
        )
    if "portfolio_min_confirming_periods" in risk_cfg:
        number(
            risk_cfg["portfolio_min_confirming_periods"],
            "risk.portfolio_min_confirming_periods",
            minimum=1,
            maximum=3,
        )
    for group in ["trend", "mean_reversion"]:
        stop_value = strategy_cfg.get(group, {}).get("stop_loss_pct")
        if stop_value is not None:
            number(stop_value, f"strategy.{group}.stop_loss_pct", minimum=0.001, maximum=0.5)

    period_rules = strategy_cfg.get("period_rules", {})
    if not isinstance(period_rules, dict):
        errors.append("strategy.period_rules必须是键值对")
        period_rules = {}
    period_rule_limits = {
        "daily": {
            "volume_score_weight": (0.0, 5.0),
            "trigger_max_entry_gap_pct": (0.0, 0.30),
            "trigger_max_stop_risk_pct": (0.01, 0.50),
            "low_buy_max_invalid_gap_pct": (0.01, 0.50),
            "low_buy_max_stop_risk_pct": (0.01, 0.50),
            "etf_max_stop_risk_pct": (0.01, 0.50),
        },
        "weekly": {
            "volume_score_weight": (0.0, 5.0),
            "stock_max_stop_risk_pct": (0.01, 0.60),
            "etf_max_stop_risk_pct": (0.01, 0.50),
        },
        "monthly": {
            "volume_score_weight": (0.0, 5.0),
            "stock_max_stop_risk_pct": (0.01, 0.80),
            "etf_max_stop_risk_pct": (0.01, 0.60),
        },
    }
    for period, limits in period_rule_limits.items():
        cfg = period_rules.get(period, {})
        if not isinstance(cfg, dict):
            errors.append(f"strategy.period_rules.{period}必须是键值对")
            continue
        for key, (minimum, maximum) in limits.items():
            if key in cfg:
                number(cfg[key], f"strategy.period_rules.{period}.{key}", minimum=minimum, maximum=maximum)

    ml_cfg = strategy_cfg.get("machine_learning", {})
    if not isinstance(ml_cfg, dict):
        errors.append("strategy.machine_learning必须是键值对")
        ml_cfg = {}
    supported_ml_models = {"gradient_boosting", "xgboost"}
    configured_models = ml_cfg.get("models", list(supported_ml_models))
    if not isinstance(configured_models, list) or not configured_models:
        errors.append("strategy.machine_learning.models至少需要一个模型")
    elif any(str(model) not in supported_ml_models for model in configured_models):
        errors.append("strategy.machine_learning.models包含不支持的模型")
    configured_periods = ml_cfg.get("periods", ["daily", "weekly", "monthly"])
    if not isinstance(configured_periods, list) or not configured_periods:
        errors.append("strategy.machine_learning.periods至少需要一个周期")
    elif any(str(period) not in {"daily", "weekly", "monthly"} for period in configured_periods):
        errors.append("strategy.machine_learning.periods只支持daily/weekly/monthly")
    for key, minimum, maximum in [
        ("validation_folds", 1, 5),
        ("validation_fraction", 0.05, 0.30),
        ("max_training_rows", 5000, 500000),
        ("max_validation_rows", 1000, 200000),
        ("min_training_rows", 500, 500000),
        ("min_outcome_samples", 100, 1000000),
        ("retrain_min_new_results", 1, 1000000),
        ("retrain_max_age_days", 1, 3650),
        ("promotion_min_rank_ic", -1, 1),
        ("promotion_min_auc", 0, 1),
    ]:
        if key in ml_cfg:
            number(ml_cfg[key], f"strategy.machine_learning.{key}", minimum=minimum, maximum=maximum)

    cycle_cfg = strategy_cfg.get("cycle_turning", {})
    if not isinstance(cycle_cfg, dict):
        errors.append("strategy.cycle_turning必须是键值对")
    else:
        try:
            validate_cycle_training_config(cycle_cfg)
        except ValueError as exc:
            errors.extend(f"strategy.cycle_turning：{line}" for line in str(exc).splitlines() if line.strip())

    backtest_cfg = strategy_cfg.get("backtest", {})
    if not isinstance(backtest_cfg, dict):
        errors.append("strategy.backtest必须是键值对")
        backtest_cfg = {}
    if backtest_cfg.get("entry_rule", "limit_touch") not in {"limit_touch", "market_open"}:
        errors.append("strategy.backtest.entry_rule只支持 limit_touch 或 market_open")
    if backtest_cfg.get("same_day_conflict", "stop_first") not in {"stop_first", "target_first"}:
        errors.append("strategy.backtest.same_day_conflict只支持 stop_first 或 target_first")
    for key in ["commission_pct", "slippage_pct", "stock_stamp_duty_pct", "etf_stamp_duty_pct"]:
        number(backtest_cfg.get(key, 0), f"strategy.backtest.{key}", minimum=0, maximum=0.05)
    try:
        ranking_min_samples = int(backtest_cfg.get("ranking_min_samples", 5))
        if ranking_min_samples < 1:
            raise ValueError
    except Exception:
        errors.append("strategy.backtest.ranking_min_samples必须是大于等于 1 的整数")

    algorithm_cfg = strategy_cfg.get("recommendation_algorithms", {})
    if not isinstance(algorithm_cfg, dict):
        errors.append("strategy.recommendation_algorithms必须是键值对")
        algorithm_cfg = {}
    definitions = algorithm_cfg.get("definitions", {})
    if not isinstance(definitions, dict) or not definitions:
        errors.append("strategy.recommendation_algorithms.definitions至少需要一个算法")
        definitions = {}
    normalized_keys = {_normalize_algorithm_key(key) for key in definitions}
    default_algorithm = _normalize_algorithm_key(algorithm_cfg.get("default", DEFAULT_RECOMMENDATION_ALGORITHM))
    raw_disabled = algorithm_cfg.get("disabled", [])
    if not isinstance(raw_disabled, list):
        errors.append("strategy.recommendation_algorithms.disabled必须是列表")
        raw_disabled = []
    disabled_algorithms = {_normalize_algorithm_key(key) for key in raw_disabled}
    if definitions and default_algorithm not in normalized_keys:
        errors.append("strategy.recommendation_algorithms.default必须指向已定义算法")
    if default_algorithm in disabled_algorithms:
        errors.append("strategy.recommendation_algorithms.default不能指向已停用算法")
    for raw_key, profile in definitions.items():
        key = _normalize_algorithm_key(raw_key)
        if str(raw_key) != key:
            errors.append(f"strategy.recommendation_algorithms.definitions.{raw_key}：算法键只能使用小写字母、数字和下划线")
        # 停用算法保留在 YAML 中仅用于历史报告和参数追溯。它们可能引用已经
        # 淘汰的模型实现，不应阻断当前启用算法的参数保存和报告生成。
        if key in disabled_algorithms:
            continue
        if not isinstance(profile, dict):
            errors.append(f"strategy.recommendation_algorithms.definitions.{key}必须是键值对")
            continue
        if not str(profile.get("label", "")).strip():
            errors.append(f"strategy.recommendation_algorithms.definitions.{key}.label不能为空")
        number(profile.get("min_algorithm_score", -999), f"strategy.recommendation_algorithms.definitions.{key}.min_algorithm_score", minimum=-1000, maximum=1000)
        number(profile.get("min_base_score", -999), f"strategy.recommendation_algorithms.definitions.{key}.min_base_score", minimum=-1000, maximum=1000)
        number(profile.get("max_stop_risk_pct", 1), f"strategy.recommendation_algorithms.definitions.{key}.max_stop_risk_pct", minimum=0.001, maximum=1)
        number(profile.get("min_reward_risk", 0), f"strategy.recommendation_algorithms.definitions.{key}.min_reward_risk", minimum=0, maximum=20)
        number(profile.get("risk_penalty", 0), f"strategy.recommendation_algorithms.definitions.{key}.risk_penalty", minimum=0, maximum=20)
        number(profile.get("reward_risk_bonus", 0), f"strategy.recommendation_algorithms.definitions.{key}.reward_risk_bonus", minimum=0, maximum=20)
        number(profile.get("observation_weight", 1), f"strategy.recommendation_algorithms.definitions.{key}.observation_weight", minimum=0, maximum=5)
        number(profile.get("ml_blend_weight", 0.35), f"strategy.recommendation_algorithms.definitions.{key}.ml_blend_weight", minimum=0, maximum=1)
        number(profile.get("ml_score_weight", 1.0), f"strategy.recommendation_algorithms.definitions.{key}.ml_score_weight", minimum=0, maximum=10)
        number(profile.get("ml_min_probability", 0.0), f"strategy.recommendation_algorithms.definitions.{key}.ml_min_probability", minimum=0, maximum=1)
        number(profile.get("ml_min_expected_return_pct", -999), f"strategy.recommendation_algorithms.definitions.{key}.ml_min_expected_return_pct", minimum=-1000, maximum=1000)
        ml_model_key = str(profile.get("ml_model_key", "ensemble"))
        if ml_model_key not in {"ensemble", "champion", *supported_ml_models}:
            errors.append(f"strategy.recommendation_algorithms.definitions.{key}.ml_model_key不受支持")
        for weight_group in ["asset_weights", "strategy_weights"]:
            weights = profile.get(weight_group, {})
            if not isinstance(weights, dict):
                errors.append(f"strategy.recommendation_algorithms.definitions.{key}.{weight_group}必须是键值对")
                continue
            for item_key, value in weights.items():
                number(value, f"strategy.recommendation_algorithms.definitions.{key}.{weight_group}.{item_key}", minimum=0, maximum=5)
        excluded = profile.get("excluded_strategies", [])
        if not isinstance(excluded, list):
            errors.append(f"strategy.recommendation_algorithms.definitions.{key}.excluded_strategies必须是列表")
        period_overrides = profile.get("period_overrides", {})
        if period_overrides is not None and not isinstance(period_overrides, dict):
            errors.append(f"strategy.recommendation_algorithms.definitions.{key}.period_overrides必须是键值对")
            period_overrides = {}
        for period, override in (period_overrides or {}).items():
            period_key = str(period)
            if period_key not in REPORT_PERIODS:
                errors.append(f"strategy.recommendation_algorithms.definitions.{key}.period_overrides.{period_key}不是支持的报告周期")
                continue
            if not isinstance(override, dict):
                errors.append(f"strategy.recommendation_algorithms.definitions.{key}.period_overrides.{period_key}必须是键值对")
                continue
            number(override.get("min_algorithm_score", profile.get("min_algorithm_score", -999)), f"strategy.recommendation_algorithms.definitions.{key}.period_overrides.{period_key}.min_algorithm_score", minimum=-1000, maximum=1000)
            number(override.get("min_base_score", profile.get("min_base_score", -999)), f"strategy.recommendation_algorithms.definitions.{key}.period_overrides.{period_key}.min_base_score", minimum=-1000, maximum=1000)
            number(override.get("max_stop_risk_pct", profile.get("max_stop_risk_pct", 1)), f"strategy.recommendation_algorithms.definitions.{key}.period_overrides.{period_key}.max_stop_risk_pct", minimum=0.001, maximum=1)
            number(override.get("min_reward_risk", profile.get("min_reward_risk", 0)), f"strategy.recommendation_algorithms.definitions.{key}.period_overrides.{period_key}.min_reward_risk", minimum=0, maximum=20)

    windows = report_cfg.get("date_windows", {})
    for period in ["daily", "weekly", "monthly"]:
        cfg = windows.get(period, {})
        keys = [
            "buy_start_trade_days",
            "buy_end_trade_days",
            "sell_start_trade_days",
            "sell_end_trade_days",
            "valid_trade_days",
        ]
        values = {}
        for key in keys:
            raw = cfg.get(key)
            if raw is None:
                continue
            try:
                value = int(raw)
                if value < 0:
                    raise ValueError
                values[key] = value
            except Exception:
                errors.append(f"report.date_windows.{period}.{key}必须是非负整数")
        if values.get("buy_end_trade_days", 0) < values.get("buy_start_trade_days", 0):
            errors.append(f"report.date_windows.{period}：买入结束天数不能早于开始天数")
        if values.get("sell_end_trade_days", 0) < values.get("sell_start_trade_days", 0):
            errors.append(f"report.date_windows.{period}：卖出结束天数不能早于开始天数")
        if values.get("valid_trade_days", 0) < values.get("buy_end_trade_days", 0):
            errors.append(f"report.date_windows.{period}：有效天数不能早于买入区间结束")
    if errors:
        raise ValueError("\n".join(errors))


def flatten_config(value, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            out.update(flatten_config(child, child_prefix))
        return out
    return {prefix: value}


def config_debug_payload(raw_configs: dict | None, scope: str = "all") -> dict:
    texts, parsed = parse_config_texts(raw_configs)
    validate_config_values(parsed)
    scope_key = normalize_scope(scope)

    app = QuantApp()
    app.data_cfg = parsed["data"].copy()
    app.strategy_cfg = parsed["strategy"].copy()
    app.risk_cfg = parsed["risk"].copy()
    app.report_cfg = parsed["report"].copy()
    algorithm_catalog = app.recommendation_algorithm_catalog()
    stock_pool = app._filter_universe(app._stock_list_universe())
    scoped_stocks = app._filter_stock_scope(stock_pool, scope_key)
    etfs = app._etf_universe()

    current_flat = {}
    edited_flat = {}
    for key, path in CONFIG_PATHS.items():
        current = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}
        current_flat.update({f"{key}.{k}": v for k, v in flatten_config(current).items()})
        edited_flat.update({f"{key}.{k}": v for k, v in flatten_config(parsed[key]).items()})
    changed = sorted(
        key for key in set(current_flat) | set(edited_flat)
        if current_flat.get(key) != edited_flat.get(key)
    )
    windows = {
        period: _report_date_window(parsed["report"], dt.date.today(), period)
        for period in ["daily", "weekly", "monthly"]
    }
    return {
        "ok": True,
        "message": "参数校验通过，可以生成报告",
        "scope": scope_key,
        "scope_label": REPORT_SCOPE_LABELS.get(scope_key, scope_key),
        "stock_pool_count": len(stock_pool),
        "etf_pool_count": len(etfs),
        "stock_candidates_before_strategy": len(scoped_stocks),
        "etf_candidates_before_strategy": len(etfs),
        "parameter_count": len(edited_flat),
        "changed_count": len(changed),
        "changed_parameters": changed[:200],
        "date_windows": windows,
        "recommendation_algorithms": algorithm_catalog,
        "risk_preview": {
            "capital": parsed["data"].get("capital"),
            "max_stock_position_pct": parsed["risk"].get("max_stock_position_pct"),
            "max_etf_position_pct": parsed["risk"].get("max_etf_position_pct"),
        },
        "config_sizes": {key: len(value.encode("utf-8")) for key, value in texts.items()},
    }


def save_config_bundle(raw_configs: dict | None) -> dict:
    texts, parsed = parse_config_texts(raw_configs)
    validate_config_values(parsed)
    temp_paths = {}
    try:
        for key, path in CONFIG_PATHS.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            temp.write_text(texts[key], encoding="utf-8")
            temp_paths[key] = temp
        for key, path in CONFIG_PATHS.items():
            if path.exists():
                shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
            os.replace(temp_paths[key], path)
        return {
            "ok": True,
            "saved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "files": {key: path.relative_to(ROOT).as_posix() for key, path in CONFIG_PATHS.items()},
            "pool_summary": pool_summary_payload(),
        }
    finally:
        for temp in temp_paths.values():
            if temp.exists():
                temp.unlink()


def enabled_value(value) -> bool:
    return str(value).strip().lower() not in {"false", "0", "no", "n", "否", "停用"}


def manual_added_value(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "是", "手动"}


def load_stock_list() -> list[dict]:
    cfg = load_config()
    path = _configured_pool_path(ROOT, cfg, "stock_pool_file", "lists/stocks.csv")
    if path.exists():
        df = pd.read_csv(path, dtype={"code": str})
        cached_industries = load_cached_stock_industries(ROOT)
        df = filter_non_beijing_stocks(df)
        if "enabled" in df.columns:
            df = df[df["enabled"].map(enabled_value)]
        names = df.get("name", pd.Series("", index=df.index)).astype(str)
        market_cap = pd.to_numeric(df.get("market_cap", pd.Series(float("nan"), index=df.index)), errors="coerce")
        df = df[~names.str.contains(r"ST|退", case=False, regex=True, na=False) & (market_cap >= cfg.get("min_market_cap", 10_000_000_000))]
        rows = []
        for _, row in df.iterrows():
            manual_added = manual_added_value(row.get("manual_added", False))
            code = str(row.get("code", "")).zfill(6)
            industry = str(row.get("industry", "") or "").strip()
            if industry in {"", "未分类", "nan", "None"}:
                industry = cached_industries.get(code, "") or classify_stock(str(row.get("name", "")))[0]
            category = str(row.get("category", "") or "").strip()
            if category in {"", "未分类", "nan", "None"}:
                category = classify_stock(str(row.get("name", "")))[1]
            rows.append({
                "code": code,
                "name": row.get("name", ""),
                "market_cap_text": money_text(row.get("market_cap")),
                "industry": industry,
                "category": category,
                "note": row.get("note", ""),
                "manual_added": manual_added,
                "source_label": "前端手动加入" if manual_added else "自动基础池",
            })
        return rows
    return [
        {"code": str(x.get("code", "")).zfill(6), "name": x.get("name", ""), "market_cap_text": money_text(x.get("market_cap")), "industry": "", "category": "", "note": ""}
        for x in cfg.get("stock_seed_universe", []) if not is_beijing_stock(x.get("code", ""))
    ]


def load_etf_list() -> list[dict]:
    cfg = load_config()
    path = _configured_pool_path(ROOT, cfg, "etf_pool_file", "lists/etfs.csv")
    if path.exists():
        df = pd.read_csv(path, dtype={"code": str})
        if "enabled" in df.columns:
            df = df[df["enabled"].map(enabled_value)]
        scale = pd.to_numeric(df.get("scale", pd.Series(float("nan"), index=df.index)), errors="coerce")
        if scale.notna().any():
            df = df[scale >= cfg.get("min_etf_scale", 10_000_000_000)]
        rows = []
        for _, row in df.iterrows():
            manual_added = manual_added_value(row.get("manual_added", False))
            etf_type = str(row.get("type", "") or "").strip()
            category = str(row.get("category", "") or "").strip()
            tracking = str(row.get("tracking", "") or "").strip()
            if etf_type in {"", "未分类", "nan", "None"} or category in {"", "其他", "未分类", "nan", "None"}:
                fallback_type, fallback_category, fallback_tracking = classify_etf(str(row.get("name", "")))
                etf_type = etf_type if etf_type not in {"", "未分类", "nan", "None"} else fallback_type
                category = category if category not in {"", "其他", "未分类", "nan", "None"} else fallback_category
                tracking = tracking or fallback_tracking
            rows.append({
                "code": str(row.get("code", "")).zfill(6),
                "name": row.get("name", ""),
                "type": etf_type,
                "category": category,
                "tracking": tracking,
                "note": row.get("note", ""),
                "manual_added": manual_added,
                "source_label": "前端手动加入" if manual_added else "自动基础池",
            })
        return rows
    return [{"code": str(x).zfill(6), "name": str(x).zfill(6), "type": "", "category": "", "tracking": "", "note": ""} for x in cfg.get("etf_universe", [])]


def normalize_pool_asset_type(value: str) -> str:
    key = str(value or "").strip().lower()
    aliases = {"stock": "stock", "股票": "stock", "个股": "stock", "etf": "etf", "基金": "etf"}
    normalized = aliases.get(key)
    if normalized not in POOL_ASSETS:
        raise ValueError("标的类型必须是个股或 ETF")
    return normalized


def normalize_pool_code(value) -> str:
    raw = str(value or "").strip().upper()
    if not raw or raw in {"NAN", "NONE"}:
        return ""
    if raw.endswith(".0") and raw[:-2].isdigit():
        raw = raw[:-2]
    match = re.fullmatch(r"(?:(?:SH|SZ)[.\-:]?)?(\d{6})(?:[.\-:]?(?:SH|SZ))?", raw)
    return match.group(1) if match else ""


def pool_file_path(asset_type: str, root: Path = ROOT, cfg: dict | None = None) -> Path:
    key = normalize_pool_asset_type(asset_type)
    meta = POOL_ASSETS[key]
    data_cfg = cfg if isinstance(cfg, dict) else load_config(root)
    return _configured_pool_path(root, data_cfg, meta["config_key"], meta["default_path"])


def read_pool_frame(asset_type: str, root: Path = ROOT, cfg: dict | None = None) -> pd.DataFrame:
    key = normalize_pool_asset_type(asset_type)
    columns = list(POOL_ASSETS[key]["columns"])
    path = pool_file_path(key, root, cfg)
    if path.exists():
        try:
            df = pd.read_csv(path, dtype={"code": str})
        except Exception as exc:
            raise ValueError(f"无法读取{POOL_ASSETS[key]['label']}名单：{exc}") from exc
    else:
        df = pd.DataFrame(columns=columns)
    if key == "stock":
        df = filter_non_beijing_stocks(df)
    for column in columns:
        if column not in df.columns:
            df[column] = False if column in {"enabled", "manual_added"} else ""
    if "code" in df.columns:
        df["code"] = df["code"].map(normalize_pool_code)
    return df


def _first_source_column(df: pd.DataFrame, names: list[str]) -> str | None:
    exact = {str(column).lower(): column for column in df.columns}
    for name in names:
        if name in df.columns:
            return name
        if name.lower() in exact:
            return exact[name.lower()]
    return None


def _source_series(df: pd.DataFrame, names: list[str], default="") -> pd.Series:
    column = _first_source_column(df, names)
    if column is None:
        return pd.Series(default, index=df.index)
    return df[column]


def _standardize_pool_source(df: pd.DataFrame, asset_type: str, source: str) -> pd.DataFrame:
    key = normalize_pool_asset_type(asset_type)
    if df.empty:
        return pd.DataFrame()
    raw_code = _source_series(df, ["代码", "code", "symbol"])
    code = raw_code.map(normalize_pool_code)
    name = _source_series(df, ["名称", "name"]).map(lambda value: str(value).strip() if not pd.isna(value) else "")
    out = pd.DataFrame({"code": code, "name": name})
    out["price"] = pd.to_numeric(_source_series(df, ["最新价", "price", "close"], None), errors="coerce")
    out["pct_change"] = pd.to_numeric(_source_series(df, ["涨跌幅", "pct_change"], None), errors="coerce")
    out["amount"] = pd.to_numeric(_source_series(df, ["成交额", "amount"], None), errors="coerce")
    if key == "stock":
        out["market_cap"] = pd.to_numeric(_source_series(df, ["总市值", "market_cap"], None), errors="coerce")
        out["float_market_cap"] = pd.to_numeric(_source_series(df, ["流通市值", "float_market_cap"], None), errors="coerce")
        out["industry"] = _source_series(df, ["industry", "行业"], "")
        out["category"] = _source_series(df, ["category", "分类"], "")
    else:
        out["scale"] = pd.to_numeric(_source_series(df, ["总市值", "scale", "流通市值"], None), errors="coerce")
        out["type"] = _source_series(df, ["type", "类型"], "")
        out["category"] = _source_series(df, ["category", "分类"], "")
        out["tracking"] = _source_series(df, ["tracking", "跟踪标的"], "")
    out["source"] = source
    if key == "stock":
        out = out[~raw_code.map(is_beijing_stock)].copy()
    return out[(out["code"] != "") & (out["name"] != "")].drop_duplicates("code")


def _read_sqlite_spot(db_path: Path, table: str) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            if not exists:
                return pd.DataFrame()
            return pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
    except Exception:
        return pd.DataFrame()


def _pool_candidate_frame(asset_type: str, root: Path = ROOT, db_path: Path = DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = normalize_pool_asset_type(asset_type)
    meta = POOL_ASSETS[key]
    cfg = load_config(root)
    pool = read_pool_frame(key, root, cfg)
    frames = []
    spot_path = root / meta["spot_path"]
    if spot_path.exists():
        try:
            cached = pd.read_csv(spot_path, dtype={"代码": str, "code": str})
            frames.append(_standardize_pool_source(cached, key, "实时行情缓存"))
        except Exception:
            pass
    sqlite_spot = _read_sqlite_spot(db_path, meta["spot_table"])
    if not sqlite_spot.empty:
        frames.append(_standardize_pool_source(sqlite_spot, key, "SQLite 实时行情"))
    if not pool.empty:
        frames.append(_standardize_pool_source(pool, key, "当前名单"))
    candidates = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True) if any(not frame.empty for frame in frames) else pd.DataFrame()
    if not candidates.empty:
        candidates = candidates.drop_duplicates("code", keep="first").reset_index(drop=True)
    return candidates, pool


def _normalized_pool_name(value) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


def _json_number(value):
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return None if pd.isna(number) else float(number)


def _candidate_record(row: pd.Series, asset_type: str, active_codes: set[str]) -> dict:
    key = normalize_pool_asset_type(asset_type)
    record = {
        "asset_type": key,
        "asset_type_label": POOL_ASSETS[key]["label"],
        "code": str(row.get("code", "")),
        "name": str(row.get("name", "")),
        "price": _json_number(row.get("price")),
        "pct_change": _json_number(row.get("pct_change")),
        "amount": _json_number(row.get("amount")),
        "source": str(row.get("source", "")),
        "already_added": str(row.get("code", "")) in active_codes,
    }
    if key == "stock":
        record.update({
            "market_cap": _json_number(row.get("market_cap")),
            "float_market_cap": _json_number(row.get("float_market_cap")),
            "industry": "" if pd.isna(row.get("industry")) else str(row.get("industry", "")),
            "category": "" if pd.isna(row.get("category")) else str(row.get("category", "")),
        })
    else:
        record.update({
            "scale": _json_number(row.get("scale")),
            "type": "" if pd.isna(row.get("type")) else str(row.get("type", "")),
            "category": "" if pd.isna(row.get("category")) else str(row.get("category", "")),
            "tracking": "" if pd.isna(row.get("tracking")) else str(row.get("tracking", "")),
        })
    return record


def search_pool_candidates(
    query: str,
    asset_type: str,
    root: Path = ROOT,
    db_path: Path = DB_PATH,
    limit: int = 20,
) -> dict:
    key = normalize_pool_asset_type(asset_type)
    text_query = str(query or "").strip()
    if not text_query:
        raise ValueError("请输入股票或 ETF 的名称、简称或 6 位代码")
    if key == "stock" and is_beijing_stock(text_query):
        raise ValueError("不支持北交所股票，本系统不会写入、更新或推荐北交所数据")
    limit = max(1, min(int(limit or 20), 50))
    candidates, pool = _pool_candidate_frame(key, root, db_path)
    active_codes = set()
    if not pool.empty:
        enabled = pool["enabled"].map(enabled_value) if "enabled" in pool.columns else pd.Series(True, index=pool.index)
        active_codes = set(pool.loc[enabled, "code"].astype(str))
    if candidates.empty:
        return {"ok": True, "query": text_query, "asset_type": key, "asset_type_label": POOL_ASSETS[key]["label"], "count": 0, "candidates": []}

    code_query = normalize_pool_code(text_query)
    query_name = _normalized_pool_name(text_query)
    work = candidates.copy()
    work["_name"] = work["name"].map(_normalized_pool_name)
    if code_query:
        work = work[work["code"] == code_query].copy()
        work["_score"] = 0
    else:
        raw_code_query = re.sub(r"\D", "", text_query)

        def match_score(row) -> int | None:
            name = row["_name"]
            code = str(row["code"])
            if name == query_name:
                return 0
            if name.startswith(query_name):
                return 1
            if raw_code_query and code.startswith(raw_code_query):
                return 2
            if query_name in name:
                return 3
            if raw_code_query and raw_code_query in code:
                return 4
            return None

        work["_score"] = work.apply(match_score, axis=1)
        work = work[work["_score"].notna()].copy()
    if not work.empty:
        work["_amount_sort"] = pd.to_numeric(work.get("amount"), errors="coerce").fillna(-1)
        work = work.sort_values(["_score", "_amount_sort", "code"], ascending=[True, False, True]).head(limit)
    records = [_candidate_record(row, key, active_codes) for _, row in work.iterrows()]
    return {
        "ok": True,
        "query": text_query,
        "asset_type": key,
        "asset_type_label": POOL_ASSETS[key]["label"],
        "count": len(records),
        "candidates": records,
    }


def _sqlite_identifier(value: str) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def _sqlite_column_type(column: str, series: pd.Series) -> str:
    if column in {"enabled", "manual_added"}:
        return "INTEGER"
    if column in {"market_cap", "float_market_cap", "amount", "price", "pct_change", "scale"}:
        return "REAL"
    if pd.api.types.is_integer_dtype(series.dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series.dtype):
        return "REAL"
    return "TEXT"


def _sqlite_value(value):
    if value is None or (not isinstance(value, (list, dict, tuple)) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return int(value)
    return value


def _sync_pool_row_to_database(conn: sqlite3.Connection, asset_type: str, frame: pd.DataFrame, row_index: int) -> None:
    key = normalize_pool_asset_type(asset_type)
    table = POOL_ASSETS[key]["pool_table"]
    table_sql = _sqlite_identifier(table)
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    if not exists:
        definitions = ", ".join(
            f"{_sqlite_identifier(column)} {_sqlite_column_type(column, frame[column])}"
            for column in frame.columns
        )
        conn.execute(f"CREATE TABLE {table_sql} ({definitions})")
    existing_columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table_sql})")}
    for column in frame.columns:
        if column not in existing_columns:
            conn.execute(
                f"ALTER TABLE {table_sql} ADD COLUMN {_sqlite_identifier(column)} {_sqlite_column_type(column, frame[column])}"
            )
            existing_columns.add(column)
    code = str(frame.at[row_index, "code"])
    conn.execute(
        f"DELETE FROM {table_sql} WHERE substr('000000' || trim(CAST({_sqlite_identifier('code')} AS TEXT)), -6, 6) = ?",
        (code,),
    )
    columns = [column for column in frame.columns if column in existing_columns]
    placeholders = ", ".join("?" for _ in columns)
    conn.execute(
        f"INSERT INTO {table_sql} ({', '.join(_sqlite_identifier(column) for column in columns)}) VALUES ({placeholders})",
        tuple(_sqlite_value(frame.at[row_index, column]) for column in columns),
    )


def _atomic_write_pool_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        frame.to_csv(temp, index=False, encoding="utf-8-sig")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _restore_pool_csv(path: Path, original: bytes | None) -> None:
    if original is None:
        path.unlink(missing_ok=True)
        return
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.restore")
    try:
        temp.write_bytes(original)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _refresh_pool_markdown(root: Path, cfg: dict) -> str | None:
    try:
        stocks = read_pool_frame("stock", root, cfg)
        etfs = read_pool_frame("etf", root, cfg)
        write_markdown(stocks, etfs, root=root)
        return None
    except Exception as exc:
        return f"名单明细 Markdown 刷新失败：{type(exc).__name__}: {exc}"


def add_pool_instrument(
    query: str,
    asset_type: str,
    root: Path = ROOT,
    db_path: Path = DB_PATH,
) -> dict:
    key = normalize_pool_asset_type(asset_type)
    text_query = str(query or "").strip()
    if not text_query:
        return {"ok": False, "status": 400, "error": "请输入股票或 ETF 的名称或代码"}
    if key == "stock" and is_beijing_stock(text_query):
        return {
            "ok": False,
            "status": 400,
            "error": "不支持北交所股票，本系统不会写入、更新或推荐北交所数据",
        }
    with POOL_WRITE_LOCK:
        try:
            search = search_pool_candidates(text_query, key, root, db_path, limit=50)
        except ValueError as exc:
            return {"ok": False, "status": 400, "error": str(exc)}
        candidates = search["candidates"]
        code_query = normalize_pool_code(text_query)
        if code_query:
            exact = [item for item in candidates if item["code"] == code_query]
        else:
            normalized_name = _normalized_pool_name(text_query)
            exact = [item for item in candidates if _normalized_pool_name(item["name"]) == normalized_name]
        if len(exact) == 1:
            candidate = exact[0]
        elif not exact and len(candidates) == 1:
            candidate = candidates[0]
        elif candidates:
            return {
                "ok": False,
                "status": 409,
                "error": "名称匹配到多个标的，请从候选结果中选择准确代码后再加入",
                "candidates": candidates,
            }
        else:
            return {
                "ok": False,
                "status": 404,
                "error": f"在当前{POOL_ASSETS[key]['label']}实时行情和本地名单中未找到“{text_query}”",
                "candidates": [],
            }

        cfg = load_config(root)
        path = pool_file_path(key, root, cfg)
        frame = read_pool_frame(key, root, cfg)
        matches = frame.index[frame["code"] == candidate["code"]].tolist()
        active_match = next(
            (index for index in matches if "enabled" not in frame.columns or enabled_value(frame.at[index, "enabled"])),
            None,
        )
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if active_match is not None:
            with sqlite3.connect(db_path) as conn:
                _sync_pool_row_to_database(conn, key, frame, active_match)
            return {
                "ok": True,
                "added": False,
                "already_exists": True,
                "message": f"{candidate['code']} {candidate['name']} 已在{POOL_ASSETS[key]['label']}名单中，数据库记录已确认同步",
                "instrument": candidate,
                "pool_count": int(frame["enabled"].map(enabled_value).sum()) if "enabled" in frame.columns else len(frame),
                "pool_path": display_project_path(path),
                "database_table": POOL_ASSETS[key]["pool_table"],
            }

        now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        if key == "stock":
            industry, category = classify_stock(candidate["name"])
            values = {
                "code": candidate["code"], "name": candidate["name"], "enabled": True,
                "market_cap": candidate.get("market_cap"), "float_market_cap": candidate.get("float_market_cap"),
                "amount": candidate.get("amount"), "price": candidate.get("price"), "pct_change": candidate.get("pct_change"),
                "industry": candidate.get("industry") or industry, "category": candidate.get("category") or category,
                "note": f"前端手动加入（{now}），自动名单刷新时保留；后续行情与历史缓存更新均纳入",
                "manual_added": True,
            }
        else:
            etf_type, category, tracking = classify_etf(candidate["name"])
            values = {
                "code": candidate["code"], "name": candidate["name"], "enabled": True,
                "type": candidate.get("type") or etf_type, "category": candidate.get("category") or category,
                "tracking": candidate.get("tracking") or tracking, "scale": candidate.get("scale"),
                "amount": candidate.get("amount"), "price": candidate.get("price"), "pct_change": candidate.get("pct_change"),
                "note": f"前端手动加入（{now}），自动名单刷新时保留；后续行情与历史缓存更新均纳入",
                "manual_added": True,
            }
        if matches:
            row_index = matches[0]
            for column, value in values.items():
                if column not in frame.columns:
                    frame[column] = False if column in {"enabled", "manual_added"} else ""
                frame.at[row_index, column] = value
            action = "重新启用"
        else:
            row = {column: values.get(column, "") for column in frame.columns}
            for column, value in values.items():
                if column not in frame.columns:
                    frame[column] = False if column in {"enabled", "manual_added"} else ""
                    row[column] = value
            frame = pd.concat([frame, pd.DataFrame([row], columns=frame.columns)], ignore_index=True)
            row_index = len(frame) - 1
            action = "加入"
        frame["code"] = frame["code"].map(normalize_pool_code)
        frame = frame.drop_duplicates("code", keep="last").reset_index(drop=True)
        row_index = int(frame.index[frame["code"] == candidate["code"]][0])

        original = path.read_bytes() if path.exists() else None
        csv_written = False
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            _sync_pool_row_to_database(conn, key, frame, row_index)
            _atomic_write_pool_csv(frame, path)
            csv_written = True
            conn.commit()
        except Exception:
            conn.rollback()
            if csv_written:
                _restore_pool_csv(path, original)
            raise
        finally:
            conn.close()

        markdown_warning = _refresh_pool_markdown(root, cfg)
        pool_count = int(frame["enabled"].map(enabled_value).sum()) if "enabled" in frame.columns else len(frame)
        return {
            "ok": True,
            "added": True,
            "already_exists": False,
            "message": f"已将 {candidate['code']} {candidate['name']} {action}{POOL_ASSETS[key]['label']}名单，并同步写入数据库",
            "instrument": candidate,
            "pool_count": pool_count,
            "pool_path": display_project_path(path),
            "database_table": POOL_ASSETS[key]["pool_table"],
            "manual_preserved": True,
            "update_hint": "下次点击“补齐历史缺口（手动）”或“检查并更新增量数据”时会自动补齐该标的行情；自动重建基础名单也不会移除它。",
            "warning": markdown_warning,
        }


def display_project_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def pool_summary_payload() -> dict:
    cfg = load_config()
    stock_path = _configured_pool_path(ROOT, cfg, "stock_pool_file", "lists/stocks.csv")
    etf_path = _configured_pool_path(ROOT, cfg, "etf_pool_file", "lists/etfs.csv")
    return {
        "stock": {
            "label": "当前正式个股池",
            "count": len(load_stock_list()),
            "unit": "只",
            "path": display_project_path(stock_path),
        },
        "etf": {
            "label": "当前正式 ETF 池",
            "count": len(load_etf_list()),
            "unit": "只",
            "path": display_project_path(etf_path),
        },
        "note": "名单实时读取 CSV；个股展示全部非 ST/*ST/退市且总市值不低于100亿元的标的，ETF展示全部规模不低于100亿元的标的，均不限数量。",
    }


def count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return len([x for x in path.iterdir() if x.is_file() and x.suffix == ".csv"])


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8-sig", errors="ignore") as f:
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return 0


def count_folder_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(count_csv_rows(item) for item in path.glob("*.csv"))


def database_status() -> dict:
    path = ROOT / "data" / "quant_data.sqlite"
    status = {
        "exists": path.exists(),
        "path": str(path),
        "display_name": DATABASE_DISPLAY_NAME,
        "platform_name": PLATFORM_NAME,
        "tables": {},
        "updated_at": "",
    }
    if not path.exists():
        return status
    try:
        with sqlite3.connect(path) as conn:
            rows = conn.execute("select name from sqlite_master where type='table' order by name").fetchall()
            for (name,) in rows:
                try:
                    count = conn.execute(f"select count(*) from {name}").fetchone()[0]
                except Exception:
                    count = 0
                status["tables"][name] = count
            try:
                updated = conn.execute("select value from meta where key='updated_at'").fetchone()
                status["updated_at"] = updated[0] if updated else ""
            except Exception:
                status["updated_at"] = ""
            try:
                platform = conn.execute("select value from meta where key='platform_name'").fetchone()
                display_name = conn.execute("select value from meta where key='database_display_name'").fetchone()
                if platform:
                    status["platform_name"] = platform[0]
                if display_name:
                    status["display_name"] = display_name[0]
            except Exception:
                pass
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def normalize_scope(scope: str) -> str:
    value = str(scope or "all").strip().lower()
    aliases = {
        "全部": "all",
        "all": "all",
        "沪深股市": "sh",
        "沪深": "sh",
        "main": "sh",
        "sh": "sh",
        "主板": "sh",
        "创业板": "cyb",
        "gem": "cyb",
        "cyb": "cyb",
        "科创板": "kcb",
        "star": "kcb",
        "kcb": "kcb",
    }
    return aliases.get(value, "all")


def requested_scope(raw_scope: str | None) -> str | None:
    """严格解析来自 HTTP 的范围参数；未知值返回 ``None``。"""
    value = str(raw_scope or "all").strip().lower()
    aliases = {
        "": "all",
        "全部": "all",
        "all": "all",
        "沪深股市": "sh",
        "沪深": "sh",
        "main": "sh",
        "sh": "sh",
        "主板": "sh",
        "创业板": "cyb",
        "gem": "cyb",
        "cyb": "cyb",
        "科创板": "kcb",
        "star": "kcb",
        "kcb": "kcb",
    }
    return aliases.get(value)


def _historical_period_metrics(root: Path) -> dict[tuple[str, str, str], dict]:
    """汇总同版本盲测并按截点、标的和信号去重，旧版本不会替当前算法背书。"""
    experiment_root = Path(root) / "data" / "historical_experiments"
    if not experiment_root.exists():
        return {}
    summaries: list[tuple[float, Path, dict]] = []
    for path in experiment_root.glob("*/summary.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if str(payload.get("status") or "") != "complete":
                continue
            summaries.append((path.stat().st_mtime, path, payload))
        except Exception:
            continue
    latest: dict[tuple[str, str, str], dict] = {}
    sources: dict[tuple[str, str, str], list[tuple[float, str, Path]]] = {}
    for modified, summary_path, payload in sorted(summaries, key=lambda item: item[0], reverse=True):
        experiment_id = str(payload.get("experiment_id") or summary_path.parent.name)
        for raw in payload.get("period_ranking") or []:
            row = dict(raw or {})
            key = (
                _normalize_algorithm_key(row.get("algorithm_key")),
                str(row.get("algorithm_version") or ""),
                str(row.get("period") or ""),
            )
            if key[2] not in REPORT_PERIODS:
                continue
            sources.setdefault(key, []).append((modified, experiment_id, summary_path.parent))
            if key not in latest:
                row["experiment_id"] = experiment_id
                latest[key] = row

    output: dict[tuple[str, str, str], dict] = {}
    dedupe_columns = [
        "cutoff_date", "period", "algorithm_key", "algorithm_version", "symbol",
        "asset_type", "strategy_name", "signal_type",
    ]
    for key, latest_row in latest.items():
        frames = []
        experiment_ids = []
        for modified, experiment_id, directory in sources.get(key, []):
            trade_path = directory / "trade_results.csv"
            if not trade_path.exists():
                continue
            try:
                frame = pd.read_csv(trade_path, encoding="utf-8-sig")
            except Exception:
                continue
            required = {"algorithm_key", "algorithm_version", "period"}
            if frame.empty or not required.issubset(frame.columns):
                continue
            filtered = frame[
                frame["algorithm_key"].map(_normalize_algorithm_key).eq(key[0])
                & frame["algorithm_version"].astype(str).eq(key[1])
                & frame["period"].astype(str).eq(key[2])
            ].copy()
            if filtered.empty:
                continue
            filtered["_source_modified"] = modified
            filtered["_experiment_id"] = experiment_id
            frames.append(filtered)
            experiment_ids.append(experiment_id)
        if not frames:
            output[key] = latest_row
            continue
        combined = pd.concat(frames, ignore_index=True)
        available_dedupe = [column for column in dedupe_columns if column in combined.columns]
        if available_dedupe:
            combined = combined.sort_values("_source_modified", ascending=False).drop_duplicates(
                available_dedupe,
                keep="first",
            )
        row = {**latest_row, **historical_experiment_metrics(combined, minimum_samples=5)}
        row["experiment_ids"] = list(dict.fromkeys(experiment_ids))
        row["experiment_count"] = len(row["experiment_ids"])
        row["aggregation_method"] = "deduplicated_same_version"
        output[key] = row
    return output


def _historical_gate(metrics: dict | None) -> dict:
    if not metrics:
        return {
            "enabled": False,
            "status": "missing_experiment",
            "reason": "缺少当前算法版本对应的历史盲测周期结果",
            "evidence": {},
        }
    evaluated = int(metrics.get("evaluated_count") or 0)
    avg_return = float(metrics.get("avg_return_pct") or 0.0)
    profit_factor = float(metrics.get("profit_factor") or 0.0)
    sample_sufficient = bool(metrics.get("sample_sufficient")) and evaluated >= 100
    enabled = sample_sufficient and avg_return > 0 and profit_factor > 1.0
    evidence = {
        "experiment_id": metrics.get("experiment_id"),
        "experiment_ids": metrics.get("experiment_ids") or ([metrics.get("experiment_id")] if metrics.get("experiment_id") else []),
        "experiment_count": int(metrics.get("experiment_count") or (1 if metrics.get("experiment_id") else 0)),
        "aggregation_method": metrics.get("aggregation_method") or "latest_summary",
        "evaluated_count": evaluated,
        "avg_return_pct": avg_return,
        "median_return_pct": metrics.get("median_return_pct"),
        "win_rate": metrics.get("win_rate"),
        "profit_factor": profit_factor,
        "avg_max_drawdown_pct": metrics.get("avg_max_drawdown_pct"),
    }
    if enabled:
        reason = f"历史盲测通过：{evaluated:,}笔，平均净收益{avg_return:+.2f}%，盈利因子{profit_factor:.2f}"
        status = "historical_passed"
    elif not sample_sufficient:
        reason = f"历史盲测样本不足：仅{evaluated:,}笔完成交易"
        status = "insufficient_samples"
    else:
        reason = f"历史盲测未通过：平均净收益{avg_return:+.2f}%，盈利因子{profit_factor:.2f}"
        status = "historical_failed"
    return {"enabled": enabled, "status": status, "reason": reason, "evidence": evidence}


def _provisional_historical_gate(metrics: dict | None) -> dict:
    gate = _historical_gate(metrics)
    if metrics:
        if (
            gate.get("status") == "insufficient_samples"
            and float(metrics.get("avg_return_pct") or 0.0) > 0
            and float(metrics.get("profit_factor") or 0.0) > 1.0
        ):
            return {
                **gate,
                "enabled": True,
                "status": "provisional_insufficient_samples",
                "reason": (
                    f"研究报告可用但样本不足：{int(metrics.get('evaluated_count') or 0):,}笔，"
                    f"平均净收益{float(metrics.get('avg_return_pct') or 0.0):+.2f}%，"
                    f"盈利因子{float(metrics.get('profit_factor') or 0.0):.2f}；不能视为实盘达标"
                ),
            }
        return gate
    return {
        "enabled": True,
        "status": "provisional_unvalidated",
        "reason": "可生成研究/模拟报告；当前版本尚无历史盲测结果，不能视为已验证实盘策略",
        "evidence": {},
    }


def _production_readiness(profile: dict, period_availability: dict) -> dict:
    available_periods = [
        period for period in REPORT_PERIODS
        if bool((period_availability.get(period) or {}).get("enabled"))
    ]
    target = dict(profile.get("production_gate") or {})
    if not target:
        ready = bool(available_periods) and all(
            (period_availability.get(period) or {}).get("status") != "provisional_unvalidated"
            for period in available_periods
        )
        return {
            "ready": ready,
            "status": "ready" if ready else "not_ready",
            "reason": "已通过当前生产可用性门禁" if ready else "尚无通过门禁的可用周期",
            "target": {},
            "failures": [],
        }

    required_periods = [
        str(period) for period in (target.get("required_periods") or REPORT_PERIODS)
        if str(period) in REPORT_PERIODS
    ] or list(REPORT_PERIODS)
    min_evaluated = int(target.get("min_evaluated_count") or 0)
    min_win_rate = float(target.get("min_win_rate") or 0.0)
    min_profit_factor = float(target.get("min_profit_factor") or 0.0)
    min_avg_return = float(target.get("min_avg_return_pct") or 0.0)
    failures: list[str] = []
    for period in required_periods:
        gate = dict(period_availability.get(period) or {})
        label = REPORT_PERIOD_LABELS.get(period, period)
        if not gate.get("enabled"):
            failures.append(f"{label}未通过历史盲测报告门禁")
            continue
        evidence = dict(gate.get("evidence") or {})
        evaluated = int(evidence.get("evaluated_count") or 0)
        win_rate = float(evidence.get("win_rate") or 0.0)
        profit_factor = float(evidence.get("profit_factor") or 0.0)
        avg_return = float(evidence.get("avg_return_pct") or 0.0)
        if evaluated < min_evaluated:
            failures.append(f"{label}完成交易{evaluated:,}笔 < {min_evaluated:,}笔")
        if win_rate < min_win_rate:
            failures.append(f"{label}胜率{win_rate:.2f}% < {min_win_rate:.2f}%")
        if profit_factor < min_profit_factor:
            failures.append(f"{label}盈利因子{profit_factor:.2f} < {min_profit_factor:.2f}")
        if avg_return < min_avg_return:
            failures.append(f"{label}平均净收益{avg_return:+.2f}% < {min_avg_return:+.2f}%")
    ready = not failures
    return {
        "ready": ready,
        "status": "target_passed" if ready else "target_not_met",
        "reason": "已达到实盘目标门槛" if ready else "已允许生成通过基础盲测的研究报告，但尚未达到实盘目标门槛",
        "target": {
            "required_periods": required_periods,
            "min_evaluated_count": min_evaluated,
            "min_win_rate": min_win_rate,
            "min_profit_factor": min_profit_factor,
            "min_avg_return_pct": min_avg_return,
        },
        "failures": failures,
    }


def _ml_period_gate(profile: dict, period: str, manifest: dict) -> dict:
    period_meta = dict(((manifest or {}).get("periods") or {}).get(period) or {})
    if not period_meta:
        return {
            "enabled": False,
            "status": "model_period_missing",
            "reason": f"当前活动机器学习模型未训练{REPORT_PERIOD_LABELS[period]}周期",
            "evidence": {},
        }
    models = dict(period_meta.get("models") or {})
    requested = str(profile.get("ml_model_key") or "ensemble")
    if requested == "ensemble":
        usable = [row for row in models.values() if bool((row or {}).get("is_usable"))]
        enabled = bool(usable)
        model_label = "、".join(str(row.get("model_label") or row.get("model_key") or "") for row in usable)
        reason = (
            f"{REPORT_PERIOD_LABELS[period]}集成模型已通过质量门槛：{model_label}"
            if enabled else f"{REPORT_PERIOD_LABELS[period]}没有通过质量门槛的集成成员"
        )
        evidence = {"usable_model_count": len(usable), "model_keys": [row.get("model_key") for row in usable]}
    else:
        row = dict(models.get(requested) or {})
        enabled = bool(row.get("is_usable"))
        label = str(row.get("model_label") or requested)
        capabilities = []
        if row.get("return_usable"):
            capabilities.append("收益排序")
        if row.get("probability_usable"):
            capabilities.append("涨跌概率")
        reason = (
            f"{label}已通过{REPORT_PERIOD_LABELS[period]}质量门槛（{'、'.join(capabilities) or '有效能力'}）"
            if enabled else f"{label}未通过{REPORT_PERIOD_LABELS[period]}质量门槛"
        )
        evidence = {
            "model_key": requested,
            "quality_score": row.get("activation_quality_score"),
            "return_usable": bool(row.get("return_usable")),
            "probability_usable": bool(row.get("probability_usable")),
        }
    return {
        "enabled": enabled,
        "status": "model_passed" if enabled else "model_failed",
        "reason": reason,
        "evidence": evidence,
    }


def _cycle_period_gate(period: str, manifest: dict) -> dict:
    cycle_by_period = {"daily": "short", "weekly": "medium", "monthly": "long"}
    cycle_key = cycle_by_period[period]
    row = dict(((manifest or {}).get("cycles") or {}).get(cycle_key) or {})
    enabled = bool(row.get("is_usable")) and bool(row.get("top_usable") or row.get("bottom_usable"))
    cycle_label = {
        "short": "短线10日",
        "medium": "中线周周期20个交易日",
        "long": "长线60日",
    }[cycle_key]
    reason = (
        f"{cycle_label}顶部/底部模型已通过样本外质量门槛"
        if enabled else f"{cycle_label}模型缺失或未通过样本外质量门槛"
    )
    return {
        "enabled": enabled,
        "status": "model_passed" if enabled else "model_failed",
        "reason": reason,
        "evidence": {
            "cycle_key": cycle_key,
            "model_key": row.get("model_key"),
            "quality_score": row.get("quality_score"),
            "top_usable": bool(row.get("top_usable")),
            "bottom_usable": bool(row.get("bottom_usable")),
        },
    }


def algorithm_catalog_payload(root: Path | None = None) -> dict:
    """算法目录附带逐周期生产可用性，前后端共用同一质量门禁。"""
    selected_root = Path(root or ROOT).resolve()
    catalog = QuantApp().recommendation_algorithm_catalog()
    history = _historical_period_metrics(selected_root)
    ml_manifest = active_ml_manifest(selected_root) or {}
    cycle_manifest = active_cycle_manifest(selected_root) or {}
    algorithms = []
    for raw in catalog.get("algorithms", []):
        item = dict(raw)
        profile = dict(item.get("parameters") or {})
        version = str(item.get("version") or profile.get("version") or "")
        period_availability = {}
        for period in REPORT_PERIODS:
            algorithm_key = str(item.get("key") or "")
            force_enabled = period in EXPLICIT_REPORT_PERIODS.get(algorithm_key, frozenset())
            if profile.get("cycle_required"):
                gate = _cycle_period_gate(period, cycle_manifest)
            elif profile.get("ml_required"):
                gate = _ml_period_gate(profile, period, ml_manifest)
            elif profile.get("provisional_report_enabled"):
                gate = _provisional_historical_gate(
                    history.get((str(item.get("key") or ""), version, period))
                )
            else:
                gate = _historical_gate(history.get((str(item.get("key") or ""), version, period)))
            if force_enabled and not gate.get("enabled"):
                gate = {
                    **gate,
                    "enabled": True,
                    "status": "explicitly_enabled",
                    "reason": f"该算法与报告周期已明确开放生成；原质量提示：{gate.get('reason') or '未通过门禁'}",
                }
            period_availability[period] = gate
        item["period_availability"] = period_availability
        item["available_periods"] = [period for period, gate in period_availability.items() if gate.get("enabled")]
        readiness = _production_readiness(profile, period_availability)
        item["production_readiness"] = readiness
        item["production_ready"] = bool(readiness.get("ready"))
        algorithms.append(item)
    return {"ok": True, **catalog, "algorithms": algorithms}


def algorithm_period_gate(algorithm: str, period: str, root: Path | None = None) -> dict | None:
    if period not in REPORT_PERIODS:
        return None
    key = _normalize_algorithm_key(algorithm)
    for item in algorithm_catalog_payload(root).get("algorithms", []):
        if item.get("key") == key:
            return dict((item.get("period_availability") or {}).get(period) or {})
    return None


def _algorithm_guide_config(root: Path, name: str) -> dict:
    candidates = [root / "configs" / name]
    default_path = ROOT / "configs" / name
    if default_path.resolve() != candidates[0].resolve():
        candidates.append(default_path)
    for path in candidates:
        if not path.exists():
            continue
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if isinstance(loaded, dict):
            return loaded
    return {}


def _algorithm_guide_value(value) -> str:
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if value is None:
        return "-"
    return str(value)


def _algorithm_guide_table(headers: list[str], rows: list[list[object]]) -> str:
    def clean(value: object) -> str:
        return _algorithm_guide_value(value).replace("|", "\\|").replace("\n", "<br>")

    lines = [
        "| " + " | ".join(clean(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(clean(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def _algorithm_guide_feature_description(name: str) -> tuple[str, str]:
    exact = {
        "rsi_14": ("动量位置", "衡量14日超买超卖位置，帮助区分趋势延续与过热/超卖。"),
        "atr_pct": ("风险", "ATR占价格比例，衡量真实波动和止损距离。"),
        "intraday_range_pct": ("日内风险", "衡量当日高低振幅，识别异常波动。"),
        "gap_open_pct": ("跳空", "识别高开追价或低开风险。"),
        "price_volume_corr_10": ("价量关系", "衡量10日价格与成交量共振或背离。"),
        "turnover_rate": ("交易活跃度", "衡量换手强度，辅助识别拥挤与流动性。"),
        "asset_is_etf": ("资产类型", "区分个股与ETF的波动、成本和行为差异。"),
        "momentum_acceleration_5_20": ("周期加速度", "比较5日与20日动量，识别短周期加速或衰减。"),
        "momentum_acceleration_20_60": ("周期加速度", "比较20日与60日动量，识别中周期拐点。"),
        "volatility_ratio_5_20": ("波动结构", "比较5日与20日波动，识别波动突然扩张或收敛。"),
        "volatility_ratio_20_60": ("波动结构", "比较20日与60日波动，识别中期风险切换。"),
        "range_position_20": ("区间位置", "衡量价格在20日高低区间的位置。"),
        "range_position_60": ("区间位置", "衡量价格在60日高低区间的位置。"),
        "price_volume_divergence": ("价量背离", "比较短期收益与量能趋势，识别价涨量弱或价跌量衰。"),
    }
    if name in exact:
        return exact[name]
    if name.startswith("ret_"):
        return "多周期收益", "衡量对应窗口的价格动量，帮助判断方向与持续性。"
    if "ma" in name and name.endswith("_gap"):
        return "均线结构", "衡量价格或均线之间的偏离，帮助识别趋势层级与追价风险。"
    if name.startswith("volatility_"):
        return "波动率", "衡量对应窗口的收益波动，帮助控制高波动候选。"
    if name.startswith("drawdown_"):
        return "回撤", "衡量对应窗口从高点的回撤，帮助识别风险和潜在修复空间。"
    if name.startswith("distance_high_"):
        return "高点距离", "衡量距离阶段高点的位置，帮助识别突破、顶部和上方空间。"
    if name.startswith("distance_low_"):
        return "低点距离", "衡量距离阶段低点的位置，帮助识别底部和下方风险。"
    if name.startswith("volume_"):
        return "成交量", "衡量量能变化、量比或量能趋势，帮助确认价格信号。"
    if name.startswith("amount_"):
        return "成交额", "衡量资金活跃度和流动性变化，帮助过滤弱成交信号。"
    return "技术特征", "作为模型输入描述当前价格、风险或交易结构。"


def _algorithm_guide_ml_factor_table(feature_names: list[str]) -> str:
    rows = []
    for name in feature_names:
        group, help_text = _algorithm_guide_feature_description(name)
        rows.append([name, group, help_text, "模型训练学习，无固定手工权重", "影响大小以当前模型特征重要性和样本状态为准"])
    return _algorithm_guide_table(["因子", "类别", "作用", "权重", "帮助大小"], rows)


def _algorithm_guide_effective_profile(profile: dict, period: str) -> dict:
    effective = dict(profile or {})
    overrides = profile.get("period_overrides") if isinstance(profile, dict) else None
    if isinstance(overrides, dict) and isinstance(overrides.get(period), dict):
        effective.update(overrides[period])
    return effective


def _algorithm_guide_profile_table(profile: dict, period: str) -> str:
    effective = _algorithm_guide_effective_profile(profile, period)
    keys = [
        "min_algorithm_score", "min_base_score", "max_stop_risk_pct", "min_reward_risk",
        "risk_penalty", "reward_risk_bonus", "observation_weight", "asset_weights",
        "strategy_weights", "included_strategies", "excluded_strategies", "ml_enabled",
        "ml_required", "ml_model_key", "ml_blend_weight", "ml_score_weight",
        "ml_min_probability", "ml_min_expected_return_pct", "ml_min_quality",
        "ml_adjust_sell_target", "ml_adjust_stop_loss", "ml_scale_position",
        "automatic_report_update", "direct_market_sizing", "production_gate",
    ]
    explanations = {
        "min_algorithm_score": "最终算法分下限",
        "min_base_score": "基础规则分下限",
        "max_stop_risk_pct": "买入价到止损价的最大距离",
        "min_reward_risk": "最低预期盈亏比",
        "risk_penalty": "止损风险对最终分的扣分系数",
        "reward_risk_bonus": "盈亏比对最终分的加分系数",
        "observation_weight": "观察类信号的评分保留比例",
        "asset_weights": "个股/ETF最终评分乘数",
        "strategy_weights": "各基础信号最终评分乘数",
        "included_strategies": "当前周期允许进入的基础信号",
        "excluded_strategies": "明确排除的基础信号",
        "ml_enabled": "是否允许机器学习覆盖层",
        "ml_required": "是否必须有可用模型输出才推荐",
        "ml_model_key": "指定模型或模型集成",
        "ml_blend_weight": "规则点位与模型点位的基础融合比例",
        "ml_score_weight": "模型边际对最终评分的放大系数",
        "ml_min_probability": "模型上涨概率最低门槛",
        "ml_min_expected_return_pct": "模型预期收益最低门槛，单位百分点",
        "ml_min_quality": "现役模型最低质量门槛",
        "ml_adjust_sell_target": "是否允许模型调整预测卖出点",
        "ml_adjust_stop_loss": "是否允许模型收紧止损",
        "ml_scale_position": "是否按模型置信度缩减仓位",
        "automatic_report_update": "是否参与定时自动报告更新",
        "direct_market_sizing": "是否直接使用算法自己的市场仓位开关",
        "production_gate": "生产可用性验收条件",
    }
    rows = [[key, effective[key], explanations[key]] for key in keys if key in effective]
    return _algorithm_guide_table(["参数", "当前值", "作用"], rows)


def _algorithm_guide_balanced(period: str, strategy_cfg: dict, risk_cfg: dict, profile: dict) -> str:
    rules = dict((strategy_cfg.get("period_rules") or {}).get(period) or {})
    period_text = {
        "daily": (
            "读取最新日线后，为个股计算MA5/20/60、近5日收益、20日高点、ATR和量价状态；"
            "仅保留站上MA20、MA20不弱于MA60、短线动量未破坏且触发价距离现价不超过5%的 daily_trigger。"
            "ETF要求站上MA20且近5日收益不低于-1%。",
            "个股基础分=55+近5日动量项（上限20）+接近20日高点10分+量能调整；"
            "ETF基础分=50+近5日动量项（上限20）+近20日动量项（上限15）+量能调整。",
            "1至3日不能站稳触发价则放弃；持仓后放量跌破MA5或MA20减仓。",
        ),
        "weekly": (
            "读取约20至60日趋势结构；个股要求收盘同时高于MA20和MA60、20日收益为正，"
            "ETF也要求MA20/MA60多头和20日正收益。",
            "个股基础分=50+20日动量项（上限25）+60日动量项（上限15）+量能调整；"
            "ETF基础分=55+20日动量项（上限25）+60日动量项（上限15）-20日波动惩罚（最多12）+量能调整。",
            "个股跌破MA20且不能收回或相对排名转弱时退出；ETF排名跌出前6或收盘跌破MA20时调出。",
        ),
        "monthly": (
            "读取60至120日趋势和回撤；个股要求站上MA60/MA120、60日收益为正且60日回撤不低于-16%；"
            "当前综合平衡月报只允许 monthly_core_allocation，不输出月度ETF旧信号。",
            "个股基础分=50+60日动量项（上限25）+MA60高于MA120奖励10分+回撤结构项（上限10）+量能调整。",
            "月末复核60日趋势、回撤和相对强弱；跌破MA60则退出核心池。",
        ),
    }[period]
    ml_cfg = strategy_cfg.get("machine_learning") or {}
    return f"""## 完整分析流程

1. 数据截止：只读取报告日及以前已落地的个股/ETF日线、成交量、成交额和换手率，不使用未来数据。
2. 基础特征：{period_text[0]}
3. 基础打分：{period_text[1]}
4. 算法过滤：先检查基础分、止损距离、预期盈亏比，再按资产权重、策略权重、市场状态和模型调整计算最终分。
5. 机器学习融合：当前基础融合权重为 {profile.get('ml_blend_weight', 0.35)}，评分影响系数为 {profile.get('ml_score_weight', 0.75)}。当前训练周期配置为 {_algorithm_guide_value(ml_cfg.get('periods', []))}；没有通过门槛的对应周期能力时自动使用规则结果。
6. 点位与仓位：预测卖出位取最小目标收益、风险收益目标和附近技术压力位中的较高者，再受周期涨幅上限约束；模型只能收紧止损和缩减仓位，不能放宽规则风险边界。
7. 报告输出：按最终算法分排序，写入推荐价、失效价、止损价、预测卖出价、卖出规则、最大仓位和原因。

## 基础因子与评分贡献

规则层直接使用价格趋势、收益动量、均线、ATR、回撤、波动率和量价关系。机器学习覆盖层共有 {len(FEATURE_COLUMNS)} 个输入特征；这些特征没有人工固定权重，权重由训练样本学习，模型对最终结果的总影响由 `ml_blend_weight` 和 `ml_score_weight` 限制。

{_algorithm_guide_ml_factor_table(FEATURE_COLUMNS)}

## 当前周期规则参数

{_algorithm_guide_table(["参数", "当前值", "作用"], [[key, value, "基础信号生成和风险边界"] for key, value in rules.items()])}

## 止盈、止损与仓位

- 止盈/退出：{period_text[2]}
- 数字目标价：日报最低目标3%、风险收益倍数1.5；周报最低目标6%、倍数2.0；月报最低目标10%、倍数2.5，并受个股/ETF周期涨幅上限约束。
- 止损：先用均线、ATR或结构失效位生成规则止损，再受本周期最大止损风险和算法最大风险双重限制；机器学习只能把止损抬高，不能降低止损扩大亏损。
- 单票仓位基础上限：个股 {risk_cfg.get('max_stock_position_pct', 0.12):.1%}，ETF {risk_cfg.get('max_etf_position_pct', 0.30):.1%}；最终还要经过市场状态、模型置信度和组合风控缩减。
"""


def _algorithm_guide_cycle(period: str, strategy_cfg: dict, profile: dict) -> str:
    cfg = strategy_cfg.get("cycle_turning") or {}
    cycle_key = {"daily": "short", "weekly": "medium", "monthly": "long"}[period]
    cycle_label = {"short": "短线", "medium": "中线周周期", "long": "长线"}[cycle_key]
    horizon = cfg.get(f"{cycle_key}_horizon")
    lookback = cfg.get(f"{cycle_key}_lookback")
    threshold = cfg.get(f"{cycle_key}_move_threshold_pct")
    tolerance = cfg.get(f"{cycle_key}_local_tolerance_pct")
    strategy_weight = (profile.get("strategy_weights") or {}).get(f"cycle_{cycle_key}_bottom", 1.0)
    top_weight = (profile.get("strategy_weights") or {}).get(f"cycle_{cycle_key}_top", 1.0)
    return f"""## 完整分析流程

1. 周期映射：本{REPORT_PERIOD_LABELS[period]}固定使用 `{cycle_key}` {cycle_label}模型，预测未来 {horizon} 个交易日，局部位置回看 {lookback} 个交易日，避免不同持有周期混用标签。
2. 标签生成：当前价距离过去区间低点不超过 {tolerance}% 且未来最大上涨至少 {threshold}% 时标记底部样本；靠近区间高点且未来最大下跌至少 {threshold}% 时标记顶部样本。ETF阈值乘 {cfg.get('etf_threshold_scale', 0.72)}。
3. 特征生成：使用 {len(CYCLE_FEATURE_COLUMNS)} 个特征，其中 {len(FEATURE_COLUMNS)} 个通用技术/量价特征，另加7个动量加速度、波动率比、区间位置和价量背离特征。
4. 时序训练：训练集日期严格早于验证集；顶部与底部各自训练分类器，并分别检查AUC和平衡准确率。未通过门槛的方向回退到规则概率。
5. 概率融合：已通过验证的模型概率占 {cfg.get('ml_blend_weight', 0.70):.0%}，规则概率占 {1-float(cfg.get('ml_blend_weight', 0.70)):.0%}。底部/顶部概率至少达到 {cfg.get('signal_bottom_probability', 0.80):.0%}/{cfg.get('signal_top_probability', 0.80):.0%}，且两者差至少 {cfg.get('signal_probability_margin', 0.04):.0%} 才输出。
6. 信号性质：底部是建仓机会；顶部是减仓/风险预警，不按买入信号处理。底部策略评分乘数 {strategy_weight}，顶部策略评分乘数 {top_weight}。
7. 价格与风险：止损距离取ATR倍数与固定风险距离的较大者；短/中/长周期ATR倍数分别为1.5/1.8/2.2。预测卖出位再结合20/60/120日高点和周期风险收益目标。
8. 报告输出：写入顶/底概率、规则概率、模型、质量分、置信度、推荐/风险动作、点位和解释。

## 因子、权重与帮助大小

机器学习特征没有固定人工权重，由各周期现役模型学习。规则回退概率有明确人工贡献：RSI 24%、区间高低位置25%、回撤20%、近期涨跌17%（顶部为近期上涨20%并配合8%的非回撤项）、量能耗竭10%，常数底座4%。这些百分比表示规则概率公式的最大理论贡献，不代表收益率提升。

{_algorithm_guide_ml_factor_table(CYCLE_FEATURE_COLUMNS)}

## 训练与信号参数

{_algorithm_guide_table(["参数", "当前值", "作用"], [
    [f"{cycle_key}_horizon", horizon, "预测未来交易日数"],
    [f"{cycle_key}_lookback", lookback, "局部顶底回看窗口"],
    [f"{cycle_key}_move_threshold_pct", threshold, "个股未来涨跌标签阈值"],
    [f"{cycle_key}_local_tolerance_pct", tolerance, "靠近历史高低点的容忍度"],
    ["etf_threshold_scale", cfg.get("etf_threshold_scale", 0.72), "ETF标签阈值缩放"],
    ["promotion_min_auc", cfg.get("promotion_min_auc", 0.515), "样本外AUC门槛"],
    ["promotion_min_balanced_accuracy", cfg.get("promotion_min_balanced_accuracy", 0.52), "平衡准确率门槛"],
    ["validation_folds", cfg.get("validation_folds", 2), "清除式时序验证折数"],
    ["random_seed", cfg.get("random_seed"), "保证抽样与训练可复现"],
])}

## 止盈、止损与仓位

- 底部止盈：底部概率回落至50%以下、触及预测卖出位，或周期方向转为顶部风险时退出。
- 底部止损：短周期固定风险距离约个股5.5%/ETF3.5%，中周期约7.5%/5.0%，长周期约10%/6.5%；同时使用ATR距离，取更宽者形成结构容错，但最终仍受算法最大止损风险 {profile.get('max_stop_risk_pct', 0.20):.0%} 限制。
- 顶部信号：直接作为风险预警或减仓依据，不设置建仓止盈。
- 基础最大仓位：短/中/长周期个股约7%/8%/9%，ETF约9%/10%/11%，再经过组合风险约束。
"""


def _algorithm_guide_multi_timeframe(period: str, strategy_cfg: dict, risk_cfg: dict) -> str:
    cfg = strategy_cfg.get("multi_timeframe_rotation") or {}
    stock = cfg.get("stock") or {}
    etf = cfg.get("etf") or {}
    stock_rows = [
        ["ROE", "质量", "35% × 质量30% = 10.5%", "衡量股东资本盈利效率"],
        ["每股经营现金流", "质量", "20% × 30% = 6.0%", "验证利润含金量"],
        ["毛利率", "质量", "15% × 30% = 4.5%", "衡量产品与竞争力"],
        ["营收增长", "质量", "15% × 30% = 4.5%", "衡量业务扩张"],
        ["利润增长", "质量", "15% × 30% = 4.5%", "衡量盈利增长"],
        ["20日动量（跳过近5日）", "动量", "25% × 动量内75% × 35% = 6.56%", "降低短线反转污染"],
        ["60日动量（跳过近5日）", "动量", "45% × 75% × 35% = 11.81%", "主导中期趋势"],
        ["120日动量（跳过近5日）", "动量", "30% × 75% × 35% = 7.88%", "确认长期方向"],
        ["25日趋势斜率", "趋势质量", "25% × 25% × 35% = 2.19%", "确认短中期趋势"],
        ["60日趋势斜率", "趋势质量", "45% × 25% × 35% = 3.94%", "确认主趋势稳定度"],
        ["120日趋势斜率", "趋势质量", "30% × 25% × 35% = 2.63%", "确认长期趋势"],
        ["20日波动率", "低风险", "40% × 20% = 8.0%", "偏好短期低波动"],
        ["60日波动率", "低风险", "30% × 20% = 6.0%", "偏好中期低波动"],
        ["120日回撤", "低风险", "30% × 20% = 6.0%", "回避深回撤结构"],
        ["PE TTM", "价值", "60% × 15% = 9.0%", "正估值中偏好较低PE"],
        ["PB", "价值", "40% × 15% = 6.0%", "正估值中偏好较低PB"],
    ]
    etf_rows = [
        ["120日收益", "月度40%", "最终16%", "确认中长期收益方向"],
        ["250日收益", "月度30%", "最终12%", "确认长期趋势"],
        ["120日趋势", "月度20%+周度20%", "最终20%", "确认长期趋势质量"],
        ["低波动", "月/周各10%", "最终10%", "偏好波动更低的ETF"],
        ["25日趋势", "周度35%", "最终21%", "捕捉近期轮动"],
        ["60日趋势", "周度35%", "最终21%", "确认中期轮动持续性"],
    ]
    period_flow = {
        "daily": "从月度核心池和周度目标池中寻找当日可执行点；个股必须出现回调企稳或1.2至2.5倍量比的温和突破，且距离MA20不超过2ATR；ETF检查长趋势、近5日不过热、波动率、综合分和QDII溢价。",
        "weekly": "在月度合格池内按综合分轮动；个股目标前15，旧持仓前30保留、跌出前40退出；ETF最多2只，旧持仓前4保留、跌出前5退出，并检查相关性和替换分差。",
        "monthly": "先做价格、流动性、MA120和60日正趋势过滤，再建立前50只质量趋势核心股池；ETF用MA200、120日收益和趋势斜率确定进攻、防守或货币方向。",
    }[period]
    return f"""## 完整分析流程

1. 数据准备：读取报告日以前的日线、成交量/额、行业、已公告财务快照、PE/PB和ETF溢价；财务数据按公告日防止未来函数。
2. 个股预筛：价格不低于 {stock.get('minimum_price', 5.0)} 元，20日日均成交额至少 {float(stock.get('minimum_average_amount', 100000000))/100000000:.1f} 亿元，收盘站上MA120、60日收益和斜率为正。
3. 个股评分：16个原子评分输入形成质量30%、动量35%、低风险20%、价值15%的100分综合分；缺失财务/估值项按中性分处理。
4. ETF评分：6个唯一评分输入形成月度分和周度分，再按月度40%、周度60%合成综合分。
5. 本周期处理：{period_flow}
6. 仓位：个股按逆波动率分配，并受单票、行业和市场总仓位约束；ETF按逆波动率分配，受最多2只、单只上限和相关性约束。
7. 市场仓位为0时：只有“全部信号裁决”实际选出建仓标的才按原有风控约束分配一定仓位；没有建仓标的时仍保持0仓位。不会用固定10%强行覆盖裁决结果。
8. 报告输出：写入排名、四类分数、买入形态、目标仓位、推荐/止损/卖出点、持仓天数和退出原因。

## 个股因子、权重与帮助大小（16个原子输入）

权重表示对100分综合分的最大理论贡献，实际得分由全市场与行业混合百分位决定，不代表收益率提升。

{_algorithm_guide_table(["因子", "分组", "最终权重", "作用"], stock_rows)}

## ETF因子、权重与帮助大小（6个唯一输入）

{_algorithm_guide_table(["因子", "所在子分", "最终权重", "作用"], etf_rows)}

## 关键参数

{_algorithm_guide_table(["参数", "当前值", "作用"], [
    ["monthly_pool_size", stock.get("monthly_pool_size", 50), "月度核心股池数量"],
    ["weekly_target_size", stock.get("weekly_target_size", 15), "周度目标个股数量"],
    ["weekly_keep_rank / weekly_exit_rank", f"{stock.get('weekly_keep_rank', 30)} / {stock.get('weekly_exit_rank', 40)}", "控制换手和退出"],
    ["maximum_position", stock.get("maximum_position", 0.10), "单只个股目标上限"],
    ["maximum_industry_weight", stock.get("maximum_industry_weight", 0.25), "单行业上限"],
    ["stop_loss_pct_by_period", stock.get("stop_loss_pct_by_period", {}), "个股分周期保护止损"],
    ["profit_target_pct", stock.get("profit_target_pct", {}), "个股分周期目标收益"],
    ["ETF maximum_assets", etf.get("maximum_assets", 2), "ETF最多同时持有数量"],
    ["ETF maximum_position", etf.get("maximum_position", 0.60), "单只ETF目标上限"],
    ["ETF maximum_correlation", etf.get("maximum_correlation", 0.85), "两只ETF 60日相关系数上限"],
    ["premium_buy / exit", f"{etf.get('premium_buy_limit_pct', 1.5)}% / {etf.get('premium_exit_limit_pct', 3.0)}%", "QDII买入与退出溢价线"],
    ["portfolio_risk_per_trade_pct", risk_cfg.get("portfolio_risk_per_trade_pct", 0.006), "组合单笔计划亏损预算"],
])}

## 止盈、止损与退出

- 个股目标收益：日报 {float((stock.get('profit_target_pct') or {}).get('daily', 0.03)):.0%}、周报 {float((stock.get('profit_target_pct') or {}).get('weekly', 0.05)):.0%}、月报 {float((stock.get('profit_target_pct') or {}).get('monthly', 0.03)):.0%}；持仓满 {stock.get('minimum_hold_days', 8)} 日后启用 {stock.get('trailing_atr_multiple', 3.0)} ATR跟踪止损。
- 个股保护止损：日报/周报/月报分别为 {float((stock.get('stop_loss_pct_by_period') or {}).get('daily', 0.05)):.0%}/{float((stock.get('stop_loss_pct_by_period') or {}).get('weekly', 0.07)):.0%}/{float((stock.get('stop_loss_pct_by_period') or {}).get('monthly', 0.07)):.0%}，同时检查MA60、排名和真实持仓成本。
- ETF退出：持仓最高价回撤 {float(etf.get('trailing_stop_pct', 0.08)):.0%}、趋势资格失效、排名跌出前 {etf.get('weekly_exit_rank', 5)} 或溢价超过 {etf.get('premium_exit_limit_pct', 3.0)}%时退出；组合回撤 {float(etf.get('portfolio_reduce_drawdown_pct', 0.06)):.0%} 减半，{float(etf.get('portfolio_cash_drawdown_pct', 0.10)):.0%} 转货币ETF。
"""


def default_algorithm_guide(item: dict, period: str, root: Path | None = None) -> str:
    if period not in REPORT_PERIODS:
        raise ValueError("报告周期只支持 daily、weekly、monthly")
    selected_root = Path(root or ROOT).resolve()
    strategy_cfg = _algorithm_guide_config(selected_root, "strategy.yaml")
    risk_cfg = _algorithm_guide_config(selected_root, "risk.yaml")
    algorithm = str(item.get("key") or "")
    profile = dict(item.get("parameters") or {})
    availability = dict((item.get("period_availability") or {}).get(period) or {})
    availability_text = "可生成" if availability.get("enabled") else "当前不可生成"
    header = f"""# {item.get('label') or algorithm} · {REPORT_PERIOD_LABELS[period]}算法说明

> 算法ID：`{algorithm}`<br>
> 算法版本：`{item.get('version') or profile.get('version') or '-'}`<br>
> 信号引擎：`{item.get('signal_engine_version') or profile.get('signal_engine') or '-'}`<br>
> 当前状态：{availability_text}；{availability.get('reason') or '未提供质量门禁说明'}<br>
> 本文件由系统首次创建，之后人工编辑内容会原样保存在本地，不会自动覆盖。

## 算法定位

{item.get('description') or '使用当前策略和风险配置生成推荐。'}

## 当前算法参数

{_algorithm_guide_profile_table(profile, period)}

"""
    if algorithm == "balanced":
        body = _algorithm_guide_balanced(period, strategy_cfg, risk_cfg, profile)
    elif algorithm == "cycle_turning":
        body = _algorithm_guide_cycle(period, strategy_cfg, profile)
    elif algorithm == "multi_timeframe_rotation":
        body = _algorithm_guide_multi_timeframe(period, strategy_cfg, risk_cfg)
    else:
        body = f"""## 完整分析流程

1. 读取报告日及以前的数据。
2. 根据算法参数生成基础候选、评分、推荐价、止损价和目标价。
3. 经过风险、仓位和质量门禁后写入报告。

## 因子、止盈与止损

当前算法未配置专用说明模板，请在本地编辑补充因子、权重、止盈、止损和完整流程。
"""
    return header + body.strip() + "\n"


def _algorithm_guide_path(algorithm: str, period: str, root: Path) -> Path:
    if not re.fullmatch(r"[a-z0-9_]+", algorithm) or period not in REPORT_PERIODS:
        raise ValueError("算法或报告周期不合法")
    guide_dir = (root / ALGORITHM_GUIDE_DIR).resolve()
    path = (guide_dir / f"{algorithm}_{period}.md").resolve()
    try:
        path.relative_to(guide_dir)
    except ValueError as exc:
        raise ValueError("算法说明路径不合法") from exc
    return path


def algorithm_guides_payload(root: Path | None = None) -> dict:
    selected_root = Path(root or ROOT).resolve()
    catalog = algorithm_catalog_payload(selected_root)
    algorithms = []
    with ALGORITHM_GUIDE_LOCK:
        for raw in catalog.get("algorithms", []):
            item = dict(raw)
            algorithm = str(item.get("key") or "")
            guides = {}
            for period in REPORT_PERIODS:
                path = _algorithm_guide_path(algorithm, period, selected_root)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(default_algorithm_guide(item, period, selected_root), encoding="utf-8")
                stat = path.stat()
                guides[period] = {
                    "period": period,
                    "period_label": REPORT_PERIOD_LABELS[period],
                    "path": path.relative_to(selected_root).as_posix(),
                    "content": path.read_text(encoding="utf-8"),
                    "updated_at": pd.Timestamp.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "size": stat.st_size,
                }
            item["guides"] = guides
            algorithms.append(item)
    return {
        "ok": True,
        "directory": ALGORITHM_GUIDE_DIR.as_posix(),
        "periods": [{"key": key, "label": REPORT_PERIOD_LABELS[key]} for key in REPORT_PERIODS],
        "algorithms": algorithms,
    }


def save_algorithm_guide(algorithm: str, period: str, content: str, root: Path | None = None) -> dict:
    selected_root = Path(root or ROOT).resolve()
    algorithm_key = str(algorithm or "").strip()
    period_key = str(period or "").strip().lower()
    available = {str(item.get("key") or "") for item in algorithm_catalog_payload(selected_root).get("algorithms", [])}
    if algorithm_key not in available:
        raise ValueError("算法不存在或已被停用")
    if period_key not in REPORT_PERIODS:
        raise ValueError("报告周期只支持 daily、weekly、monthly")
    if not isinstance(content, str):
        raise ValueError("算法说明内容必须是文本")
    if len(content.encode("utf-8")) > 2_000_000:
        raise ValueError("算法说明不能超过2MB")
    path = _algorithm_guide_path(algorithm_key, period_key, selected_root)
    with ALGORITHM_GUIDE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(content, encoding="utf-8")
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        stat = path.stat()
    return {
        "ok": True,
        "algorithm": algorithm_key,
        "period": period_key,
        "path": path.relative_to(selected_root).as_posix(),
        "updated_at": pd.Timestamp.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "size": stat.st_size,
        "message": f"{REPORT_PERIOD_LABELS[period_key]}算法说明已保存到本地 Markdown",
    }


def all_report_jobs(
    root: Path | None = None,
    scopes: tuple[str, ...] = BATCH_REPORT_SCOPES,
    source: str = "web",
    periods: tuple[str, ...] = REPORT_PERIODS,
) -> tuple[list[dict], list[dict]]:
    catalog = algorithm_catalog_payload(root)
    normalized_source = str(source or "web").strip().lower()
    selected_periods = tuple(
        dict.fromkeys(
            str(period or "").strip().lower()
            for period in periods
            if str(period or "").strip().lower() in REPORT_PERIODS
        )
    )
    jobs: list[dict] = []
    skipped: list[dict] = []
    for item in catalog.get("algorithms", []):
        algorithm_key = str(item.get("key") or "").strip()
        algorithm_label = str(item.get("label") or algorithm_key)
        profile = dict(item.get("parameters") or {})
        if not algorithm_key:
            continue
        availability = item.get("period_availability") or {}
        for period in selected_periods:
            gate = dict(availability.get(period) or {})
            if not gate.get("enabled"):
                skipped.append({
                    "algorithm": algorithm_key,
                    "algorithm_label": algorithm_label,
                    "period": period,
                    "period_label": REPORT_PERIOD_LABELS.get(period, period),
                    "reason": gate.get("reason") or "当前算法不支持该报告周期",
                })
                continue
            if normalized_source == "scheduler" and profile.get("automatic_report_update") is False:
                skipped.append({
                    "algorithm": algorithm_key,
                    "algorithm_label": algorithm_label,
                    "period": period,
                    "period_label": REPORT_PERIOD_LABELS.get(period, period),
                    "reason": "该算法已设置为仅人工更新，定时自动任务不运行",
                })
                continue
            for scope in scopes:
                jobs.append({
                    "algorithm": algorithm_key,
                    "algorithm_label": algorithm_label,
                    "period": period,
                    "period_label": REPORT_PERIOD_LABELS.get(period, period),
                    "scope": scope,
                    "scope_label": REPORT_SCOPE_LABELS.get(scope, scope),
                })
    return jobs, skipped


def generate_all_reports(
    task_id: str = "",
    source: str = "web",
    detail_prefix: str = "",
    scopes: tuple[str, ...] = BATCH_REPORT_SCOPES,
    periods: tuple[str, ...] = REPORT_PERIODS,
    report_date: dt.date | None = None,
) -> dict:
    history_task_id = str(task_id or "").strip() or f"reports-all-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    selected_periods = tuple(
        dict.fromkeys(
            str(period or "").strip().lower()
            for period in periods
            if str(period or "").strip().lower() in REPORT_PERIODS
        )
    )
    try:
        jobs, skipped = all_report_jobs(
            ROOT,
            scopes,
            source=source,
            periods=selected_periods,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        record_task_event({
            "action": "failed",
            "task_id": history_task_id,
            "label": COMMAND_LABELS["run_all_reports"],
            "category": "report",
            "source": source,
            "detail": f"报告任务准备失败：{error}",
            "failure_step": "读取报告算法目录",
            "error": error,
        })
        return {
            "ok": False,
            "output": f"报告任务准备失败：{error}",
            "task_id": history_task_id,
            "generated": 0,
            "failed": 1,
            "skipped": 0,
            "reports": [],
            "failures": [{"algorithm": "report_catalog", "error": error}],
            "skipped_items": [],
            "periods": list(selected_periods),
        }
    if not REPORT_BATCH_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "status": 409,
            "output": "已有一键生成所有报告任务正在运行，请稍后再试。",
            "generated": 0,
            "failed": 0,
            "skipped": len(skipped),
        }
    started = dt.datetime.now()
    started_clock = time.perf_counter()
    period_text = "、".join(REPORT_PERIOD_LABELS[period] for period in selected_periods) or "无"
    generated: list[dict] = []
    failures: list[dict] = []
    try:
        record_task_event({
            "action": "begin",
            "task_id": history_task_id,
            "label": COMMAND_LABELS["run_all_reports"],
            "category": "report",
            "source": source,
            "detail": (
                f"{detail_prefix}；报告范围：{period_text}；准备生成 {len(jobs)} 份全部范围报告，"
                f"跳过 {len(skipped)} 个不可用算法周期；沪深/创业板/科创板请按需手动生成。"
                if detail_prefix
                else f"报告范围：{period_text}；准备生成 {len(jobs)} 份全部范围报告，跳过 {len(skipped)} 个不可用算法周期；沪深/创业板/科创板请按需手动生成。"
            ),
            "current_step": "准备算法、周期和市场范围",
        })
        app = QuantApp(report_date=report_date) if report_date is not None else QuantApp()
        preparation = None
        preparation_seconds = 0.0
        prepare_batch = getattr(app, "prepare_report_batch", None)
        if callable(prepare_batch):
            record_task_event({
                "action": "step",
                "task_id": history_task_id,
                "label": COMMAND_LABELS["run_all_reports"],
                "category": "report",
                "current_step": "并发预载本地历史数据并计算公共指标",
            })
            preparation_started = time.perf_counter()
            preparation = prepare_batch(jobs)
            preparation_seconds = round(time.perf_counter() - preparation_started, 3)
        total = len(jobs)
        indexed_jobs = list(enumerate(jobs, start=1))
        grouped_jobs: dict[str, list[tuple[int, dict]]] = {}
        for index, job in indexed_jobs:
            grouped_jobs.setdefault(job["algorithm"], []).append((index, job))
        try:
            configured_workers = int(getattr(app, "data_cfg", {}).get("report_generation_workers", 3))
        except (TypeError, ValueError):
            configured_workers = 3
        worker_count = max(1, min(configured_workers, len(grouped_jobs) or 1))

        def run_algorithm_jobs(group: list[tuple[int, dict]]) -> list[tuple[int, dict, bool]]:
            group_results: list[tuple[int, dict, bool]] = []
            try:
                configured_retries = int(getattr(app, "data_cfg", {}).get("report_generation_retries", 2))
            except (TypeError, ValueError):
                configured_retries = 2
            try:
                retry_delay = float(getattr(app, "data_cfg", {}).get("report_retry_delay_seconds", 2))
            except (TypeError, ValueError):
                retry_delay = 2.0
            max_attempts = max(1, min(5, configured_retries + 1))
            retry_delay = max(0.0, min(30.0, retry_delay))
            for index, job in group:
                if _task_cancelled(history_task_id):
                    raise InterruptedError("任务已被用户终止")
                step = (
                    f"{index}/{total} {job['algorithm_label']} · {job['period_label']} · "
                    f"{job['scope_label']}"
                )
                record_task_event({
                    "action": "step",
                    "task_id": history_task_id,
                    "label": COMMAND_LABELS["run_all_reports"],
                    "category": "report",
                    "current_step": f"并行生成：{step}",
                })
                job_started = time.perf_counter()
                path = None
                last_error = ""
                attempts = 0
                for attempt in range(1, max_attempts + 1):
                    attempts = attempt
                    if _task_cancelled(history_task_id):
                        raise InterruptedError("任务已被用户终止")
                    try:
                        path = app.run(job["period"], scope=job["scope"], algorithm=job["algorithm"])
                        last_error = ""
                        break
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        if attempt < max_attempts:
                            record_task_event({
                                "action": "step",
                                "task_id": history_task_id,
                                "label": COMMAND_LABELS["run_all_reports"],
                                "category": "report",
                                "current_step": f"{step} 第{attempt}次失败，{retry_delay:.1f}秒后重试",
                                "error": last_error,
                            })
                            if retry_delay:
                                if _task_cancelled(history_task_id):
                                    raise InterruptedError("任务已被用户终止")
                                time.sleep(retry_delay)
                try:
                    if last_error:
                        raise RuntimeError(last_error)
                    try:
                        relative_path = Path(path).relative_to(ROOT).as_posix()
                    except ValueError:
                        relative_path = Path(path).as_posix()
                    item = {
                        **job,
                        "path": relative_path,
                        "duration_seconds": round(time.perf_counter() - job_started, 3),
                        "attempts": attempts,
                    }
                    group_results.append((index, item, True))
                except Exception as exc:
                    item = {
                        **job,
                        "error": last_error or f"{type(exc).__name__}: {exc}",
                        "duration_seconds": round(time.perf_counter() - job_started, 3),
                        "attempts": attempts,
                    }
                    group_results.append((index, item, False))
            return group_results

        completed_results: list[tuple[int, dict, bool]] = []
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="report-generate") as executor:
            futures = [executor.submit(run_algorithm_jobs, group) for group in grouped_jobs.values()]
            for future in as_completed(futures):
                if _task_cancelled(history_task_id):
                    raise InterruptedError("任务已被用户终止")
                completed_results.extend(future.result())
        for _index, item, succeeded in sorted(completed_results, key=lambda row: row[0]):
            (generated if succeeded else failures).append(item)
        try:
            try:
                sync_retries = int(getattr(app, "data_cfg", {}).get("report_sync_retries", 2))
            except (TypeError, ValueError):
                sync_retries = 2
            try:
                sync_delay = float(getattr(app, "data_cfg", {}).get("report_retry_delay_seconds", 2))
            except (TypeError, ValueError):
                sync_delay = 2.0
            sync_attempts = max(1, min(4, sync_retries + 1))
            sync_error = ""
            for attempt in range(1, sync_attempts + 1):
                try:
                    sync_report_files()
                    sync_error = ""
                    break
                except Exception as exc:
                    sync_error = f"{type(exc).__name__}: {exc}"
                    if attempt < sync_attempts:
                        if sync_delay:
                            time.sleep(max(0.0, min(30.0, sync_delay)))
            if sync_error:
                raise RuntimeError(sync_error)
        except Exception as exc:
            failures.append({
                "algorithm": "report_sync",
                "algorithm_label": "报告同步",
                "period": "",
                "period_label": "报告同步",
                "scope": "",
                "scope_label": "",
                "error": f"{type(exc).__name__}: {exc}",
                "attempts": locals().get("sync_attempts", 1),
            })
        duration_seconds = round(time.perf_counter() - started_clock, 3)
        duration_ms = int(duration_seconds * 1000)
        output_lines = [
            f"报告范围：{period_text}。",
            f"已生成 {len(generated)} 份全部范围报告。",
            f"跳过 {len(skipped)} 个不可用算法周期。",
            f"并行算法数：{worker_count}；数据预载 {preparation_seconds:.1f} 秒；总耗时 {duration_seconds:.1f} 秒。",
        ]
        output_lines.extend(
            f"- {item.get('algorithm_label')} {item.get('period_label')} {item.get('scope_label')}：{float(item.get('duration_seconds') or 0):.1f} 秒"
            for item in generated
        )
        if failures:
            output_lines.append(f"失败 {len(failures)} 项：")
            output_lines.extend(
                f"- {item.get('algorithm_label')} {item.get('period_label')} {item.get('scope_label')}: {item.get('error')}"
                for item in failures[:20]
            )
        else:
            output_lines.append("全部可用报告生成完成。")
        output = "\n".join(output_lines)
        record_task_event({
            "action": "failed" if failures else "complete",
            "task_id": history_task_id,
            "label": COMMAND_LABELS["run_all_reports"],
            "category": "report",
            "source": source,
            "detail": output,
            "duration_ms": duration_ms,
            "failure_step": failures[0].get("error", "") if failures else "",
            "error": output if failures else "",
        })
        return {
            "ok": not failures,
            "output": output,
            "task_id": history_task_id,
            "generated": len(generated),
            "failed": len(failures),
            "skipped": len(skipped),
            "reports": generated,
            "failures": failures,
            "skipped_items": skipped,
            "preparation": preparation,
            "periods": list(selected_periods),
            "report_date": (
                getattr(app, "today", None) or report_date or dt.date.today()
            ).isoformat(),
            "timing": {
                "workers": worker_count,
                "preparation_seconds": preparation_seconds,
                "total_seconds": duration_seconds,
            },
        }
    except Exception as exc:
        duration_seconds = round(time.perf_counter() - started_clock, 3)
        error = f"{type(exc).__name__}: {exc}"
        detail = (
            f"报告批处理在准备或调度阶段异常中止：{error}；"
            f"已生成 {len(generated)} 份，已发现 {len(failures)} 项失败。"
        )
        record_task_event({
            "action": "failed",
            "task_id": history_task_id,
            "label": COMMAND_LABELS["run_all_reports"],
            "category": "report",
            "source": source,
            "detail": detail,
            "duration_ms": int(duration_seconds * 1000),
            "failure_step": "报告批处理调度",
            "error": error,
        })
        return {
            "ok": False,
            "output": detail,
            "task_id": history_task_id,
            "generated": len(generated),
            "failed": len(failures) + 1,
            "skipped": len(skipped),
            "reports": generated,
            "failures": [*failures, {"algorithm": "report_batch", "error": error}],
            "skipped_items": skipped,
            "periods": list(selected_periods),
            "timing": {"workers": 0, "preparation_seconds": 0.0, "total_seconds": duration_seconds},
        }
    finally:
        REPORT_BATCH_LOCK.release()


def include_unrun_algorithms_in_backtest(result: dict) -> dict:
    """让尚未生成推荐批次的有效算法也出现在页面，并明确说明为何没有收益数据。"""
    output = dict(result or {})
    options = dict(output.get("options") or {})
    option_rows = [dict(row) for row in options.get("algorithms", [])]
    option_map = {str(row.get("value") or ""): row for row in option_rows}
    comparison_rows = [dict(row) for row in output.get("algorithm_comparison", [])]
    comparison_keys = {str(row.get("algorithm_key") or "") for row in comparison_rows}
    selected = str((output.get("filters") or {}).get("algorithm") or "")
    for item in algorithm_catalog_payload().get("algorithms", []):
        key = str(item.get("key") or "")
        if not key or (selected and key != selected):
            continue
        if key not in option_map:
            row = {
                "value": key,
                "label": item.get("label") or key,
                "version": item.get("version") or "-",
                "count": 0,
                "data_status": "尚未生成推荐批次",
            }
            option_rows.append(row)
            option_map[key] = row
        if key not in comparison_keys:
            comparison_rows.append({
                "algorithm_key": key,
                "algorithm_label": item.get("label") or key,
                "algorithm_version": item.get("version") or "-",
                "recommendation_count": 0,
                "evaluated_count": 0,
                "comparison_rank": None,
                "data_status": "尚未生成推荐批次",
            })
    option_rows.sort(key=lambda row: (str(row.get("label") or ""), str(row.get("value") or "")))
    options["algorithms"] = option_rows
    output["options"] = options
    output["algorithm_comparison"] = comparison_rows
    return output


def requested_algorithm(raw_algorithm: str | None) -> str | None:
    catalog = algorithm_catalog_payload()
    available = {item["key"] for item in catalog.get("algorithms", [])}
    key = _normalize_algorithm_key(raw_algorithm or catalog.get("default", DEFAULT_RECOMMENDATION_ALGORITHM))
    return key if key in available else None


REPORT_SYNC_PARSER_VERSION = "4"


def _report_project_root(db_path: Path | None = None, root: Path | None = None) -> Path:
    if root is not None:
        return root.resolve()
    if db_path is not None:
        return db_path.resolve().parent.parent
    return ROOT.resolve()


def _report_number(value, default=None):
    try:
        number = float(str(value).strip().rstrip("%").replace(",", ""))
        return number if pd.notna(number) else default
    except Exception:
        return default


def _report_file_metadata(path: Path, algorithm_keys: set[str] | None = None) -> dict | None:
    period = path.parent.name
    if period not in REPORT_PERIOD_LABELS:
        return None
    prefix = f"{period}_recommendation_"
    if not path.name.startswith(prefix) or path.suffix.lower() != ".md":
        return None
    remainder = path.stem[len(prefix):]
    known_algorithm_keys = set(algorithm_keys or ())
    if not known_algorithm_keys:
        known_algorithm_keys = {
            str(item.get("key") or "")
            for item in QuantApp().recommendation_algorithm_catalog().get("algorithms", [])
            if item.get("key")
        }
    known_algorithm_keys.add(DEFAULT_RECOMMENDATION_ALGORITHM)
    algorithm = DEFAULT_RECOMMENDATION_ALGORITHM
    for key in sorted(known_algorithm_keys, key=len, reverse=True):
        suffix = f"_{key}"
        if remainder.endswith(suffix):
            algorithm = key
            remainder = remainder[:-len(suffix)]
            break
    scope = "all"
    explicit_scope = False
    for candidate in REPORT_SCOPES:
        suffix = f"_{candidate}"
        if remainder.endswith(suffix):
            scope = candidate
            remainder = remainder[:-len(suffix)]
            explicit_scope = True
            break
    if not remainder:
        return None
    return {
        "period": period,
        "scope": scope,
        "algorithm": _normalize_algorithm_key(algorithm),
        "period_token": remainder,
        "explicit_scope": explicit_scope,
    }


def _report_sync_candidates(root: Path) -> list[tuple[Path, dict]]:
    selected: dict[tuple[str, str, str, str], tuple[Path, dict]] = {}
    base = root / "data" / "reports"
    if not base.exists():
        return []
    algorithm_keys = {
        str(item.get("key") or "")
        for item in QuantApp().recommendation_algorithm_catalog().get("algorithms", [])
        if item.get("key")
    }
    for period in REPORT_PERIOD_LABELS:
        folder = base / period
        if not folder.exists():
            continue
        for path in folder.glob("*.md"):
            meta = _report_file_metadata(path, algorithm_keys)
            if meta is None:
                continue
            key = (meta["period"], meta["period_token"], meta["scope"], meta["algorithm"])
            previous = selected.get(key)
            if previous is None or (meta["explicit_scope"] and not previous[1]["explicit_scope"]):
                selected[key] = (path, meta)
    return sorted(selected.values(), key=lambda item: item[0].as_posix())


def _infer_report_signal_type(strategy_name: str, section: str) -> str:
    text = f"{strategy_name} {section}".lower()
    if "cycle" in text and ("top" in text or "顶部" in text):
        return "cycle_top_risk"
    if "cycle" in text and ("bottom" in text or "底部" in text):
        return "cycle_bottom_opportunity"
    if "grid" in text or "网格" in text:
        return "grid_watch"
    if any(token in text for token in ["trigger", "trend", "rotation", "allocation", "触发", "主线", "配置"]):
        return "buy_watch"
    return "watch"


def parse_report_markdown(
    path: Path,
    period: str,
    scope: str,
    algorithm: str,
    root: Path | None = None,
) -> dict:
    """把控制台生成的 Markdown 报告解析为推荐实验和结构化明细。"""
    selected_root = (root or ROOT).resolve()
    text = path.read_text(encoding="utf-8")
    catalog = QuantApp().recommendation_algorithm_catalog()
    profile = next(
        (item for item in catalog.get("algorithms", []) if item.get("key") == algorithm),
        {"key": algorithm, "label": algorithm, "version": "1.0", "description": "由 Markdown 报告同步。"},
    )
    report_date_match = re.search(r"^推荐日期：([^\s]+)", text, re.MULTILINE)
    report_date = report_date_match.group(1).strip() if report_date_match else dt.date.today().isoformat()
    algorithm_match = re.search(r"^- 推荐算法：(.+?)（([a-zA-Z0-9_-]+) v([^）]+)）", text, re.MULTILINE)
    algorithm_label = algorithm_match.group(1).strip() if algorithm_match else str(profile.get("label") or algorithm)
    algorithm_key = _normalize_algorithm_key(algorithm_match.group(2) if algorithm_match else algorithm)
    algorithm_version = algorithm_match.group(3).strip() if algorithm_match else str(profile.get("version") or "1.0")
    description_match = re.search(r"^- 算法说明：(.+)$", text, re.MULTILINE)
    algorithm_description = description_match.group(1).strip() if description_match else str(profile.get("description") or "由 Markdown 报告同步。")
    run_match = re.search(r"^- 实验编号：([^\s]+)", text, re.MULTILINE)
    source_run_id = run_match.group(1).strip() if run_match else ""
    candidate_match = re.search(r"^- 算法筛选前候选：([\d,]+) 条", text, re.MULTILINE)
    market_regime_match = re.search(r"^- 结论：(.+)$", text, re.MULTILINE)
    market_position_match = re.search(r"^- 建议总仓位：([\d.]+)%", text, re.MULTILINE)
    market_reason_match = re.search(r"^- 说明：(.+)$", text, re.MULTILINE)

    current_section = ""
    current_item: dict | None = None
    items: list[dict] = []
    field_names = [
        ("建议减仓/卖出", "predicted_sell_price"),
        ("预测卖出", "predicted_sell_price"),
        ("参考价", "entry_price"),
        ("原始分", "base_score"),
        ("分数", "algorithm_score"),
        ("买入", "entry_price"),
        ("预警失效", "invalid_price"),
        ("失效", "invalid_price"),
        ("止损", "stop_loss"),
        ("建议新增仓位", "max_position_pct"),
        ("仓位", "max_position_pct"),
    ]
    date_pattern = re.compile(
        r"日期：推荐 ([^|]+?) \| 买入 ([^ ]+) 至 ([^ ]+) \| 预计卖出 ([^ ]+) 至 ([^ ]+) \| 有效 ([^ ]+) 至 ([^ ]+)"
    )
    cycle_date_pattern = re.compile(
        r"日期：预警 ([^|]+?) \| 减仓观察 ([^ ]+) 至 ([^ ]+) \| 风险观察 ([^ ]+) 至 ([^ ]+) \| 有效 ([^ ]+) 至 ([^ ]+)"
    )
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            current_section = re.sub(r"（[\d,]+）$", "", line[3:].strip())
            current_item = None
            continue
        main_match = re.match(r"^- ([0-9]{6}[.](?:SH|SZ|BJ)) (.+?) \| (.+)$", line)
        if main_match:
            symbol = main_match.group(1).strip()
            name = main_match.group(2).strip()
            parts = [part.strip() for part in main_match.group(3).split(" | ")]
            strategy_name = parts[0] if parts else ""
            values: dict[str, float | None] = {}
            for part in parts[1:]:
                for label, key in field_names:
                    if part.startswith(f"{label} "):
                        values[key] = _report_number(part[len(label) + 1:])
                        break
            algorithm_score = values.get("algorithm_score")
            base_score = values.get("base_score") if values.get("base_score") is not None else algorithm_score
            entry_price = values.get("entry_price")
            predicted_sell_price = values.get("predicted_sell_price")
            stop_loss = values.get("stop_loss")
            reward_risk_ratio = None
            if entry_price and predicted_sell_price and stop_loss and entry_price > stop_loss:
                reward_risk_ratio = round((predicted_sell_price - entry_price) / (entry_price - stop_loss), 4)
            asset_type = "etf" if "etf" in strategy_name.lower() or "grid" in strategy_name.lower() or "ETF" in current_section else "stock"
            current_item = {
                "rank": len(items) + 1,
                "symbol": symbol,
                "name": name,
                "asset_type": asset_type,
                "strategy_name": strategy_name,
                "signal_type": _infer_report_signal_type(strategy_name, current_section),
                "base_score": base_score,
                "algorithm_score": algorithm_score,
                "entry_price": entry_price,
                "predicted_sell_price": predicted_sell_price,
                "invalid_price": values.get("invalid_price"),
                "stop_loss": stop_loss,
                "max_position_pct": values.get("max_position_pct") / 100.0 if values.get("max_position_pct") is not None else None,
                "reward_risk_ratio": reward_risk_ratio,
                "data_trade_date": None,
                "daily_volume": None,
                "daily_amount": None,
                "volume_ratio_5": None,
                "volume_ratio_20": None,
                "amount_ratio_5": None,
                "amount_ratio_20": None,
                "turnover_rate": None,
                "volume_strength": None,
                "volume_score": 0.0,
                "volume_state": "暂无量能",
                "buy_start": None,
                "buy_end": None,
                "sell_start": None,
                "sell_end": None,
                "valid_until": None,
                "take_profit_rule": "",
                "reason": "",
                "risk_note": "",
                "ml_used": False,
                "ml_model_label": "",
                "ml_expected_return_pct": None,
                "ml_win_probability": None,
                "ml_expected_upside_pct": None,
                "ml_expected_drawdown_pct": None,
                "ml_confidence": None,
                "ml_return_signal_available": False,
                "ml_probability_signal_available": False,
                "ml_calibrated": False,
                "ml_explanation": "",
                "cycle_used": False,
                "cycle_key": "",
                "cycle_label": "",
                "cycle_signal": "top" if "cycle_" in strategy_name and strategy_name.endswith("_top") else "bottom" if "cycle_" in strategy_name and strategy_name.endswith("_bottom") else "",
                "cycle_model_key": "",
                "cycle_model_label": "",
                "cycle_training_run_id": "",
                "cycle_top_probability": None,
                "cycle_bottom_probability": None,
                "cycle_rule_top_probability": None,
                "cycle_rule_bottom_probability": None,
                "cycle_quality_score": None,
                "cycle_confidence": None,
                "cycle_explanation": "",
                "outcome_status": "pending",
            }
            items.append(current_item)
            continue
        if current_item is None or not line.startswith("  - "):
            continue
        detail = line[4:].strip()
        date_match = date_pattern.search(detail)
        if not date_match:
            date_match = cycle_date_pattern.search(detail)
        if date_match:
            current_item.update({
                "buy_start": date_match.group(2).strip(),
                "buy_end": date_match.group(3).strip(),
                "sell_start": date_match.group(4).strip(),
                "sell_end": date_match.group(5).strip(),
                "valid_until": date_match.group(7).strip(),
            })
        elif detail.startswith("量能："):
            volume_parts = [part.strip() for part in detail[len("量能："):].split(" | ")]
            volume_fields = {
                "数据日": "data_trade_date",
                "成交量": "daily_volume",
                "成交额": "daily_amount",
                "量比5": "volume_ratio_5",
                "量比20": "volume_ratio_20",
                "成交额比5": "amount_ratio_5",
                "成交额比20": "amount_ratio_20",
                "换手率": "turnover_rate",
                "综合强度": "volume_strength",
                "状态": "volume_state",
                "量能分": "volume_score",
            }
            text_fields = {"data_trade_date", "volume_state"}
            for part in volume_parts:
                for label, key in volume_fields.items():
                    prefix = f"{label} "
                    if not part.startswith(prefix):
                        continue
                    raw_value = part[len(prefix):].strip()
                    current_item[key] = raw_value if key in text_fields else _report_number(raw_value)
                    break
        elif detail.startswith("卖出规则："):
            current_item["take_profit_rule"] = detail[len("卖出规则："):].strip()
        elif detail.startswith("机器学习："):
            ml_text = detail[len("机器学习："):].strip()
            current_item["ml_used"] = True
            current_item["ml_explanation"] = ml_text
            current_item["ml_calibrated"] = "已结合历史真实结果校准" in ml_text
            current_item["ml_return_signal_available"] = "收益排序" in ml_text and "收益回归未通过门槛" not in ml_text
            current_item["ml_probability_signal_available"] = "涨跌概率" in ml_text and "方向分类未通过门槛" not in ml_text
            label_match = re.match(r"(.+?)(?:（已验证能力：.*?）)?：", ml_text)
            if label_match:
                current_item["ml_model_label"] = label_match.group(1).strip()
            return_match = re.search(r"净收益\s*([+-]?[\d.]+)%", ml_text)
            probability_match = re.search(r"上涨概率\s*([\d.]+)%", ml_text)
            range_match = re.search(r"预期区间\s*([+-]?[\d.]+)%~([+-]?[\d.]+)%", ml_text)
            confidence_match = re.search(r"置信度\s*([\d.]+)%", ml_text)
            if return_match:
                current_item["ml_expected_return_pct"] = _report_number(return_match.group(1))
            if probability_match:
                current_item["ml_win_probability"] = _report_number(probability_match.group(1), 0.0) / 100.0
            if range_match:
                current_item["ml_expected_drawdown_pct"] = _report_number(range_match.group(1))
                current_item["ml_expected_upside_pct"] = _report_number(range_match.group(2))
            if confidence_match:
                current_item["ml_confidence"] = _report_number(confidence_match.group(1), 0.0) / 100.0
        elif detail.startswith("周期顶底："):
            cycle_text = detail[len("周期顶底："):].strip()
            current_item["cycle_used"] = True
            current_item["cycle_explanation"] = cycle_text
            parts = [part.strip() for part in cycle_text.split(" | ")]
            if parts:
                current_item["cycle_label"] = parts[0]
                current_item["cycle_key"] = "short" if "短" in parts[0] else "long" if "长" in parts[0] else ""
            for part in parts[1:]:
                if part.startswith("标的类型 "):
                    current_item["asset_type"] = "etf" if "ETF" in part else "stock"
                elif part.startswith("顶部概率 "):
                    current_item["cycle_top_probability"] = _report_number(part[len("顶部概率 "):], 0.0) / 100.0
                elif part.startswith("底部概率 "):
                    current_item["cycle_bottom_probability"] = _report_number(part[len("底部概率 "):], 0.0) / 100.0
                elif part.startswith("模型 "):
                    current_item["cycle_model_label"] = part[len("模型 "):].strip()
                elif part.startswith("质量 "):
                    current_item["cycle_quality_score"] = _report_number(part[len("质量 "):], 0.0) / 100.0
                elif part.startswith("置信度 "):
                    current_item["cycle_confidence"] = _report_number(part[len("置信度 "):], 0.0) / 100.0
        elif detail.startswith("理由："):
            current_item["reason"] = detail[len("理由："):].strip()
        elif detail.startswith("风险："):
            current_item["risk_note"] = detail[len("风险："):].strip()

    try:
        report_path = path.resolve().relative_to(selected_root).as_posix()
    except Exception:
        report_path = str(path.resolve())
    return {
        "source_run_id": source_run_id,
        "report_date": report_date,
        "period": period,
        "scope": scope,
        "algorithm_key": algorithm_key,
        "algorithm_label": algorithm_label,
        "algorithm_version": algorithm_version,
        "algorithm_description": algorithm_description,
        "market_regime": market_regime_match.group(1).strip() if market_regime_match else "",
        "market_position": _report_number(market_position_match.group(1), 0.0) / 100.0 if market_position_match else 0.0,
        "market_reason": market_reason_match.group(1).strip() if market_reason_match else "",
        "base_candidate_count": int(str(candidate_match.group(1)).replace(",", "")) if candidate_match else len(items),
        "recommendation_count": len(items),
        "report_path": report_path,
        "items": items,
    }


def _ensure_report_sync_state(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS report_sync_state (
            report_path TEXT PRIMARY KEY,
            source_mtime_ns INTEGER NOT NULL,
            source_size INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            parser_version TEXT NOT NULL,
            run_id TEXT NOT NULL,
            synced_at TEXT NOT NULL,
            suppressed INTEGER NOT NULL DEFAULT 0
        )
    """)


def _ensure_recommendation_volume_columns(conn: sqlite3.Connection) -> None:
    existing = {row[1] for row in conn.execute("PRAGMA table_info(recommendation_items)")}
    for column, sql_type in RECOMMENDATION_VOLUME_COLUMNS.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE recommendation_items ADD COLUMN {column} {sql_type}")


def _insert_report_sync_items(conn: sqlite3.Connection, run_id: str, items: list[dict]) -> None:
    columns = [
        "run_id", "rank", "symbol", "name", "asset_type", "strategy_name", "signal_type",
        "base_score", "algorithm_score", "entry_price", "predicted_sell_price",
        "invalid_price", "stop_loss", "max_position_pct", "reward_risk_ratio",
        "data_trade_date", "daily_volume", "daily_amount", "volume_ratio_5",
        "volume_ratio_20", "amount_ratio_5", "amount_ratio_20", "turnover_rate",
        "volume_strength", "volume_score", "volume_state",
        "buy_start", "buy_end", "sell_start", "sell_end", "valid_until",
        "take_profit_rule", "reason", "risk_note", "ml_used", "ml_model_label",
        "ml_expected_return_pct", "ml_win_probability", "ml_expected_upside_pct",
        "ml_expected_drawdown_pct", "ml_confidence",
        "ml_return_signal_available", "ml_probability_signal_available", "ml_calibrated",
        "ml_explanation", "cycle_used", "cycle_key", "cycle_label", "cycle_signal",
        "cycle_model_key", "cycle_model_label", "cycle_training_run_id",
        "cycle_top_probability", "cycle_bottom_probability",
        "cycle_rule_top_probability", "cycle_rule_bottom_probability",
        "cycle_quality_score", "cycle_confidence", "cycle_explanation", "outcome_status",
    ]
    rows = [
        (
            run_id, item["rank"], item["symbol"], item["name"], item["asset_type"],
            item["strategy_name"], item["signal_type"], item["base_score"],
            item["algorithm_score"], item["entry_price"], item["predicted_sell_price"],
            item["invalid_price"], item["stop_loss"], item["max_position_pct"],
            item["reward_risk_ratio"], item.get("data_trade_date"), item.get("daily_volume"),
            item.get("daily_amount"), item.get("volume_ratio_5"), item.get("volume_ratio_20"),
            item.get("amount_ratio_5"), item.get("amount_ratio_20"), item.get("turnover_rate"),
            item.get("volume_strength"), item.get("volume_score", 0.0), item.get("volume_state", "暂无量能"),
            item["buy_start"], item["buy_end"], item["sell_start"], item["sell_end"], item["valid_until"],
            item["take_profit_rule"], item["reason"], item["risk_note"],
            int(bool(item.get("ml_used"))), item.get("ml_model_label", ""),
            item.get("ml_expected_return_pct"), item.get("ml_win_probability"),
            item.get("ml_expected_upside_pct"), item.get("ml_expected_drawdown_pct"),
            item.get("ml_confidence"), int(bool(item.get("ml_return_signal_available"))),
            int(bool(item.get("ml_probability_signal_available"))), int(bool(item.get("ml_calibrated"))),
            item.get("ml_explanation", ""), int(bool(item.get("cycle_used"))),
            item.get("cycle_key", ""), item.get("cycle_label", ""), item.get("cycle_signal", ""),
            item.get("cycle_model_key", ""), item.get("cycle_model_label", ""),
            item.get("cycle_training_run_id", ""), item.get("cycle_top_probability"),
            item.get("cycle_bottom_probability"), item.get("cycle_rule_top_probability"),
            item.get("cycle_rule_bottom_probability"), item.get("cycle_quality_score"),
            item.get("cycle_confidence"), item.get("cycle_explanation", ""), item["outcome_status"],
        )
        for item in items
    ]
    conn.executemany(
        f"INSERT INTO recommendation_items ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
        rows,
    )


def sync_report_files(db_path: Path | None = None, root: Path | None = None) -> dict:
    with DB_WRITE_LOCK, REPORT_SYNC_LOCK:
        return _sync_report_files(db_path, root)


def _sync_report_files(db_path: Path | None = None, root: Path | None = None) -> dict:
    """按文件修改时间增量同步 Markdown 报告到推荐实验表。"""
    selected_db = db_path or DB_PATH
    selected_root = _report_project_root(db_path, root)
    candidates = _report_sync_candidates(selected_root)
    if not selected_db.exists() or not candidates:
        return {"ok": True, "scanned": len(candidates), "synced": 0, "skipped": len(candidates)}
    synced = skipped = 0
    with open_dashboard_db(selected_db) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if not {"recommendation_runs", "recommendation_items"}.issubset(tables):
            return {"ok": True, "scanned": len(candidates), "synced": 0, "skipped": len(candidates)}
        _ensure_recommendation_volume_columns(conn)
        _ensure_report_sync_state(conn)
        for path, meta in candidates:
            stat = path.stat()
            rel_path = path.resolve().relative_to(selected_root).as_posix()
            state = conn.execute("SELECT * FROM report_sync_state WHERE report_path = ?", (rel_path,)).fetchone()
            state_run_exists = bool(state and conn.execute(
                "SELECT 1 FROM recommendation_runs WHERE run_id = ?", (state["run_id"],)
            ).fetchone())
            if (
                state
                and int(state["source_mtime_ns"]) == int(stat.st_mtime_ns)
                and int(state["source_size"]) == int(stat.st_size)
                and str(state["parser_version"]) == REPORT_SYNC_PARSER_VERSION
            ):
                if int(state["suppressed"] or 0) or state_run_exists:
                    skipped += 1
                    continue
            text = path.read_text(encoding="utf-8")
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            parsed = parse_report_markdown(path, meta["period"], meta["scope"], meta["algorithm"], selected_root)
            synthetic_id = f"sync-{parsed['report_date'].replace('-', '')}-{meta['period']}-{meta['scope']}-{meta['algorithm']}-{content_hash[:10]}"
            run_id = parsed["source_run_id"] or synthetic_id
            existing = conn.execute("SELECT * FROM recommendation_runs WHERE run_id = ?", (run_id,)).fetchone()
            existing_items = int(conn.execute(
                "SELECT COUNT(*) FROM recommendation_items WHERE run_id = ?", (run_id,)
            ).fetchone()[0]) if existing else 0
            refresh_existing = bool(
                existing
                and (
                    (state and str(state["run_id"]) == run_id and str(state["content_hash"]) != content_hash)
                    or (state and str(state["run_id"]) == run_id and str(state["parser_version"]) != REPORT_SYNC_PARSER_VERSION)
                    or (existing_items == 0 and parsed["recommendation_count"] > 0)
                )
            )
            created_at = dt.datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")
            sync_snapshot = json.dumps({"source": "markdown_sync", "content_hash": content_hash}, ensure_ascii=False)
            if existing is None:
                conn.execute("""
                    INSERT INTO recommendation_runs (
                        run_id, created_at, report_date, period, scope, algorithm_key,
                        algorithm_label, algorithm_version, algorithm_description,
                        config_hash, config_snapshot, algorithm_config, market_regime,
                        market_position, market_reason, base_candidate_count,
                        recommendation_count, report_path, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'complete')
                """, (
                    run_id, created_at, parsed["report_date"], parsed["period"], parsed["scope"],
                    parsed["algorithm_key"], parsed["algorithm_label"], parsed["algorithm_version"],
                    parsed["algorithm_description"], content_hash, sync_snapshot, sync_snapshot,
                    parsed["market_regime"], parsed["market_position"], parsed["market_reason"],
                    parsed["base_candidate_count"], parsed["recommendation_count"], parsed["report_path"],
                ))
                _insert_report_sync_items(conn, run_id, parsed["items"])
                synced += 1
            elif refresh_existing:
                conn.execute("DELETE FROM recommendation_items WHERE run_id = ?", (run_id,))
                conn.execute("""
                    UPDATE recommendation_runs SET
                        report_date = ?, period = ?, scope = ?, algorithm_key = ?,
                        algorithm_label = ?, algorithm_version = ?, algorithm_description = ?,
                        base_candidate_count = ?, recommendation_count = ?, report_path = ?, status = 'complete'
                    WHERE run_id = ?
                """, (
                    parsed["report_date"], parsed["period"], parsed["scope"], parsed["algorithm_key"],
                    parsed["algorithm_label"], parsed["algorithm_version"], parsed["algorithm_description"],
                    parsed["base_candidate_count"], parsed["recommendation_count"], parsed["report_path"], run_id,
                ))
                _insert_report_sync_items(conn, run_id, parsed["items"])
                synced += 1
            else:
                skipped += 1
            conn.execute("""
                INSERT INTO report_sync_state (
                    report_path, source_mtime_ns, source_size, content_hash,
                    parser_version, run_id, synced_at, suppressed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(report_path) DO UPDATE SET
                    source_mtime_ns = excluded.source_mtime_ns,
                    source_size = excluded.source_size,
                    content_hash = excluded.content_hash,
                    parser_version = excluded.parser_version,
                    run_id = excluded.run_id,
                    synced_at = excluded.synced_at,
                    suppressed = 0
            """, (
                rel_path, int(stat.st_mtime_ns), int(stat.st_size), content_hash,
                REPORT_SYNC_PARSER_VERSION, run_id, dt.datetime.now().isoformat(timespec="seconds"),
            ))
    return {"ok": True, "scanned": len(candidates), "synced": synced, "skipped": skipped}


def recommendation_history_payload(
    page: int = 1,
    page_size: int = 10,
    db_path: Path | None = None,
    root: Path | None = None,
) -> dict:
    """分页返回推荐算法实验记录，并补充报告文件与回测进度。"""
    safe_page = max(1, int(page))
    safe_page_size = max(1, min(int(page_size), 200))
    selected_db = db_path or DB_PATH
    selected_root = _report_project_root(db_path, root)
    empty = {
        "ok": True,
        "runs": [],
        "summary": [],
        "page": safe_page,
        "page_size": safe_page_size,
        "total": 0,
        "total_pages": 1,
    }
    if not selected_db.exists():
        return empty
    try:
        sync_info = sync_report_files(selected_db, selected_root)
    except Exception as exc:
        sync_info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        with sqlite3.connect(selected_db) as conn:
            conn.row_factory = sqlite3.Row
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if not {"recommendation_runs", "recommendation_items"}.issubset(tables):
                return empty
            total = int(conn.execute("SELECT COUNT(*) FROM recommendation_runs").fetchone()[0])
            total_pages = max(1, (total + safe_page_size - 1) // safe_page_size)
            safe_page = min(safe_page, total_pages)
            offset = (safe_page - 1) * safe_page_size
            runs = [dict(row) for row in conn.execute("""
                SELECT
                    r.run_id, r.created_at, r.report_date, r.period, r.scope,
                    r.algorithm_key, r.algorithm_label, r.algorithm_version,
                    r.config_hash, r.base_candidate_count, r.recommendation_count,
                    r.report_path, r.status,
                    COALESCE(SUM(CASE WHEN i.outcome_status = 'evaluated' THEN 1 ELSE 0 END), 0) AS evaluated_count,
                    COALESCE(SUM(CASE WHEN i.outcome_status = 'open' THEN 1 ELSE 0 END), 0) AS open_count,
                    COALESCE(SUM(CASE WHEN i.outcome_status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_count,
                    COALESCE(SUM(CASE WHEN i.outcome_status = 'not_filled' THEN 1 ELSE 0 END), 0) AS not_filled_count,
                    AVG(CASE WHEN i.outcome_status = 'evaluated' THEN i.return_pct END) AS avg_return_pct,
                    AVG(CASE WHEN i.outcome_status = 'evaluated' AND i.return_pct > 0 THEN 1.0
                             WHEN i.outcome_status = 'evaluated' THEN 0.0 END) AS win_rate
                FROM recommendation_runs r
                LEFT JOIN recommendation_items i ON i.run_id = r.run_id
                GROUP BY r.run_id
                ORDER BY r.created_at DESC, r.run_id DESC
                LIMIT ? OFFSET ?
            """, (safe_page_size, offset)).fetchall()]
            summary = [dict(row) for row in conn.execute("""
                WITH item_metrics AS (
                    SELECT
                        run_id,
                        SUM(CASE WHEN outcome_status = 'evaluated' THEN 1 ELSE 0 END) AS evaluated_count,
                        SUM(CASE WHEN outcome_status = 'evaluated' THEN return_pct ELSE 0 END) AS return_sum,
                        SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct > 0 THEN 1 ELSE 0 END) AS win_count
                    FROM recommendation_items
                    GROUP BY run_id
                )
                SELECT
                    r.algorithm_key, r.algorithm_label,
                    COUNT(*) AS run_count,
                    SUM(r.recommendation_count) AS recommendation_count,
                    COALESCE(SUM(m.evaluated_count), 0) AS evaluated_count,
                    CASE WHEN COALESCE(SUM(m.evaluated_count), 0) > 0
                         THEN SUM(m.return_sum) / SUM(m.evaluated_count) END AS avg_return_pct,
                    CASE WHEN COALESCE(SUM(m.evaluated_count), 0) > 0
                         THEN 1.0 * SUM(m.win_count) / SUM(m.evaluated_count) END AS win_rate
                FROM recommendation_runs r
                LEFT JOIN item_metrics m ON m.run_id = r.run_id
                GROUP BY r.algorithm_key, r.algorithm_label
                ORDER BY run_count DESC, r.algorithm_key
            """).fetchall()]
        for row in runs:
            row["config_hash_short"] = str(row.get("config_hash", ""))[:12]
            row["avg_return_pct"] = round(float(row["avg_return_pct"]), 4) if row.get("avg_return_pct") is not None else None
            row["win_rate"] = round(float(row["win_rate"]) * 100, 2) if row.get("win_rate") is not None else None
            evaluated_count = int(row.get("evaluated_count") or 0)
            open_count = int(row.get("open_count") or 0)
            row["backtest_status"] = "已回测" if evaluated_count else "持仓中" if open_count else "待回测"
            report = resolve_markdown_path(str(row.get("report_path") or ""), root=selected_root)
            row["report_exists"] = report is not None
            row["report_name"] = report.name if report is not None else ""
        for row in summary:
            row["win_rate"] = round(float(row["win_rate"]) * 100, 2) if row.get("win_rate") is not None else None
            row["avg_return_pct"] = round(float(row["avg_return_pct"]), 4) if row.get("avg_return_pct") is not None else None
        return {
            "ok": True,
            "runs": runs,
            "summary": summary,
            "page": safe_page,
            "page_size": safe_page_size,
            "total": total,
            "total_pages": total_pages,
            "report_sync": sync_info,
        }
    except sqlite3.Error as exc:
        return {**empty, "ok": False, "error": f"SQLite: {exc}"}


def recommendation_run_report_payload(
    run_id: str,
    db_path: Path | None = None,
    root: Path | None = None,
) -> dict:
    """安全读取某次算法实验保存的 Markdown 报告。"""
    selected_db = db_path or DB_PATH
    selected_root = _report_project_root(db_path, root)
    safe_run_id = str(run_id or "").strip()
    if not safe_run_id:
        return {"ok": False, "error": "缺少实验记录编号", "status": 400}
    if not selected_db.exists():
        return {"ok": False, "error": "实验记录数据库不存在", "status": 404}
    try:
        with sqlite3.connect(selected_db) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("""
                SELECT run_id, created_at, period, scope, algorithm_label,
                       algorithm_key, report_path
                FROM recommendation_runs
                WHERE run_id = ?
            """, (safe_run_id,)).fetchone()
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"SQLite: {exc}", "status": 500}
    if row is None:
        return {"ok": False, "error": "实验记录不存在或已删除", "status": 404}
    result = dict(row)
    report = resolve_markdown_path(str(result.get("report_path") or ""), root=selected_root)
    if report is None:
        return {"ok": False, "error": "报告文件不存在或路径不安全", "status": 404}
    return {
        "ok": True,
        "run": result,
        "report_path": report.relative_to(selected_root.resolve()).as_posix(),
        "html": markdown_to_html(report.read_text(encoding="utf-8")),
    }


def _db_placeholders(values: list[str]) -> str:
    return ",".join("?" for _ in values)


def _delete_file_inside_root(relative_path: str, root: Path, suffix: str | None = None) -> bool:
    path = resolve_markdown_path(relative_path, root=root) if (suffix or "").lower() == ".md" else None
    if path is None and suffix is None:
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root.resolve())
        except Exception:
            return False
        path = candidate
    if path is None or not path.exists() or not path.is_file():
        return False
    path.unlink()
    return True


def delete_recommendation_runs(
    run_ids: list[str] | None = None,
    *,
    delete_all: bool = False,
    delete_report_files: bool = True,
    db_path: Path | None = None,
    root: Path | None = None,
) -> dict:
    """删除推荐实验、明细、预测日志，并按需删除对应 Markdown 报告文件。"""
    selected_db = db_path or DB_PATH
    selected_root = _report_project_root(db_path, root)
    safe_run_ids = [str(item or "").strip() for item in (run_ids or []) if str(item or "").strip()]
    if not delete_all and not safe_run_ids:
        return {"ok": False, "error": "缺少实验记录编号", "status": 400}
    if not selected_db.exists():
        return {"ok": False, "error": "实验记录数据库不存在", "status": 404}
    try:
        with sqlite3.connect(selected_db) as conn:
            conn.row_factory = sqlite3.Row
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "recommendation_runs" not in tables:
                return {"ok": False, "error": "实验记录不存在或已删除", "status": 404}
            if delete_all:
                rows = [dict(row) for row in conn.execute(
                    "SELECT run_id, report_path FROM recommendation_runs"
                ).fetchall()]
            else:
                placeholders = _db_placeholders(safe_run_ids)
                rows = [dict(row) for row in conn.execute(
                    f"SELECT run_id, report_path FROM recommendation_runs WHERE run_id IN ({placeholders})",
                    safe_run_ids,
                ).fetchall()]
            if not rows:
                return {"ok": False, "error": "实验记录不存在或已删除", "status": 404}
            ids = [str(row["run_id"]) for row in rows]
            placeholders = _db_placeholders(ids)
            item_count = int(conn.execute(
                f"SELECT COUNT(*) FROM recommendation_items WHERE run_id IN ({placeholders})",
                ids,
            ).fetchone()[0]) if "recommendation_items" in tables else 0
            if "report_sync_state" in tables:
                conn.execute(f"UPDATE report_sync_state SET suppressed = 1 WHERE run_id IN ({placeholders})", ids)
            if "ml_prediction_log" in tables:
                conn.execute(f"DELETE FROM ml_prediction_log WHERE recommendation_run_id IN ({placeholders})", ids)
            if "ml_shadow_predictions" in tables:
                conn.execute(f"DELETE FROM ml_shadow_predictions WHERE recommendation_run_id IN ({placeholders})", ids)
            if "recommendation_items" in tables:
                conn.execute(f"DELETE FROM recommendation_items WHERE run_id IN ({placeholders})", ids)
            conn.execute(f"DELETE FROM recommendation_runs WHERE run_id IN ({placeholders})", ids)

            deleted_files = 0
            skipped_files = 0
            report_paths = sorted({str(row.get("report_path") or "") for row in rows if row.get("report_path")})
            if delete_report_files:
                for rel_path in report_paths:
                    still_referenced = conn.execute(
                        "SELECT 1 FROM recommendation_runs WHERE report_path = ? LIMIT 1",
                        (rel_path,),
                    ).fetchone()
                    if still_referenced:
                        skipped_files += 1
                        continue
                    if _delete_file_inside_root(rel_path, selected_root, suffix=".md"):
                        deleted_files += 1
                        if "report_sync_state" in tables:
                            conn.execute("DELETE FROM report_sync_state WHERE report_path = ?", (rel_path,))
                    else:
                        skipped_files += 1
        return {
            "ok": True,
            "run_id": ids[0] if len(ids) == 1 else "",
            "run_ids": ids,
            "deleted_runs": len(ids),
            "deleted_items": item_count,
            "report_path": str(rows[0].get("report_path") or "") if len(rows) == 1 else "",
            "report_file_deleted": deleted_files > 0 if len(rows) == 1 else False,
            "deleted_report_files": deleted_files,
            "skipped_report_files": skipped_files,
        }
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"SQLite: {exc}", "status": 500}


def delete_recommendation_run(
    run_id: str,
    db_path: Path | None = None,
    root: Path | None = None,
    delete_report_file: bool = True,
) -> dict:
    return delete_recommendation_runs(
        [run_id],
        delete_report_files=delete_report_file,
        db_path=db_path,
        root=root,
    )


def delete_markdown_doc(raw_path: str, root: Path | None = None, db_path: Path | None = None) -> dict:
    selected_root = Path(root or ROOT).resolve()
    selected_db = db_path or DB_PATH
    md_path = resolve_markdown_path(str(raw_path or ""), root=selected_root)
    if md_path is None:
        return {"ok": False, "error": "invalid markdown path", "status": 400}
    rel_path = md_path.relative_to(selected_root).as_posix()
    linked_runs_deleted = 0
    linked_items_deleted = 0
    parts = rel_path.split("/")
    if len(parts) >= 3 and parts[0] == "data" and parts[1] == "historical_experiments":
        deleted_record = delete_historical_experiments([parts[2]], root=selected_root)
        return {
            "ok": bool(deleted_record.get("ok")),
            "path": rel_path,
            "deleted": bool(deleted_record.get("deleted_experiments")),
            "linked_runs_deleted": 0,
            "linked_items_deleted": 0,
            "deleted_record": deleted_record,
        }
    if len(parts) >= 3 and parts[0] == "data" and parts[1] in {"ml_models", "cycle_models"}:
        kind = "ml" if parts[1] == "ml_models" else "cycle"
        deleted_record = delete_training_runs(kind, [parts[2]], db_path=selected_db, root=selected_root)
        return {
            "ok": bool(deleted_record.get("ok")),
            "path": rel_path,
            "deleted": bool(deleted_record.get("deleted_dirs")),
            "linked_runs_deleted": 0,
            "linked_items_deleted": 0,
            "deleted_record": deleted_record,
        }
    if rel_path.startswith("data/reports/") and selected_db.exists():
        try:
            with sqlite3.connect(selected_db) as conn:
                conn.row_factory = sqlite3.Row
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "recommendation_runs" in tables:
                    linked_ids = [
                        str(row[0]) for row in conn.execute(
                            "SELECT run_id FROM recommendation_runs WHERE report_path = ?",
                            (rel_path,),
                        ).fetchall()
                    ]
            if linked_ids:
                linked = delete_recommendation_runs(
                    linked_ids,
                    delete_report_files=False,
                    db_path=selected_db,
                    root=selected_root,
                )
                linked_runs_deleted = int(linked.get("deleted_runs") or 0)
                linked_items_deleted = int(linked.get("deleted_items") or 0)
            with sqlite3.connect(selected_db) as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "report_sync_state" in tables:
                    conn.execute("DELETE FROM report_sync_state WHERE report_path = ?", (rel_path,))
        except sqlite3.Error as exc:
            return {"ok": False, "error": f"SQLite: {exc}", "status": 500}
    deleted = _delete_file_inside_root(rel_path, selected_root, suffix=".md")
    return {
        "ok": True,
        "path": rel_path,
        "deleted": deleted,
        "linked_runs_deleted": linked_runs_deleted,
        "linked_items_deleted": linked_items_deleted,
    }


def delete_markdown_docs_by_category(category: str = "all", root: Path | None = None, db_path: Path | None = None) -> dict:
    selected_root = Path(root or ROOT).resolve()
    safe_category = str(category or "all").strip().lower()
    allowed = {key for key, _ in MARKDOWN_CATEGORIES}
    if safe_category not in allowed:
        return {"ok": False, "error": "unknown markdown category", "status": 400}
    docs = list_markdown_docs(selected_root)
    targets = [doc for doc in docs if safe_category == "all" or doc.get("category") == safe_category]
    deleted = linked_runs = linked_items = 0
    errors = []
    for doc in targets:
        result = delete_markdown_doc(str(doc.get("path") or ""), root=selected_root, db_path=db_path)
        if result.get("ok"):
            deleted += 1 if result.get("deleted") else 0
            linked_runs += int(result.get("linked_runs_deleted") or 0)
            linked_items += int(result.get("linked_items_deleted") or 0)
        else:
            errors.append({"path": doc.get("path"), "error": result.get("error")})
    return {
        "ok": not errors,
        "category": safe_category,
        "deleted_files": deleted,
        "linked_runs_deleted": linked_runs,
        "linked_items_deleted": linked_items,
        "errors": errors,
        "status": 500 if errors else 200,
    }


def _safe_training_run_id(kind: str, training_run_id: str) -> str:
    value = str(training_run_id or "").strip()
    prefix = "ml" if kind == "ml" else "cycle"
    if value and re.fullmatch(rf"{prefix}_[0-9T]+_[a-f0-9]{{8}}", value):
        return value
    return ""


def _delete_manifest_if_references(path: Path, deleted_ids: set[str], kind: str) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    changed = False
    if str(payload.get("training_run_id") or "") in deleted_ids:
        path.unlink()
        return True
    deployment = payload.get("deployment") if isinstance(payload.get("deployment"), dict) else {}
    if str(deployment.get("challenger_training_run_id") or "") in deleted_ids:
        path.unlink()
        return True
    if kind == "cycle":
        cycles = dict(payload.get("cycles") or {})
        kept = {
            key: value for key, value in cycles.items()
            if str((value or {}).get("source_training_run_id") or "") not in deleted_ids
        }
        if len(kept) != len(cycles):
            changed = True
            payload["cycles"] = kept
            if not kept:
                path.unlink()
                return True
    if changed:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return changed


def delete_training_runs(
    kind: str,
    run_ids: list[str] | None = None,
    *,
    delete_all: bool = False,
    db_path: Path | None = None,
    root: Path | None = None,
) -> dict:
    if kind not in {"ml", "cycle"}:
        return {"ok": False, "error": "unknown training kind", "status": 400}
    table = "ml_training_runs" if kind == "ml" else "cycle_training_runs"
    registry = "ml_model_registry" if kind == "ml" else "cycle_model_registry"
    selected_root = Path(root or ROOT).resolve()
    selected_db = Path(db_path or DB_PATH).resolve()
    base = selected_root / "data" / ("ml_models" if kind == "ml" else "cycle_models")
    selected_ids = [_safe_training_run_id(kind, value) for value in (run_ids or [])]
    selected_ids = [value for value in selected_ids if value]
    if not delete_all and not selected_ids:
        return {"ok": False, "error": "缺少训练记录编号", "status": 400}
    if not selected_db.exists():
        if delete_all:
            rows = [{"training_run_id": path.name, "output_dir": path.relative_to(selected_root).as_posix()} for path in base.glob(f"{kind}_*") if path.is_dir()] if base.exists() else []
        else:
            rows = [
                {"training_run_id": value, "output_dir": (base / value).relative_to(selected_root).as_posix()}
                for value in selected_ids
                if (base / value).is_dir()
            ]
        deleted_dirs = 0
        for row in rows:
            folder = (selected_root / str(row["output_dir"])).resolve()
            try:
                folder.relative_to(selected_root)
            except ValueError:
                continue
            shutil.rmtree(folder)
            deleted_dirs += 1
        manifests_changed = 0
        for name in ["active_manifest.json", "challenger_manifest.json"]:
            if _delete_manifest_if_references(base / name, {str(row["training_run_id"]) for row in rows}, kind):
                manifests_changed += 1
        return {"ok": True, "deleted_runs": len(rows), "deleted_dirs": deleted_dirs, "manifest_updates": manifests_changed, "run_ids": [str(row["training_run_id"]) for row in rows]}
    try:
        with sqlite3.connect(selected_db) as conn:
            conn.row_factory = sqlite3.Row
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            rows: list[dict] = []
            if table in tables:
                if delete_all:
                    rows = [dict(row) for row in conn.execute(f"SELECT training_run_id, output_dir FROM {table}").fetchall()]
                else:
                    placeholders = _db_placeholders(selected_ids)
                    rows = [dict(row) for row in conn.execute(
                        f"SELECT training_run_id, output_dir FROM {table} WHERE training_run_id IN ({placeholders})",
                        selected_ids,
                    ).fetchall()]
            elif delete_all and base.exists():
                rows = [{"training_run_id": path.name, "output_dir": path.relative_to(selected_root).as_posix()} for path in base.glob(f"{kind}_*") if path.is_dir()]
            if not rows:
                return {"ok": False, "error": "训练记录不存在或已删除", "status": 404}
            ids = [str(row["training_run_id"]) for row in rows]
            placeholders = _db_placeholders(ids)
            if registry in tables:
                conn.execute(f"DELETE FROM {registry} WHERE training_run_id IN ({placeholders})", ids)
            if table in tables:
                conn.execute(f"DELETE FROM {table} WHERE training_run_id IN ({placeholders})", ids)
        deleted_dirs = 0
        for row in rows:
            output_dir = str(row.get("output_dir") or "")
            folder = (selected_root / output_dir).resolve() if output_dir else base / str(row["training_run_id"])
            try:
                folder.relative_to(selected_root.resolve())
            except ValueError:
                continue
            if folder.exists() and folder.is_dir():
                shutil.rmtree(folder)
                deleted_dirs += 1
        manifests_changed = 0
        for name in ["active_manifest.json", "challenger_manifest.json"]:
            if _delete_manifest_if_references(base / name, set(ids), kind):
                manifests_changed += 1
        return {"ok": True, "deleted_runs": len(ids), "deleted_dirs": deleted_dirs, "manifest_updates": manifests_changed, "run_ids": ids}
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"SQLite: {exc}", "status": 500}


def delete_historical_experiments(experiment_ids: list[str] | None = None, *, delete_all: bool = False, root: Path | None = None) -> dict:
    selected_root = Path(root or ROOT).resolve()
    base = selected_root / "data" / "historical_experiments"
    safe_ids = []
    for item in experiment_ids or []:
        value = str(item or "").strip()
        if value and not any(part in value for part in ["/", "\\", ".."]):
            safe_ids.append(value)
    if not delete_all and not safe_ids:
        return {"ok": False, "error": "缺少历史盲测编号", "status": 400}
    if delete_all:
        targets = [path for path in base.iterdir() if path.is_dir()] if base.exists() else []
    else:
        targets = [(base / value).resolve() for value in safe_ids]
    deleted = 0
    missing = 0
    for path in targets:
        try:
            path.relative_to(base.resolve())
        except Exception:
            continue
        if path.exists() and path.is_dir():
            shutil.rmtree(path)
            deleted += 1
        else:
            missing += 1
    return {"ok": True, "deleted_experiments": deleted, "missing": missing}


def report_data_payload(
    period: str,
    scope: str,
    algorithm: str,
    db_path: Path | None = None,
    run_id: str = "",
    root: Path | None = None,
    sync_reports: bool = True,
) -> dict:
    """返回指定报告组合或实验编号的结构化推荐，供统一报告查看器使用。"""
    selected_db = db_path or DB_PATH
    selected_root = _report_project_root(db_path, root)
    safe_run_id = str(run_id or "").strip()
    empty = {
        "ok": True,
        "run": None,
        "items": [],
        "available": [],
        "labels": {
            "periods": REPORT_PERIOD_LABELS,
            "scopes": REPORT_SCOPE_LABELS,
            "assets": ASSET_TYPE_LABELS,
            "strategies": STRATEGY_LABELS,
            "signals": SIGNAL_TYPE_LABELS,
            "outcomes": OUTCOME_LABELS,
        },
    }
    if not selected_db.exists():
        return empty
    sync_info = {"ok": True, "scanned": 0, "synced": 0, "skipped": 0}
    if sync_reports:
        try:
            sync_info = sync_report_files(selected_db, selected_root)
        except Exception as exc:
            sync_info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    with sqlite3.connect(selected_db) as conn:
        conn.row_factory = sqlite3.Row
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not {"recommendation_runs", "recommendation_items"}.issubset(tables):
            return empty

        available = [dict(row) for row in conn.execute("""
            WITH latest_runs AS (
                SELECT r.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY period, scope, algorithm_key
                           ORDER BY created_at DESC, run_id DESC
                       ) AS latest_rank
                FROM recommendation_runs r
                WHERE status = 'complete'
            )
            SELECT run_id, period, scope, algorithm_key, algorithm_label,
                   algorithm_version, report_date, created_at,
                   recommendation_count, report_path
            FROM latest_runs
            WHERE latest_rank = 1
            ORDER BY period, scope, algorithm_key
        """).fetchall()]

        if safe_run_id:
            run_row = conn.execute("""
                SELECT * FROM recommendation_runs
                WHERE run_id = ? AND status = 'complete'
                LIMIT 1
            """, (safe_run_id,)).fetchone()
        else:
            run_row = conn.execute("""
                SELECT *
                FROM recommendation_runs
                WHERE period = ? AND scope = ? AND algorithm_key = ? AND status = 'complete'
                ORDER BY created_at DESC, run_id DESC
                LIMIT 1
            """, (period, scope, algorithm)).fetchone()
        if run_row is None:
            return {**empty, "available": available, "report_sync": sync_info}

        run = dict(run_row)
        run["period_label"] = REPORT_PERIOD_LABELS.get(str(run.get("period")), str(run.get("period") or ""))
        run["scope_label"] = REPORT_SCOPE_LABELS.get(str(run.get("scope")), str(run.get("scope") or ""))
        item_rows = [dict(row) for row in conn.execute("""
            SELECT *
            FROM recommendation_items
            WHERE run_id = ?
            ORDER BY rank
        """, (run["run_id"],)).fetchall()]

    items = []
    for row in item_rows:
        asset_type = str(row.get("asset_type") or "")
        strategy_name = str(row.get("strategy_name") or "")
        outcome_status = str(row.get("outcome_status") or "pending")
        row["asset_type_label"] = ASSET_TYPE_LABELS.get(asset_type, asset_type or "未分类")
        row["strategy_label"] = STRATEGY_LABELS.get(strategy_name, strategy_name or "未分类")
        signal_type = str(row.get("signal_type") or "")
        row["signal_type_label"] = SIGNAL_TYPE_LABELS.get(signal_type, signal_type or "未分类")
        row["outcome_label"] = OUTCOME_LABELS.get(outcome_status, outcome_status)
        row["volume_state"] = str(row.get("volume_state") or "暂无量能")
        row["ml_used"] = bool(row.get("ml_used"))
        row["ml_calibrated"] = bool(row.get("ml_calibrated"))
        row["cycle_used"] = bool(row.get("cycle_used"))
        if not row["ml_used"]:
            row["ml_model_label"] = "规则回退"
        if row["cycle_used"] and not row.get("cycle_model_label"):
            row["cycle_model_label"] = "周期规则回退"
        row["display_return_pct"] = (
            row.get("return_pct")
            if outcome_status == "evaluated"
            else row.get("unrealized_return_pct") if outcome_status == "open" else None
        )
        items.append(row)

    return {
        **empty,
        "run": run,
        "items": items,
        "available": available,
        "report_sync": sync_info,
    }


def table_or_fallback(tables: dict, table: str, fallback) -> int:
    if table in tables:
        try:
            return int(tables.get(table) or 0)
        except Exception:
            return 0
    return int(fallback())


def report_info(
    kind: str,
    scope: str = "all",
    algorithm: str = DEFAULT_RECOMMENDATION_ALGORITHM,
) -> dict:
    scope_key = normalize_scope(scope)
    algorithm_key = _normalize_algorithm_key(algorithm)
    path = latest_report(kind, scope_key, algorithm_key)
    if path is None:
        return {
            "exists": False,
            "scope": scope_key,
            "scope_label": REPORT_SCOPE_LABELS.get(scope_key, scope_key),
            "algorithm": algorithm_key,
            "path": "",
            "updated_at": "",
            "size": 0,
        }
    stat = path.stat()
    return {
        "exists": True,
        "scope": scope_key,
        "scope_label": REPORT_SCOPE_LABELS.get(scope_key, scope_key),
        "algorithm": algorithm_key,
        "path": path.relative_to(ROOT).as_posix(),
        "updated_at": pd.Timestamp.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "size": stat.st_size,
    }


def report_scope_info() -> dict[str, dict[str, dict]]:
    """返回每种报告在四个范围下的文件状态。

    ``/api/status`` 保留旧的 ``reports[kind]`` 结构，同时通过这个附加字段
    暴露四个范围，前端可以切换查看而不会丢失其它范围的报告。
    """
    return {
        kind: {scope: report_info(kind, scope, DEFAULT_RECOMMENDATION_ALGORITHM) for scope in REPORT_SCOPES}
        for kind in ["daily", "weekly", "monthly"]
    }


def data_overview(stocks: list[dict], etfs: list[dict], database: dict) -> list[dict]:
    tables = database.get("tables", {}) if isinstance(database, dict) else {}
    cfg = load_config()
    stock_source = display_project_path(_configured_pool_path(ROOT, cfg, "stock_pool_file", "lists/stocks.csv"))
    etf_source = display_project_path(_configured_pool_path(ROOT, cfg, "etf_pool_file", "lists/etfs.csv"))
    return [
        {"key": "stock_list", "label": "个股名单", "value": len(stocks), "unit": "只", "source": stock_source},
        {"key": "etf_list", "label": "ETF名单", "value": len(etfs), "unit": "只", "source": etf_source},
        {"key": "stock_spot", "label": "个股实时行情", "value": table_or_fallback(tables, "stock_spot", lambda: count_csv_rows(ROOT / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv")), "unit": "行", "source": "stock_spot"},
        {"key": "etf_spot", "label": "ETF实时行情", "value": table_or_fallback(tables, "etf_spot", lambda: count_csv_rows(ROOT / "data" / "cache" / "spot" / "fund_etf_spot_em.csv")), "unit": "行", "source": "etf_spot"},
        {"key": "stock_hist", "label": "个股历史日线入库", "value": table_or_fallback(tables, "stock_hist", lambda: count_folder_csv_rows(ROOT / "data" / "cache" / "stock_hist")), "unit": "行", "source": "stock_hist"},
        {"key": "etf_hist", "label": "ETF历史日线入库", "value": table_or_fallback(tables, "etf_hist", lambda: count_folder_csv_rows(ROOT / "data" / "cache" / "etf_hist")), "unit": "行", "source": "etf_hist"},
        {"key": "lhb", "label": "龙虎榜", "value": table_or_fallback(tables, "lhb", lambda: count_csv_rows(ROOT / "data" / "cache" / "lhb" / "stock_lhb_detail_em.csv")), "unit": "行", "source": "lhb"},
        {"key": "margin", "label": "融资融券", "value": table_or_fallback(tables, "margin", lambda: count_csv_rows(ROOT / "data" / "cache" / "margin" / "stock_margin_detail_sse.csv")), "unit": "行", "source": "margin"},
        {"key": "announcements", "label": "公告", "value": table_or_fallback(tables, "announcements", lambda: count_csv_rows(ROOT / "data" / "cache" / "announcements" / "stock_notice_report.csv")), "unit": "行", "source": "announcements"},
        {"key": "northbound", "label": "北向资金", "value": table_or_fallback(tables, "northbound", lambda: count_csv_rows(ROOT / "data" / "cache" / "northbound" / "stock_hsgt_hist_em.csv")), "unit": "行", "source": "northbound"},
    ]


def money_text(value) -> str:
    try:
        amount = float(value)
    except Exception:
        return "-"
    if amount >= 1e12:
        return f"{amount / 1e12:.2f}万亿"
    if amount >= 1e8:
        return f"{amount / 1e8:.0f}亿"
    return f"{amount:.0f}"


def vnpy_status() -> dict:
    status = {"installed": False, "version": "", "database": "", "core_ok": False, "gateways": []}
    try:
        import vnpy
        from vnpy.event import EventEngine
        from vnpy.trader.engine import MainEngine
        from vnpy.trader.setting import SETTINGS
        status["installed"] = True
        status["version"] = getattr(vnpy, "__version__", "")
        status["database"] = SETTINGS.get("database.name", "")
        event_engine = EventEngine()
        main_engine = MainEngine(event_engine)
        main_engine.close()
        status["core_ok"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        return status

    for module_name, class_name, name, note in GATEWAY_CANDIDATES:
        item = {"module": module_name, "class": class_name, "name": name, "installed": False, "registered": False, "note": note, "error": ""}
        item["installed"] = util.find_spec(module_name) is not None
        if item["installed"]:
            try:
                from vnpy.event import EventEngine
                from vnpy.trader.engine import MainEngine
                module = import_module(module_name)
                gateway_class = getattr(module, class_name)
                main_engine = MainEngine(EventEngine())
                main_engine.add_gateway(gateway_class)
                item["registered"] = name in main_engine.get_all_gateway_names()
                main_engine.close()
            except Exception as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"
        status["gateways"].append(item)
    return status


def latest_report(
    kind: str,
    scope: str = "all",
    algorithm: str = DEFAULT_RECOMMENDATION_ALGORITHM,
) -> Path | None:
    """返回指定报告类型/范围的最新文件。

    新文件带 ``_<scope>`` 后缀；为兼容旧版本，``all`` 范围在没有新文件时
    还会读取旧的无后缀文件。不同范围绝不会互相回退或覆盖。
    """
    folder = ROOT / "data" / "reports" / kind
    if not folder.exists():
        return None
    scope_key = normalize_scope(scope)
    algorithm_key = _normalize_algorithm_key(algorithm)
    suffix = (
        f"_{scope_key}.md"
        if algorithm_key == DEFAULT_RECOMMENDATION_ALGORITHM
        else f"_{scope_key}_{algorithm_key}.md"
    )
    files = [
        path for path in folder.glob("*.md")
        if path.name.endswith(suffix)
    ]
    if not files and scope_key == "all" and algorithm_key == DEFAULT_RECOMMENDATION_ALGORITHM:
        # 旧版本的报告文件名没有范围后缀，只能安全地作为“全部”回退。
        files = [
            path for path in folder.glob("*.md")
            if re.search(r"_(all|sh|cyb|kcb)(?:_[a-z0-9_]+)?[.]md$", path.name) is None
        ]
    files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def resolve_markdown_path(
    raw_path: str,
    must_exist: bool = True,
    root: Path | None = None,
) -> Path | None:
    if not raw_path:
        return None
    selected_root = (root or ROOT).resolve()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = selected_root / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(selected_root)
    except Exception:
        return None
    if resolved.suffix.lower() != ".md":
        return None
    if any(part in MARKDOWN_IGNORE_PARTS for part in resolved.parts):
        return None
    if must_exist and not resolved.exists():
        return None
    return resolved


def classify_markdown_doc(relative_path: str) -> dict:
    path = str(relative_path or "").replace("\\", "/")
    lowered = path.lower()
    name = Path(path).name
    tags: list[str] = []
    if lowered.startswith("data/reports/daily/"):
        category, label = "daily", "日报"
    elif lowered.startswith("data/reports/weekly/"):
        category, label = "weekly", "周报"
    elif lowered.startswith("data/reports/monthly/"):
        category, label = "monthly", "月报"
    elif "训练报告" in name or lowered.startswith(("data/ml_models/", "data/cycle_models/")):
        category, label = "training", "训练报告"
        if "周期顶底" in name or "/cycle_models/" in lowered:
            tags.append("周期顶底训练")
        elif "机器学习" in name or "/ml_models/" in lowered:
            tags.append("机器学习训练")
    elif "盲测" in name or lowered.startswith(("data/historical_experiments/", "data/model_research/")):
        category, label = "historical", "历史盲测报告"
    elif lowered == "data/history_update_summary.md" or any(
        token in name for token in ["数据", "信号", "行情", "历史更新", "名单明细"]
    ):
        category, label = "data_signal", "数据信号报告"
    elif lowered == "readme.md" or lowered.startswith("docs/") or "说明" in name:
        category, label = "guide", "说明文档"
    else:
        category, label = "other", "其他"
    if label not in tags:
        tags.insert(0, label)
    return {"category": category, "category_label": label, "tags": tags}


def markdown_category_catalog(files: list[dict]) -> list[dict]:
    counts = {key: 0 for key, _ in MARKDOWN_CATEGORIES}
    counts["all"] = len(files)
    for item in files:
        category = str(item.get("category") or "other")
        counts[category] = counts.get(category, 0) + 1
    return [
        {"key": key, "label": label, "count": counts.get(key, 0)}
        for key, label in MARKDOWN_CATEGORIES
    ]


def list_markdown_docs(root: Path | None = None) -> list[dict]:
    selected_root = Path(root or ROOT).resolve()
    docs = []
    for path in selected_root.rglob("*.md"):
        if any(part in MARKDOWN_IGNORE_PARTS for part in path.parts):
            continue
        if not path.is_file():
            continue
        stat = path.stat()
        relative_path = path.relative_to(selected_root).as_posix()
        docs.append({
            "path": relative_path,
            "name": path.name,
            "size": stat.st_size,
            "updated_at": pd.Timestamp.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            **classify_markdown_doc(relative_path),
        })
    order = {key: index for index, (key, _) in enumerate(MARKDOWN_CATEGORIES)}
    return sorted(docs, key=lambda item: (order.get(item["category"], 999), item["path"].lower()))


def markdown_to_html(text: str) -> str:
    rendered = []
    in_list = False
    source_lines = text.splitlines()

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            rendered.append("</ul>")
            in_list = False

    def table_cells(line: str) -> list[str]:
        value = line.strip()
        if value.startswith("|"):
            value = value[1:]
        if value.endswith("|"):
            value = value[:-1]
        return [cell.strip() for cell in value.split("|")]

    def is_table_separator(line: str) -> bool:
        cells = table_cells(line)
        return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)

    index = 0
    while index < len(source_lines):
        line = source_lines[index].rstrip()
        next_line = source_lines[index + 1].rstrip() if index + 1 < len(source_lines) else ""

        if "|" in line and "|" in next_line and is_table_separator(next_line):
            close_list()
            headers = table_cells(line)
            alignments = []
            for marker in table_cells(next_line):
                marker = marker.replace(" ", "")
                if marker.startswith(":") and marker.endswith(":"):
                    alignments.append("center")
                elif marker.endswith(":"):
                    alignments.append("right")
                else:
                    alignments.append("left")
            rendered.append("<div class='table-wrap'><table><thead><tr>")
            for column, header in enumerate(headers):
                align = alignments[column] if column < len(alignments) else "left"
                rendered.append(f"<th style='text-align:{align}'>{html.escape(header)}</th>")
            rendered.append("</tr></thead><tbody>")
            index += 2
            while index < len(source_lines):
                row_line = source_lines[index].rstrip()
                if "|" not in row_line or not row_line.strip():
                    break
                rendered.append("<tr>")
                for column, cell in enumerate(table_cells(row_line)):
                    align = alignments[column] if column < len(alignments) else "left"
                    rendered.append(f"<td style='text-align:{align}'>{html.escape(cell)}</td>")
                rendered.append("</tr>")
                index += 1
            rendered.append("</tbody></table></div>")
            continue

        if line.startswith("# "):
            close_list()
            rendered.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            close_list()
            rendered.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            close_list()
            rendered.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("- "):
            if not in_list:
                rendered.append("<ul>")
                in_list = True
            rendered.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.startswith("  - "):
            if not in_list:
                rendered.append("<ul>")
                in_list = True
            rendered.append(f"<li class='sub'>{html.escape(line[4:])}</li>")
        elif line:
            close_list()
            rendered.append(f"<p>{html.escape(line)}</p>")
        else:
            close_list()
        index += 1
    close_list()
    body = "\n".join(rendered)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
body {{ margin:0; padding:18px 22px; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; color:#1f2937; background:#fff; }}
h1 {{ font-size:22px; margin:0 0 12px; }} h2 {{ font-size:16px; margin:22px 0 8px; border-top:1px solid #e5e7eb; padding-top:14px; }} h3 {{ font-size:15px; margin:16px 0 8px; color:#334155; }}
ul {{ margin:8px 0 0; padding-left:20px; }} li {{ margin:7px 0; line-height:1.55; }} li.sub {{ color:#4b5563; font-size:13px; list-style-type:circle; }} p {{ color:#4b5563; }}
.table-wrap {{ max-width:100%; overflow:auto; margin:10px 0 18px; border:1px solid #e5e7eb; border-radius:10px; }} table {{ width:100%; border-collapse:collapse; font-size:13px; white-space:nowrap; }} th {{ background:#f8fafc; color:#334155; font-weight:650; }} th,td {{ padding:9px 11px; border-bottom:1px solid #e5e7eb; }} tbody tr:last-child td {{ border-bottom:0; }} tbody tr:nth-child(even) {{ background:#fafafa; }}
</style></head><body>{body}</body></html>"""


def _update_historical_experiment_state(values: dict) -> None:
    with HISTORICAL_EXPERIMENT_STATE_LOCK:
        HISTORICAL_EXPERIMENT_STATE.update(values)


def historical_experiment_status_payload() -> dict:
    with HISTORICAL_EXPERIMENT_STATE_LOCK:
        state = json.loads(json.dumps(HISTORICAL_EXPERIMENT_STATE, ensure_ascii=False, default=str))
    state["ok"] = True
    state["experiments"] = list_historical_experiments(ROOT, limit=30)
    return state


def start_historical_experiment(raw_config: dict | None, task_id: str = "") -> dict:
    config = validate_historical_experiment_config(ROOT, raw_config)
    if not HISTORICAL_EXPERIMENT_RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "status": 409, "error": "已有历史随机截点盲测正在运行，请等待当前实验完成"}
    started_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    history_task_id = str(task_id or "").strip() or f"historical-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    record_task_event({
        "action": "begin", "task_id": history_task_id, "label": "历史随机截点盲测",
        "category": "training", "source": "web", "detail": "后台实验已启动",
        "current_step": "准备历史行情与随机截点",
    })
    _update_historical_experiment_state({
        "running": True,
        "phase": "preparing",
        "message": "正在读取本地历史行情并准备随机截点",
        "percent": 0.0,
        "started_at": started_at,
        "completed_at": None,
        "experiment_id": None,
        "output_dir": None,
        "error": None,
        "config": config,
        "result": None,
    })

    def worker() -> None:
        try:
            def progress(values: dict) -> None:
                if _task_cancelled(history_task_id):
                    raise InterruptedError("任务已被用户终止")
                _update_historical_experiment_state(values)
                message = str((values or {}).get("message") or "").strip()
                if message:
                    record_task_event({
                        "action": "step", "task_id": history_task_id, "label": "历史随机截点盲测",
                        "category": "training", "current_step": message,
                    })

            result = run_historical_experiment(ROOT, config, progress=progress)
            _update_historical_experiment_state({
                "running": False,
                "phase": "complete",
                "message": f"历史随机截点盲测已完成，共保存 {result.get('trade_count', 0)} 条推荐结果",
                "percent": 100.0,
                "completed_at": result.get("completed_at") or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "experiment_id": result.get("experiment_id"),
                "output_dir": result.get("output_dir"),
                "error": None,
                "result": result,
            })
            record_task_event({
                "action": "complete", "task_id": history_task_id, "label": "历史随机截点盲测",
                "category": "training", "detail": f"完成并保存 {result.get('trade_count', 0)} 条推荐结果",
            })
        except InterruptedError:
            _update_historical_experiment_state({
                "running": False, "phase": "terminated", "message": "历史随机截点盲测已由用户终止",
                "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "error": None,
            })
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _update_historical_experiment_state({
                "running": False,
                "phase": "error",
                "message": "历史随机截点盲测运行失败",
                "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": error,
            })
            record_task_event({
                "action": "failed", "task_id": history_task_id, "label": "历史随机截点盲测",
                "category": "training", "detail": error, "error": error,
            })
        finally:
            HISTORICAL_EXPERIMENT_RUN_LOCK.release()

    thread = threading.Thread(target=worker, name="historical-experiment", daemon=True)
    thread.start()
    return {
        "ok": True,
        "started": True,
        "started_at": started_at,
        "task_id": history_task_id,
        "config": config,
        "message": "历史随机截点盲测已在后台启动",
    }


def _update_ml_training_state(values: dict) -> None:
    with ML_TRAINING_STATE_LOCK:
        ML_TRAINING_STATE.update(values)


def _update_ml_data_revalidation_state(values: dict) -> None:
    with ML_DATA_REVALIDATION_STATE_LOCK:
        ML_DATA_REVALIDATION_STATE.update(values)


def ml_data_revalidation_status_payload() -> dict:
    with ML_DATA_REVALIDATION_STATE_LOCK:
        return json.loads(json.dumps(ML_DATA_REVALIDATION_STATE, ensure_ascii=False, default=str))


def ml_training_status_payload() -> dict:
    with ML_TRAINING_STATE_LOCK:
        state = json.loads(json.dumps(ML_TRAINING_STATE, ensure_ascii=False, default=str))
    engine = ml_engine_status_payload(ROOT, DB_PATH)
    return {
        **engine,
        "task": state,
        "data_revalidation": ml_data_revalidation_status_payload(),
    }


def _begin_ml_training(
    config: dict,
    automatic: bool = False,
    task_id: str = "",
    db_path: Path | None = None,
) -> tuple[str, str]:
    started_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    history_task_id = str(task_id or "").strip() or f"ml-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    record_task_event({
        "action": "begin", "task_id": history_task_id, "label": "机器学习训练",
        "category": "training", "source": "automatic" if automatic else "web",
        "detail": "自动重训" if automatic else "后台训练已启动",
        "current_step": "准备历史行情、结果样本和时序验证",
    }, db_path)
    _update_ml_training_state({
        "running": True,
        "phase": "preparing",
        "message": "正在准备历史行情、结果样本和时间序列验证",
        "percent": 0.0,
        "started_at": started_at,
        "completed_at": None,
        "training_run_id": None,
        "output_dir": None,
        "error": None,
        "config": config,
        "result": None,
        "automatic": bool(automatic),
    })
    return started_at, history_task_id


def _execute_ml_training(
    root: Path,
    db_path: Path,
    config: dict,
    history_task_id: str,
    progress_hook=None,
) -> dict:
    def progress(values: dict) -> None:
        if _task_cancelled(history_task_id):
            raise InterruptedError("任务已被用户终止")
        clean = dict(values or {})
        result = clean.get("result")
        if isinstance(result, dict):
            clean["output_dir"] = result.get("output_dir")
        _update_ml_training_state(clean)
        if progress_hook is not None:
            try:
                progress_hook(clean)
            except Exception:
                # 组合任务的展示/日志同步失败不应中断已经开始的模型训练。
                pass
        message = str(clean.get("message") or "").strip()
        if message:
            record_task_event({
                "action": "step", "task_id": history_task_id, "label": "机器学习训练",
                "category": "training", "current_step": message,
            }, db_path)

    try:
        result = run_ml_training(root, db_path, config, progress=progress)
        completed_at = result.get("completed_at") or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_ml_training_state({
            "running": False,
            "phase": "complete",
            "message": "多模型训练、时序验证和冠军模型注册已完成",
            "percent": 100.0,
            "completed_at": completed_at,
            "training_run_id": result.get("training_run_id"),
            "output_dir": result.get("output_dir"),
            "error": None,
            "result": result,
        })
        record_task_event({
            "action": "complete", "task_id": history_task_id, "label": "机器学习训练",
            "category": "training", "detail": "多模型训练、时序验证和冠军模型注册已完成",
        }, db_path)
        return {"ok": True, "result": result, "completed_at": completed_at}
    except InterruptedError:
        completed_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_ml_training_state({
            "running": False, "phase": "terminated", "message": "机器学习训练已由用户终止",
            "percent": 100.0, "completed_at": completed_at, "error": None,
        })
        return {"ok": False, "terminated": True, "completed_at": completed_at}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        completed_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_ml_training_state({
            "running": False,
            "phase": "error",
            "message": "机器学习训练运行失败",
            "percent": 100.0,
            "completed_at": completed_at,
            "error": error,
        })
        record_task_event({
            "action": "failed", "task_id": history_task_id, "label": "机器学习训练",
            "category": "training", "detail": error, "error": error,
        }, db_path)
        return {"ok": False, "error": error, "completed_at": completed_at}


def start_ml_training(raw_config: dict | None = None, automatic: bool = False, task_id: str = "") -> dict:
    config = load_ml_config(ROOT, raw_config)
    validate_ml_training_config(config)
    if not ML_TRAINING_RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "status": 409, "error": "已有机器学习训练或数据更新验证正在运行，请等待当前任务完成"}
    try:
        started_at, history_task_id = _begin_ml_training(config, automatic, task_id, DB_PATH)
    except Exception:
        ML_TRAINING_RUN_LOCK.release()
        raise

    def worker() -> None:
        try:
            _execute_ml_training(ROOT, DB_PATH, config, history_task_id)
        finally:
            ML_TRAINING_RUN_LOCK.release()

    try:
        thread = threading.Thread(target=worker, name="ml-training", daemon=True)
        thread.start()
    except Exception:
        ML_TRAINING_RUN_LOCK.release()
        raise
    return {
        "ok": True,
        "started": True,
        "automatic": bool(automatic),
        "started_at": started_at,
        "task_id": history_task_id,
        "config": config,
        "message": "机器学习训练已在后台启动",
    }


def _update_cycle_training_state(values: dict) -> None:
    with CYCLE_TRAINING_STATE_LOCK:
        CYCLE_TRAINING_STATE.update(values)


def _update_cycle_data_revalidation_state(values: dict) -> None:
    with CYCLE_DATA_REVALIDATION_STATE_LOCK:
        CYCLE_DATA_REVALIDATION_STATE.update(values)


def cycle_data_revalidation_status_payload() -> dict:
    with CYCLE_DATA_REVALIDATION_STATE_LOCK:
        return json.loads(json.dumps(CYCLE_DATA_REVALIDATION_STATE, ensure_ascii=False, default=str))


def cycle_training_status_payload() -> dict:
    with CYCLE_TRAINING_STATE_LOCK:
        state = json.loads(json.dumps(CYCLE_TRAINING_STATE, ensure_ascii=False, default=str))
    engine = cycle_engine_status_payload(ROOT, DB_PATH)
    return {
        **engine,
        "task": state,
        "data_revalidation": cycle_data_revalidation_status_payload(),
    }


def _begin_cycle_training(
    config: dict,
    task_id: str = "",
    db_path: Path | None = None,
) -> tuple[str, str]:
    started_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    history_task_id = str(task_id or "").strip() or f"cycle-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    record_task_event({
        "action": "begin", "task_id": history_task_id, "label": "周期顶底训练",
        "category": "training", "source": "web", "detail": "后台训练已启动",
        "current_step": "准备周期标签和时序验证",
    }, db_path)
    _update_cycle_training_state({
        "running": True,
        "phase": "preparing",
        "message": "正在准备短/中/长周期顶底标签和清除式时序验证",
        "percent": 0.0,
        "started_at": started_at,
        "completed_at": None,
        "training_run_id": None,
        "output_dir": None,
        "error": None,
        "config": config,
        "result": None,
    })
    return started_at, history_task_id


def _execute_cycle_training(
    root: Path,
    db_path: Path,
    config: dict,
    history_task_id: str,
    progress_hook=None,
) -> dict:
    def progress(values: dict) -> None:
        if _task_cancelled(history_task_id):
            raise InterruptedError("任务已被用户终止")
        clean = dict(values or {})
        result = clean.get("result")
        if isinstance(result, dict):
            clean["output_dir"] = result.get("output_dir")
        _update_cycle_training_state(clean)
        if progress_hook is not None:
            try:
                progress_hook(clean)
            except Exception:
                # 组合任务的展示/日志同步失败不应中断已经开始的周期模型训练。
                pass
        message = str(clean.get("message") or "").strip()
        if message:
            record_task_event({
                "action": "step", "task_id": history_task_id, "label": "周期顶底训练",
                "category": "training", "current_step": message,
            }, db_path)

    try:
        result = run_cycle_training(root, db_path, config, progress=progress)
        completed_at = result.get("completed_at") or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_cycle_training_state({
            "running": False,
            "phase": "complete",
            "message": "周期顶底小批量训练、时序验证、模型筛选和本地报告已完成",
            "percent": 100.0,
            "completed_at": completed_at,
            "training_run_id": result.get("training_run_id"),
            "output_dir": result.get("output_dir"),
            "error": None,
            "result": result,
        })
        record_task_event({
            "action": "complete", "task_id": history_task_id, "label": "周期顶底训练",
            "category": "training", "detail": "周期顶底训练、时序验证、模型筛选和本地报告已完成",
        }, db_path)
        return {"ok": True, "result": result, "completed_at": completed_at}
    except InterruptedError:
        completed_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_cycle_training_state({
            "running": False, "phase": "terminated", "message": "周期顶底训练已由用户终止",
            "percent": 100.0, "completed_at": completed_at, "error": None,
        })
        return {"ok": False, "terminated": True, "completed_at": completed_at}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        completed_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_cycle_training_state({
            "running": False,
            "phase": "error",
            "message": "周期顶底训练运行失败",
            "percent": 100.0,
            "completed_at": completed_at,
            "error": error,
        })
        record_task_event({
            "action": "failed", "task_id": history_task_id, "label": "周期顶底训练",
            "category": "training", "detail": error, "error": error,
        }, db_path)
        return {"ok": False, "error": error, "completed_at": completed_at}


def start_cycle_training(raw_config: dict | None = None, task_id: str = "") -> dict:
    config = validate_cycle_training_config(load_cycle_config(ROOT, raw_config))
    if not CYCLE_TRAINING_RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "status": 409, "error": "已有周期顶底训练或数据更新验证正在运行，请等待当前任务完成"}
    try:
        started_at, history_task_id = _begin_cycle_training(config, task_id, DB_PATH)
    except Exception:
        CYCLE_TRAINING_RUN_LOCK.release()
        raise

    def worker() -> None:
        try:
            _execute_cycle_training(ROOT, DB_PATH, config, history_task_id)
        finally:
            CYCLE_TRAINING_RUN_LOCK.release()

    try:
        thread = threading.Thread(target=worker, name="cycle-training", daemon=True)
        thread.start()
    except Exception:
        CYCLE_TRAINING_RUN_LOCK.release()
        raise
    return {
        "ok": True,
        "started": True,
        "started_at": started_at,
        "task_id": history_task_id,
        "config": config,
        "message": "周期顶底训练已在后台启动",
    }


def maybe_start_automatic_ml_training(backtest_update: dict) -> dict:
    try:
        config = load_ml_config(ROOT)
        if not config.get("enabled") or not config.get("auto_retrain_after_backtest"):
            return {"started": False, "reason": "自动重训未启用"}
        newly_evaluated = int(backtest_update.get("newly_evaluated") or 0)
        status = ml_engine_status_payload(ROOT, DB_PATH)
        manifest = status.get("manifest") or {}
        completed_at = pd.to_datetime(manifest.get("completed_at"), errors="coerce")
        age_days = None
        if not pd.isna(completed_at):
            age_days = max(0, int((pd.Timestamp.now() - completed_at).total_seconds() // 86400))
        enough_new = newly_evaluated >= int(config.get("retrain_min_new_results", 30))
        stale = not manifest or age_days is None or age_days >= int(config.get("retrain_max_age_days", 7))
        if not enough_new and not stale:
            return {"started": False, "reason": "新增真实结果和模型年龄尚未达到自动重训条件", "age_days": age_days}
        result = start_ml_training(config, automatic=True)
        return {**result, "trigger": "new_results" if enough_new else "model_age", "newly_evaluated": newly_evaluated, "age_days": age_days}
    except Exception as exc:
        return {"started": False, "error": f"{type(exc).__name__}: {exc}"}


def _data_update_config(root: Path | None = None) -> dict:
    selected_root = root or ROOT
    path = selected_root / "configs" / "data.yaml"
    try:
        data_cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        data_cfg = {}
    raw = data_cfg.get("scheduled_incremental_update", data_cfg.get("scheduled_full_update", {}))
    if not isinstance(raw, dict):
        raw = {}
    times = []
    for value in raw.get("times", ["20:30"]):
        text = str(value).strip()
        match = re.fullmatch(r"(\d{2}):(\d{2})", text)
        if match and int(match.group(1)) <= 23 and int(match.group(2)) <= 59:
            times.append(text)
    timezone_name = str(raw.get("timezone", "Asia/Shanghai")).strip() or "Asia/Shanghai"
    try:
        timezone = ZoneInfo(timezone_name)
    except Exception:
        timezone_name = "Asia/Shanghai"
        timezone = ZoneInfo(timezone_name)
    try:
        timeout_hours = float(data_cfg.get("data_update_timeout_hours", 1.5))
    except (TypeError, ValueError):
        timeout_hours = 1.5
    timeout_hours = max(0.25, min(timeout_hours, 12.0))
    retry_cooldowns = []
    for key in (
        "history_retry_cooldown_minutes",
        "calendar_retry_cooldown_minutes",
        "snapshot_retry_cooldown_minutes",
        "aux_retry_cooldown_minutes",
        "fundamental_retry_cooldown_minutes",
    ):
        try:
            retry_cooldowns.append(max(0, int(data_cfg.get(key, 30))))
        except (TypeError, ValueError):
            retry_cooldowns.append(30)
    return {
        "enabled": bool(raw.get("enabled", False)),
        "times": sorted(set(times)),
        "snapshot_times": sorted({
            text for value in raw.get("snapshot_times", [])
            if (text := str(value).strip()) and re.fullmatch(r"\d{2}:\d{2}", text)
            and int(text[:2]) <= 23 and int(text[3:]) <= 59
        }),
        "history_retry_times": sorted({
            text for value in raw.get("history_retry_times", [])
            if (text := str(value).strip()) and re.fullmatch(r"\d{2}:\d{2}", text)
            and int(text[:2]) <= 23 and int(text[3:]) <= 59
        }),
        "weekdays_only": bool(raw.get("weekdays_only", True)),
        "run_missed_after_start": bool(raw.get("run_missed_after_start", False)),
        "catchup_lookback_days": max(7, int(raw.get("catchup_lookback_days", 60) or 60)),
        "timezone": timezone,
        "timezone_name": timezone_name,
        "timeout_seconds": int(timeout_hours * 3600),
        # 整批失败后等到底层最长冷却结束再补跑，避免冷却期内空转失败。
        "failed_retry_minutes": max(retry_cooldowns, default=30),
    }


TASK_STALE_HOURS = {
    "general": 2,
    "report": 6,
    "data": 6,
    "portfolio": 4,
    "training": 24,
    "backtest": 24,
}


def task_stale_hours(category: str) -> int:
    return int(TASK_STALE_HOURS.get(str(category or "general").strip().lower(), TASK_STALE_HOURS["general"]))


def ensure_task_history_schema(db_path: Path | None = None) -> None:
    selected_db = db_path or DB_PATH
    with DB_WRITE_LOCK, open_dashboard_db(selected_db) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS system_task_runs (
                task_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                source TEXT NOT NULL DEFAULT 'web',
                status TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                duration_ms INTEGER,
                detail TEXT,
                current_step TEXT,
                failure_step TEXT,
                error TEXT,
                last_event_at TEXT,
                process_id INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_system_task_runs_recent
                ON system_task_runs(started_at DESC, task_id DESC);
            CREATE INDEX IF NOT EXISTS idx_system_task_runs_status
                ON system_task_runs(status, started_at DESC);
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(system_task_runs)").fetchall()}
        if "last_event_at" not in columns:
            conn.execute("ALTER TABLE system_task_runs ADD COLUMN last_event_at TEXT")
        if "process_id" not in columns:
            conn.execute("ALTER TABLE system_task_runs ADD COLUMN process_id INTEGER")
        conn.execute("UPDATE system_task_runs SET last_event_at = COALESCE(NULLIF(last_event_at, ''), started_at)")


def _task_text(value, limit: int = 12000) -> str:
    text = str(value or "").strip()
    return text[-limit:] if len(text) > limit else text


def record_task_event(payload: dict | None, db_path: Path | None = None) -> dict:
    """持久化页面和后台任务生命周期，刷新浏览器或重启服务后仍可追溯。"""
    values = payload if isinstance(payload, dict) else {}
    action = str(values.get("action") or "begin").strip().lower()
    if action not in {"begin", "step", "complete", "failed"}:
        raise ValueError("unknown task event")
    task_id = _task_text(values.get("task_id"), 160) or f"task-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    label = _task_text(values.get("label"), 200) or "未命名任务"
    category = _task_text(values.get("category"), 80) or "general"
    source = _task_text(values.get("source"), 80) or "web"
    detail = _task_text(values.get("detail"))
    current_step = _task_text(values.get("current_step") or detail, 1000)
    now = dt.datetime.now()
    now_text = now.isoformat(timespec="seconds")
    selected_db = db_path or DB_PATH
    ensure_task_history_schema(selected_db)
    if action == "begin":
        with TASK_PROCESS_LOCK:
            TASK_CANCEL_EVENTS.setdefault(task_id, threading.Event()).clear()
            TASK_PROCESS_IDS.pop(task_id, None)
            TASK_PROCESSES.pop(task_id, None)
    with DB_WRITE_LOCK, TASK_HISTORY_LOCK, open_dashboard_db(selected_db) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute(
            "SELECT * FROM system_task_runs WHERE task_id = ?", (task_id,)
        ).fetchone()
        if action != "begin" and (
            (existing is not None and str(existing["status"] or "") == "terminated")
            or _task_cancelled(task_id)
        ):
            return {"ok": True, "task_id": task_id, "status": "terminated", "ignored": True}
        if action == "begin":
            started_at = _task_text(values.get("started_at"), 40) or now_text
            conn.execute("""
                INSERT INTO system_task_runs (
                    task_id, label, category, source, status, requested_at,
                    started_at, detail, current_step, last_event_at
                ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    label=excluded.label,
                    category=excluded.category,
                    source=excluded.source,
                    status='running',
                    completed_at=NULL,
                    duration_ms=NULL,
                    failure_step=NULL,
                    error=NULL,
                    process_id=NULL,
                    detail=CASE WHEN excluded.detail != '' THEN excluded.detail ELSE system_task_runs.detail END,
                    current_step=CASE WHEN excluded.current_step != '' THEN excluded.current_step ELSE system_task_runs.current_step END,
                    last_event_at=excluded.last_event_at
            """, (task_id, label, category, source, started_at, started_at, detail, current_step, now_text))
        elif action == "step":
            if existing is None:
                conn.execute("""
                    INSERT INTO system_task_runs (
                        task_id, label, category, source, status, requested_at,
                        started_at, detail, current_step, last_event_at
                    ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, ?)
                """, (task_id, label, category, source, now_text, now_text, detail, current_step, now_text))
            else:
                conn.execute("""
                    UPDATE system_task_runs
                    SET current_step = ?, detail = CASE WHEN ? != '' THEN ? ELSE detail END, last_event_at = ?
                    WHERE task_id = ?
                """, (current_step, detail, detail, now_text, task_id))
        else:
            status = "complete" if action == "complete" else "failed"
            if existing is None:
                started = now
                started_text = now_text
            else:
                started_text = str(existing["started_at"] or now_text)
                started = pd.to_datetime(started_text, errors="coerce")
                if pd.isna(started):
                    started = pd.Timestamp(now)
                started = started.to_pydatetime()
            supplied_duration = values.get("duration_ms")
            try:
                duration_ms = max(0, int(supplied_duration))
            except Exception:
                duration_ms = max(0, int((now - started).total_seconds() * 1000))
            previous_step = str(existing["current_step"] or "") if existing is not None else ""
            failure_step = _task_text(values.get("failure_step"), 1000)
            if status == "failed" and not failure_step:
                failure_step = previous_step or current_step or "执行任务"
            error = _task_text(values.get("error") or (detail if status == "failed" else ""), 4000)
            conn.execute("""
                INSERT INTO system_task_runs (
                    task_id, label, category, source, status, requested_at, started_at,
                    completed_at, duration_ms, detail, current_step, failure_step, error
                    , last_event_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    label=excluded.label,
                    category=excluded.category,
                    source=excluded.source,
                    status=excluded.status,
                    completed_at=excluded.completed_at,
                    duration_ms=excluded.duration_ms,
                    detail=CASE WHEN excluded.detail != '' THEN excluded.detail ELSE system_task_runs.detail END,
                    current_step=CASE WHEN excluded.current_step != '' THEN excluded.current_step ELSE system_task_runs.current_step END,
                    failure_step=excluded.failure_step,
                    error=excluded.error,
                    last_event_at=excluded.last_event_at
            """, (
                task_id, label, category, source, status, started_text, started_text,
                now_text, duration_ms, detail, current_step or previous_step, failure_step, error, now_text,
            ))
    return {"ok": True, "task_id": task_id, "status": "running" if action in {"begin", "step"} else action}


def terminate_task(task_id: str, db_path: Path | None = None) -> dict:
    """强制终止任务进程树，并将任务历史标记为已终止。"""
    safe_id = _task_text(task_id, 160)
    if not safe_id:
        return {"ok": False, "status": 400, "error": "缺少任务编号"}
    selected_db = db_path or DB_PATH
    ensure_task_history_schema(selected_db)
    with DB_WRITE_LOCK, TASK_HISTORY_LOCK, open_dashboard_db(selected_db) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT task_id, status, started_at, current_step, process_id FROM system_task_runs WHERE task_id = ?",
            (safe_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "status": 404, "error": "任务不存在"}
        if str(row["status"] or "") != "running":
            return {"ok": False, "status": 409, "error": f"任务当前状态为 {row['status']}，无需终止"}
        escaped_id = safe_id.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        related_rows = conn.execute("""
            SELECT task_id, process_id
            FROM system_task_runs
            WHERE status = 'running' AND (task_id = ? OR task_id LIKE ? ESCAPE '!')
        """, (safe_id, f"{escaped_id}:%")).fetchall()
        started_at = row["started_at"]
    related_ids = [str(item["task_id"]) for item in related_rows] or [safe_id]
    terminated: list[int] = []
    for related in related_rows:
        persisted_pid = int(related["process_id"] or 0)
        if persisted_pid:
            _register_task_process(str(related["task_id"]), persisted_pid)
    for related_id in related_ids:
        terminated.extend(_terminate_task_processes(related_id))
    now_text = dt.datetime.now().isoformat(timespec="seconds")
    started = pd.to_datetime(started_at, errors="coerce")
    duration_ms = max(0, int((pd.Timestamp.now() - started).total_seconds() * 1000)) if not pd.isna(started) else 0
    message = "用户手动终止任务" + (f"；已结束进程 {','.join(map(str, terminated))}" if terminated else "；已提交停止请求")
    placeholders = ",".join("?" for _ in related_ids)
    with DB_WRITE_LOCK, TASK_HISTORY_LOCK, open_dashboard_db(selected_db) as conn:
        conn.execute("""
            UPDATE system_task_runs
            SET status='terminated', completed_at=?, duration_ms=?,
                failure_step=COALESCE(NULLIF(current_step, ''), '任务执行中'),
                error=?, detail=?, last_event_at=?, process_id=NULL
            WHERE task_id IN ({placeholders}) AND status = 'running'
        """.format(placeholders=placeholders), (now_text, duration_ms, message, message, now_text, *related_ids))
    return {
        "ok": True, "task_id": safe_id, "status": "terminated",
        "terminated_pids": sorted(set(terminated)), "terminated_tasks": related_ids, "message": message,
    }


def task_history_payload(
    limit: int | None = None,
    db_path: Path | None = None,
    page: int = 1,
    page_size: int | None = None,
) -> dict:
    selected_db = db_path or DB_PATH
    ensure_task_history_schema(selected_db)
    selected_page_size = max(1, min(int(page_size or limit or 100), 500))
    selected_page = max(1, int(page or 1))
    offset = (selected_page - 1) * selected_page_size
    now_text = dt.datetime.now().isoformat(timespec="seconds")
    with DB_WRITE_LOCK, TASK_HISTORY_LOCK, open_dashboard_db(selected_db) as conn:
        conn.row_factory = sqlite3.Row
        for category, hours in TASK_STALE_HOURS.items():
            stale_before = (dt.datetime.now() - dt.timedelta(hours=hours)).isoformat(timespec="seconds")
            reason = f"任务超过{hours}小时未收到心跳，可能因服务中断或页面关闭而失联"
            conn.execute("""
                UPDATE system_task_runs
                SET status='failed', completed_at=?,
                    duration_ms=CAST(MAX(0, (JULIANDAY(?) - JULIANDAY(started_at)) * 86400000) AS INTEGER),
                    failure_step=COALESCE(NULLIF(current_step, ''), '任务执行中'),
                    error=?, last_event_at=?
                WHERE status='running' AND LOWER(COALESCE(category, 'general'))=?
                  AND COALESCE(NULLIF(last_event_at, ''), started_at) < ?
            """, (now_text, now_text, reason, now_text, category, stale_before))
        # 未在上面列出的历史类别按通用任务处理。
        stale_before = (dt.datetime.now() - dt.timedelta(hours=TASK_STALE_HOURS["general"])).isoformat(timespec="seconds")
        reason = f"任务超过{TASK_STALE_HOURS['general']}小时未收到心跳，可能因服务中断或页面关闭而失联"
        placeholders = ",".join("?" for _ in TASK_STALE_HOURS)
        conn.execute(f"""
            UPDATE system_task_runs
            SET status='failed', completed_at=?,
                duration_ms=CAST(MAX(0, (JULIANDAY(?) - JULIANDAY(started_at)) * 86400000) AS INTEGER),
                failure_step=COALESCE(NULLIF(current_step, ''), '任务执行中'),
                error=?, last_event_at=?
            WHERE status='running' AND LOWER(COALESCE(category, 'general')) NOT IN ({placeholders})
              AND COALESCE(NULLIF(last_event_at, ''), started_at) < ?
        """, (now_text, now_text, reason, now_text, *TASK_STALE_HOURS.keys(), stale_before))
        total = int(conn.execute("SELECT COUNT(*) FROM system_task_runs").fetchone()[0])
        rows = [dict(row) for row in conn.execute("""
            SELECT task_id, label, category, source, status, requested_at, started_at,
                   completed_at, duration_ms, detail, current_step, failure_step, error, last_event_at, process_id
            FROM system_task_runs
            ORDER BY started_at DESC, task_id DESC
            LIMIT ? OFFSET ?
        """, (selected_page_size, offset)).fetchall()]
        counts = {
            str(row["status"]): int(row["count"])
            for row in conn.execute("SELECT status, COUNT(*) AS count FROM system_task_runs GROUP BY status")
        }
    total_pages = max(1, math.ceil(total / selected_page_size))
    return {
        "ok": True,
        "runs": rows,
        "counts": counts,
        "limit": selected_page_size,
        "page": selected_page,
        "page_size": selected_page_size,
        "total": total,
        "total_pages": total_pages,
    }


def delete_task_history(
    task_ids: list[str] | None = None,
    db_path: Path | None = None,
    delete_all: bool = False,
) -> dict:
    selected_db = db_path or DB_PATH
    ensure_task_history_schema(selected_db)
    if delete_all:
        with DB_WRITE_LOCK, TASK_HISTORY_LOCK, open_dashboard_db(selected_db) as conn:
            cursor = conn.execute("DELETE FROM system_task_runs")
            deleted = int(cursor.rowcount or 0)
        return {
            "ok": True,
            "deleted": deleted,
            "skipped_running": 0,
            "message": f"已删除全部 {deleted} 条任务历史",
        }
    safe_ids = []
    for value in task_ids or []:
        task_id = _task_text(value, 160)
        if task_id and task_id not in safe_ids:
            safe_ids.append(task_id)
    if not safe_ids:
        return {"ok": False, "status": 400, "error": "请选择要删除的任务历史"}
    placeholders = ",".join("?" for _ in safe_ids)
    with DB_WRITE_LOCK, TASK_HISTORY_LOCK, open_dashboard_db(selected_db) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute(
            f"SELECT task_id, status FROM system_task_runs WHERE task_id IN ({placeholders})",
            safe_ids,
        ).fetchall()]
        running = [row["task_id"] for row in rows if row["status"] == "running"]
        deletable = [row["task_id"] for row in rows if row["status"] != "running"]
        deleted = 0
        if deletable:
            delete_placeholders = ",".join("?" for _ in deletable)
            cursor = conn.execute(
                f"DELETE FROM system_task_runs WHERE task_id IN ({delete_placeholders})",
                deletable,
            )
            deleted = int(cursor.rowcount or 0)
    return {
        "ok": True,
        "deleted": deleted,
        "skipped_running": len(running),
        "message": f"已删除 {deleted} 条任务历史" + (f"，{len(running)} 条执行中任务已保留" if running else ""),
    }


def ensure_data_update_schema(db_path: Path | None = None) -> None:
    selected_db = db_path or DB_PATH
    selected_db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(selected_db, timeout=30) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS data_update_runs (
                run_id TEXT PRIMARY KEY,
                command TEXT NOT NULL,
                trigger TEXT NOT NULL,
                schedule_key TEXT UNIQUE,
                requested_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                status TEXT NOT NULL,
                return_code INTEGER,
                output TEXT,
                error TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_data_update_runs_recent
                ON data_update_runs(requested_at DESC);
        """)


def recover_interrupted_background_tasks(db_path: Path | None = None) -> dict:
    """服务启动时回收已经失去执行线程的排队/运行中任务，并允许定时批次立即补跑。"""
    selected_db = db_path or DB_PATH
    ensure_task_history_schema(selected_db)
    ensure_data_update_schema(selected_db)
    now_text = dt.datetime.now().isoformat(timespec="seconds")
    reason = "常驻服务已重启，原后台线程已经中断；系统将扫描遗漏日期并按调度规则补跑。"
    with TASK_HISTORY_LOCK, sqlite3.connect(selected_db, timeout=30) as conn:
        data_cursor = conn.execute("""
            UPDATE data_update_runs
            SET completed_at = ?, status = 'failed', return_code = 1,
                schedule_key = NULL,
                output = CASE
                    WHEN TRIM(COALESCE(output, '')) = '' THEN ?
                    ELSE output || CHAR(10) || ?
                END,
                error = ?
            WHERE status IN ('queued', 'running')
        """, (now_text, reason, reason, reason))
        task_cursor = conn.execute("""
            UPDATE system_task_runs
            SET status = 'failed', completed_at = ?,
                duration_ms = CAST(MAX(0, (JULIANDAY(?) - JULIANDAY(started_at)) * 86400000) AS INTEGER),
                detail = CASE
                    WHEN TRIM(COALESCE(detail, '')) = '' THEN ?
                    ELSE detail || CHAR(10) || ?
                END,
                failure_step = COALESCE(NULLIF(current_step, ''), '后台任务执行中'),
                error = ?
            WHERE status = 'running'
        """, (now_text, now_text, reason, reason, reason))
    return {
        "data_updates": max(0, int(data_cursor.rowcount or 0)),
        "system_tasks": max(0, int(task_cursor.rowcount or 0)),
        "recovered_at": now_text,
    }


def _next_scheduled_data_update(config: dict, now: dt.datetime | None = None) -> str | None:
    if not config.get("enabled") or not config.get("times"):
        return None
    timezone = config["timezone"]
    current = now.astimezone(timezone) if now is not None else dt.datetime.now(timezone)
    for day_offset in range(0, 9):
        candidate_date = current.date() + dt.timedelta(days=day_offset)
        if config.get("weekdays_only") and candidate_date.weekday() >= 5:
            continue
        for value in config["times"]:
            hour, minute = (int(part) for part in value.split(":"))
            candidate = dt.datetime.combine(candidate_date, dt.time(hour, minute), tzinfo=timezone)
            if candidate > current:
                return candidate.isoformat(timespec="minutes")
    return None


def _latest_scheduled_data_update(config: dict, now: dt.datetime | None = None) -> dict | None:
    """返回当前时刻之前最近一个应执行的批次，跨日时自动回看上一个工作日。"""
    if not config.get("enabled") or not config.get("times"):
        return None
    timezone = config["timezone"]
    if now is None:
        current = dt.datetime.now(timezone)
    elif now.tzinfo is None:
        current = now.replace(tzinfo=timezone)
    else:
        current = now.astimezone(timezone)
    for day_offset in range(0, 15):
        candidate_date = current.date() - dt.timedelta(days=day_offset)
        if config.get("weekdays_only") and candidate_date.weekday() >= 5:
            continue
        for value in reversed(config["times"]):
            hour, minute = (int(part) for part in value.split(":"))
            scheduled_at = dt.datetime.combine(
                candidate_date, dt.time(hour, minute), tzinfo=timezone,
            )
            if scheduled_at <= current:
                return {
                    "time": value,
                    "scheduled_at": scheduled_at,
                    "schedule_key": f"{candidate_date.isoformat()}@{value}",
                }
    return None


def _startup_catchup_batch(
    config: dict,
    db_path: Path | None = None,
    now: dt.datetime | None = None,
) -> dict | None:
    """兼容旧调用：返回启动时发现的最后一个遗漏批次。"""
    batches = _startup_catchup_batches(config, db_path, now)
    return batches[-1] if batches else None


def _startup_catchup_batches(
    config: dict,
    db_path: Path | None = None,
    now: dt.datetime | None = None,
) -> list[dict]:
    """扫描最近遗漏的晚间批次，按日期返回所有需要补跑的任务。"""
    if not config.get("run_missed_after_start"):
        return []
    timezone = config["timezone"]
    current = now or dt.datetime.now(timezone)
    current_local = current.astimezone(timezone) if current.tzinfo else current.replace(tzinfo=timezone)
    selected_db = db_path or DB_PATH
    ensure_data_update_schema(selected_db)
    schedule_times = sorted(set(str(value) for value in config.get("times") or []))
    if not schedule_times:
        return []
    # 扫描最近 60 个自然日，足够覆盖周末、节假日和多日关机；
    # 没有任何成功记录时只补最近一批，避免首次部署凭空生成大量历史任务。
    lookback_days = max(7, int(config.get("catchup_lookback_days", 60)))
    candidates: list[dict] = []
    for day_offset in range(lookback_days - 1, -1, -1):
        candidate_date = current_local.date() - dt.timedelta(days=day_offset)
        if config.get("weekdays_only") and candidate_date.weekday() >= 5:
            continue
        for value in schedule_times:
            hour, minute = (int(part) for part in value.split(":"))
            scheduled_at = dt.datetime.combine(candidate_date, dt.time(hour, minute), tzinfo=timezone)
            if scheduled_at <= current_local:
                candidates.append({
                    "time": value,
                    "scheduled_at": scheduled_at,
                    "schedule_key": f"{candidate_date.isoformat()}@{value}",
                })
    if not candidates:
        return []
    selected_db = db_path or DB_PATH
    with sqlite3.connect(selected_db, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT schedule_key, status, completed_at, started_at, requested_at
               FROM data_update_runs
               WHERE command = 'update_all_data' AND schedule_key IS NOT NULL"""
        ).fetchall()
        first_complete = conn.execute("""
            SELECT COALESCE(completed_at, started_at, requested_at) AS covered_at
            FROM data_update_runs
            WHERE command = 'update_all_data' AND status = 'complete'
            ORDER BY COALESCE(completed_at, started_at, requested_at) ASC LIMIT 1
        """).fetchone()
    statuses = {str(row["schedule_key"]): str(row["status"] or "") for row in rows}
    covered_at = pd.to_datetime(
        first_complete["covered_at"] if first_complete else None,
        errors="coerce",
    )
    if pd.isna(covered_at):
        candidates = candidates[-1:]
    else:
        covered_naive = covered_at.to_pydatetime().replace(tzinfo=None)
        candidates = [
            batch for batch in candidates
            if batch["scheduled_at"].replace(tzinfo=None) > covered_naive
        ]
    missing = []
    for batch in candidates:
        status = statuses.get(batch["schedule_key"])
        if status in {"complete", "queued", "running"}:
            continue
        missing.append({
            **batch,
            "retry_failed_schedule": status == "failed",
            "catchup": True,
        })
    return missing


def _execute_scheduled_update_batches(
    batches: list[dict],
    selected_root: Path,
    selected_db: Path,
) -> None:
    """按日期顺序串行补跑，最后一批才生成当前报告。"""
    for batch in batches:
        execute_data_update(
            command=batch.get("command", "update_all_data"),
            trigger=batch["trigger"],
            schedule_key=batch["schedule_key"],
            db_path=selected_db,
            root=selected_root,
            retry_failed_schedule=bool(batch.get("retry_failed_schedule")),
            auto_generate_reports=bool(batch.get("auto_generate_reports", True)),
        )


def _failed_schedule_retry_batch(
    config: dict,
    db_path: Path | None = None,
    now: dt.datetime | None = None,
) -> dict | None:
    """冷却结束后自动重试最近失败的定时批次；更晚成功任务会使旧失败失效。"""
    if not config.get("enabled"):
        return None
    selected_db = db_path or DB_PATH
    ensure_data_update_schema(selected_db)
    current = now or dt.datetime.now(config["timezone"])
    current_naive = current.astimezone(config["timezone"]).replace(tzinfo=None) if current.tzinfo else current
    with sqlite3.connect(selected_db, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        failed = conn.execute("""
            SELECT run_id, schedule_key, requested_at, started_at, completed_at, return_code
            FROM data_update_runs
            WHERE command = 'update_all_data' AND status = 'failed'
              AND schedule_key IS NOT NULL
            ORDER BY COALESCE(completed_at, started_at, requested_at) DESC LIMIT 1
        """).fetchone()
        if failed is None:
            return None
        later_success = conn.execute("""
            SELECT run_id FROM data_update_runs
            WHERE command = 'update_all_data' AND status IN ('queued', 'running', 'complete')
              AND COALESCE(started_at, requested_at) >= ?
            ORDER BY COALESCE(started_at, requested_at) DESC LIMIT 1
        """, (failed["started_at"] or failed["requested_at"],)).fetchone()
    if later_success is not None:
        return None
    failed_at = pd.to_datetime(
        failed["completed_at"] or failed["started_at"] or failed["requested_at"],
        errors="coerce",
    )
    if pd.isna(failed_at):
        return None
    retry_at = failed_at.to_pydatetime().replace(tzinfo=None) + dt.timedelta(
        minutes=max(0, int(config.get("failed_retry_minutes", 30)))
    )
    if current_naive < retry_at:
        return None
    schedule_key = str(failed["schedule_key"] or "")
    if "@" not in schedule_key:
        return None
    failed_time = schedule_key.rsplit("@", 1)[-1]
    # 配置删掉的旧批次（例如 15:40）不再自动重试，避免历史失败记录
    # 在修改调度后持续触发过时任务。
    if failed_time not in set(config.get("times") or []):
        return None
    return {
        "time": failed_time,
        "schedule_key": schedule_key,
        "retry_failed_schedule": True,
        # 子进程被原生库 abort 时，整批 update_all_data 重跑只会再次触发
        # 相同崩溃；先改为较轻量的历史专用入口，避免重复刷新辅助数据。
        "command": "update_history_cache" if int(failed["return_code"] or 0) < 0 else "update_all_data",
        "trigger": f"scheduled@{failed_time}/failed-retry",
    }


def _portfolio_simulated_trade_count(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    with sqlite3.connect(db_path, timeout=30) as conn:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'portfolio_simulated_trades'"
        ).fetchone()
        if not table:
            return 0
        columns = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(portfolio_simulated_trades)").fetchall()
        }
        where = " WHERE COALESCE(is_superseded, 0) = 0" if "is_superseded" in columns else ""
        return int(conn.execute(f"SELECT COUNT(*) FROM portfolio_simulated_trades{where}").fetchone()[0])


def refresh_portfolio_validation_after_reports(
    root: Path | None = None,
    db_path: Path | None = None,
    report_result: dict | None = None,
    algorithms: list[str] | tuple[str, ...] | None = None,
    scope: str = "all",
    task_id: str = "",
    source: str = "scheduler",
    defer_window_end_date: dt.date | None = None,
) -> dict:
    """报告落库后重算组合、登记模拟委托，再用最新行情更新成交结果。"""
    selected_root = Path(root or ROOT)
    selected_db = Path(db_path or DB_PATH)
    history_task_id = str(task_id or "").strip() or (
        f"portfolio-refresh-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    )
    if algorithms is None:
        algorithms = [
            str(row.get("algorithm") or "").strip()
            for row in (report_result or {}).get("reports", [])
            if str(row.get("scope") or "all").strip().lower() == scope
        ]
    algorithm_keys = list(dict.fromkeys(key for key in algorithms if key))
    catalog = {
        str(item.get("key") or ""): item
        for item in algorithm_catalog_payload(selected_root).get("algorithms", [])
    }
    before_count = _portfolio_simulated_trade_count(selected_db)
    decisions: list[dict] = []
    failures: list[dict] = []
    validation_update = None
    validation_error = ""
    started = dt.datetime.now()
    business_date = latest_common_market_date(
        selected_db,
        selected_root,
        fallback=dt.date.today(),
    )
    record_task_event({
        "action": "begin",
        "task_id": history_task_id,
        "label": "更新今日组合与模拟成交",
        "category": "portfolio",
        "source": source,
        "detail": f"准备重算 {len(algorithm_keys)} 个最新算法组合，并更新全部模拟成交状态。",
        "current_step": "读取最新报告并重新执行全部信号裁决",
    }, selected_db)
    for index, algorithm in enumerate(algorithm_keys, start=1):
        label = str((catalog.get(algorithm) or {}).get("label") or algorithm)
        record_task_event({
            "action": "step",
            "task_id": history_task_id,
            "label": "更新今日组合与模拟成交",
            "category": "portfolio",
            "current_step": f"{index}/{len(algorithm_keys)} 重新裁决 {label}",
        }, selected_db)
        try:
            try:
                decision = build_executable_portfolio(
                    selected_root,
                    selected_db,
                    scope,
                    algorithm,
                    as_of_date=business_date,
                )
            except TypeError as exc:
                # 保持与外部调用方/旧版测试替换函数的兼容；正式实现始终
                # 走显式业务日期，避免凌晨跨日把组合写成自然日当天。
                if "as_of_date" not in str(exc):
                    raise
                decision = build_executable_portfolio(selected_root, selected_db, scope, algorithm)
            decisions.append({
                "algorithm": algorithm,
                "algorithm_label": decision.get("algorithm_label") or label,
                "decision_id": decision.get("decision_id") or "",
                "conclusion": decision.get("conclusion") or "",
                "selected_count": len(decision.get("selected_items") or []),
            })
        except Exception as exc:
            failures.append({
                "algorithm": algorithm,
                "algorithm_label": label,
                "error": f"{type(exc).__name__}: {exc}",
            })
    record_task_event({
        "action": "step",
        "task_id": history_task_id,
        "label": "更新今日组合与模拟成交",
        "category": "portfolio",
        "current_step": "按最新收盘日线更新计划买入、持仓、卖出和收益状态",
    }, selected_db)
    try:
        validation_update = update_portfolio_validation(
            selected_root,
            selected_db,
            defer_window_end_date=defer_window_end_date,
        )
    except Exception as exc:
        validation_error = f"{type(exc).__name__}: {exc}"
    after_count = _portfolio_simulated_trade_count(selected_db)
    inserted_count = max(0, after_count - before_count)
    output_lines = [
        f"已重算 {len(decisions)} 个算法组合，新增 {inserted_count} 笔模拟委托。",
    ]
    if validation_update:
        output_lines.append(
            f"已处理 {validation_update.get('processed_trades', 0)} 笔模拟成交，"
            f"改变 {validation_update.get('changed_trades', 0)} 笔，新完成 {validation_update.get('newly_completed', 0)} 笔；"
            f"行情截至 {validation_update.get('data_through') or '暂无可用日线'}。"
        )
    if failures:
        output_lines.append("组合刷新失败：" + "；".join(
            f"{item['algorithm_label']} {item['error']}" for item in failures
        ))
    if validation_error:
        output_lines.append(f"模拟成交更新失败：{validation_error}")
    output = "\n".join(output_lines)
    duration_ms = int((dt.datetime.now() - started).total_seconds() * 1000)
    record_task_event({
        "action": "failed" if validation_error else "complete",
        "task_id": history_task_id,
        "label": "更新今日组合与模拟成交",
        "category": "portfolio",
        "source": source,
        "detail": output,
        "duration_ms": duration_ms,
        "failure_step": "更新模拟成交状态" if validation_error else "",
        "error": validation_error,
    }, selected_db)
    return {
        "ok": not validation_error,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "scope": scope,
        "algorithm_count": len(decisions),
        "inserted_trades": inserted_count,
        "decisions": decisions,
        "failures": failures,
        "validation_update": validation_update,
        "validation_error": validation_error,
        "output": output,
    }


def data_report_backfill_status_payload() -> dict:
    with DATA_REPORT_BACKFILL_STATE_LOCK:
        return json.loads(json.dumps(DATA_REPORT_BACKFILL_STATE, ensure_ascii=False, default=str))


def data_report_backfill_preview_payload(
    root: Path | None = None,
    db_path: Path | None = None,
    today: dt.date | None = None,
) -> dict:
    """返回历史交易日缺口，供页面日历选择具体补齐日期。"""
    selected_root = Path(root or ROOT)
    selected_db = Path(db_path or DB_PATH)
    current_day = today or dt.date.today()
    missing = missing_data_report_dates(selected_root, selected_db, current_day)
    calendar_path = selected_root / "data" / "cache" / "calendar" / "trade_dates.csv"
    calendar = pd.read_csv(calendar_path) if calendar_path.exists() else pd.DataFrame()
    date_column = next((column for column in ("trade_date", "日期", "date") if column in calendar.columns), None)
    floor = current_day - dt.timedelta(days=max(1, min(365, int((_data_update_config(selected_root).get("scheduled_incremental_update") or {}).get("catchup_lookback_days", 60)))))
    dates = sorted({parsed for raw in (calendar[date_column].tolist() if date_column else []) if (parsed := parse_date_value(raw)) is not None and floor <= parsed < current_day})
    missing_set = set(missing)
    return {
        "ok": True,
        "today": current_day.isoformat(),
        "dates": [{"date": day.isoformat(), "missing": day in missing_set} for day in dates],
        "missing_dates": [day.isoformat() for day in missing],
        "message": f"发现 {len(missing)} 个交易日存在数据、报告或邮件缺口。",
    }


def _set_data_report_backfill_state(**values) -> None:
    with DATA_REPORT_BACKFILL_STATE_LOCK:
        DATA_REPORT_BACKFILL_STATE.update(values)


def missing_data_report_dates(
    root: Path | None = None,
    db_path: Path | None = None,
    today: dt.date | None = None,
) -> list[dt.date]:
    """返回回看范围内报告组合不完整的历史交易日，不包含今天。"""
    selected_root = Path(root or ROOT)
    selected_db = Path(db_path or DB_PATH)
    current_day = today or dt.date.today()
    config = _data_update_config(selected_root)
    scheduled = config.get("scheduled_incremental_update") or config.get("scheduled_full_update") or {}
    lookback_days = max(1, min(365, int(scheduled.get("catchup_lookback_days", 60))))
    calendar_path = selected_root / "data" / "cache" / "calendar" / "trade_dates.csv"
    calendar = pd.read_csv(calendar_path) if calendar_path.exists() else pd.DataFrame()
    date_column = next(
        (column for column in ("trade_date", "日期", "date") if column in calendar.columns),
        None,
    )
    trade_dates = sorted({
        parsed
        for raw in (calendar[date_column].tolist() if date_column else [])
        if (parsed := parse_date_value(raw)) is not None and parsed < current_day
    })
    if not trade_dates:
        return []
    floor = current_day - dt.timedelta(days=lookback_days)
    jobs, _skipped = all_report_jobs(selected_root, source="web")
    expected = {(str(job["algorithm"]), str(job["period"]), str(job["scope"])) for job in jobs}
    if not expected:
        return []

    completed: dict[dt.date, set[tuple[str, str, str]]] = {}
    emailed_dates: set[dt.date] = set()
    known_dates: list[dt.date] = []
    if selected_db.exists():
        with sqlite3.connect(selected_db, timeout=60) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "recommendation_runs" in tables:
                rows = conn.execute("""
                    SELECT report_date, algorithm_key, period, scope, report_path
                    FROM recommendation_runs
                    WHERE status = 'complete' AND report_date < ? AND report_date >= ?
                """, (current_day.isoformat(), floor.isoformat())).fetchall()
                for report_date_text, algorithm, period, scope, report_path in rows:
                    report_date = parse_date_value(report_date_text)
                    if report_date is None:
                        continue
                    known_dates.append(report_date)
                    report_file = (selected_root / str(report_path or "")).resolve()
                    try:
                        report_file.relative_to(selected_root.resolve())
                    except ValueError:
                        continue
                    if report_file.exists():
                        completed.setdefault(report_date, set()).add(
                            (str(algorithm), str(period), str(scope))
                        )
            if "email_delivery_log" in tables:
                rows = conn.execute("""
                    SELECT delivery_key
                    FROM email_delivery_log
                    WHERE status = 'sent' AND delivery_key LIKE '%@backfill:%'
                """).fetchall()
                for (delivery_key,) in rows:
                    date_text = str(delivery_key or "").split("@", 1)[0].strip()
                    report_date = parse_date_value(date_text)
                    if report_date is not None:
                        emailed_dates.add(report_date)
    scan_floor = max(floor, min(known_dates) if known_dates else current_day - dt.timedelta(days=1))
    return [
        day for day in trade_dates
        if day >= scan_floor and (
            not expected.issubset(completed.get(day, set()))
            or day not in emailed_dates
        )
    ]


def _run_data_report_backfill(task_id: str, selected_dates: list[str] | None = None) -> None:
    started = dt.datetime.now()
    missing_dates = missing_data_report_dates()
    allowed = {day.isoformat() for day in missing_dates}
    dates = [day for day in missing_dates if not selected_dates or day.isoformat() in set(selected_dates)]
    total = len(dates)
    _set_data_report_backfill_state(
        running=True,
        phase="running",
        message=(f"发现 {total} 个缺失交易日，开始逐日补齐" if total else "没有需要补齐的历史交易日"),
        percent=0.0 if total else 100.0,
        started_at=started.isoformat(timespec="seconds"),
        completed_at=None,
        task_id=task_id,
        current_date=None,
        total_days=total,
        completed_days=0,
        failed_days=0,
        dates=[day.isoformat() for day in dates],
        results=[],
        error=None,
    )
    record_task_event({
        "action": "begin",
        "task_id": task_id,
        "label": COMMAND_LABELS["backfill_data_reports"],
        "category": "data",
        "source": "web",
        "detail": f"按交易日逐日补齐，共 {total} 天；每一天独立补数据、生成当天报告并补发邮件。",
        "current_step": "扫描缺失交易日",
    })
    results: list[dict] = []
    failed_days = 0
    try:
        for index, report_date in enumerate(dates, start=1):
            if _task_cancelled(task_id):
                raise InterruptedError("任务已被用户终止")
            date_text = report_date.isoformat()
            _set_data_report_backfill_state(
                current_date=date_text,
                message=f"{index}/{total} 正在补齐 {date_text} 的数据",
                percent=round((index - 1) / max(1, total) * 100, 1),
            )
            record_task_event({
                "action": "step",
                "task_id": task_id,
                "label": COMMAND_LABELS["backfill_data_reports"],
                "category": "data",
                "current_step": f"{index}/{total} 补齐 {date_text} 数据",
            })
            day_result = {"date": date_text, "data": None, "reports": None, "email": None, "ok": False}
            try:
                with DATA_UPDATE_LOCK:
                    update_timeout = int(_data_update_config(ROOT).get(
                        "timeout_seconds", DATA_UPDATE_TIMEOUT_SECONDS
                    ))
                    return_code, update_output = _run_task_subprocess(
                        task_id,
                        [*COMMANDS["update_all_data"], "--target-date", date_text],
                        cwd=str(ROOT),
                        timeout=update_timeout,
                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    )
                    day_result["data"] = {
                        "ok": return_code == 0,
                        "return_code": return_code,
                        "output": update_output[-6000:],
                    }
                    if return_code == 130 or _task_cancelled(task_id):
                        raise InterruptedError("任务已被用户终止")
                    if return_code != 0:
                        raise RuntimeError(day_result["data"]["output"] or f"数据补齐返回码 {return_code}")
                    _set_data_report_backfill_state(message=f"{index}/{total} 正在生成 {date_text} 的独立报告")
                    reports = generate_all_reports(
                        task_id=f"{task_id}:{date_text}:reports",
                        source="backfill",
                        detail_prefix=f"历史日期 {date_text} 独立补跑",
                        report_date=report_date,
                    )
                    if _task_cancelled(task_id):
                        raise InterruptedError("任务已被用户终止")
                    day_result["reports"] = reports
                    if not reports.get("ok"):
                        raise RuntimeError(reports.get("output") or "历史报告生成失败")
                    # 历史补齐只生成历史报告和邮件，不写入当前可执行组合或模拟委托。
                    portfolio_refresh = {
                        "ok": True,
                        "created_at": dt.datetime.combine(report_date, dt.time(20, 30)).isoformat(timespec="seconds"),
                        "scope": "all",
                        "decisions": [],
                        "algorithm_count": 0,
                        "inserted_trades": 0,
                        "historical_report_date": date_text,
                        "skip_portfolio_recovery": True,
                    }
                    day_result["portfolio"] = portfolio_refresh
                    _set_data_report_backfill_state(message=f"{index}/{total} 正在补发 {date_text} 的邮件")
                    email = send_email_notification(
                        ROOT,
                        DB_PATH,
                        session="evening",
                        generated_reports=list(reports.get("reports") or []),
                        portfolio_refresh=portfolio_refresh,
                        force=True,
                        ignore_schedule=True,
                        batch_key=f"{date_text}@backfill",
                    )
                    day_result["email"] = email
                    if not email.get("ok"):
                        raise RuntimeError(email.get("message") or "历史邮件补发失败")
                day_result["ok"] = True
            except Exception as exc:
                if isinstance(exc, InterruptedError) or _task_cancelled(task_id):
                    raise InterruptedError("任务已被用户终止") from exc
                day_result["error"] = f"{type(exc).__name__}: {exc}"
                failed_days += 1
            results.append(day_result)
            _set_data_report_backfill_state(
                results=list(results),
                completed_days=index,
                failed_days=failed_days,
                percent=round(index / max(1, total) * 100, 1),
                message=(
                    f"{date_text} 补齐完成"
                    if day_result["ok"]
                    else f"{date_text} 补齐失败，已记录并继续下一天"
                ),
            )
        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        output = (
            "没有发现缺失的历史交易日。"
            if not dates
            else f"逐日补齐完成：共 {total} 天，成功 {total - failed_days} 天，失败 {failed_days} 天。"
        )
        _set_data_report_backfill_state(
            running=False,
            phase="failed" if failed_days else "complete",
            message=output,
            percent=100.0,
            completed_at=completed_at,
            current_date=None,
            error=("部分日期补齐失败，请查看逐日结果" if failed_days else None),
        )
        record_task_event({
            "action": "failed" if failed_days else "complete",
            "task_id": task_id,
            "label": COMMAND_LABELS["backfill_data_reports"],
            "category": "data",
            "source": "web",
            "detail": output,
            "duration_ms": int((dt.datetime.now() - started).total_seconds() * 1000),
            "failure_step": "逐日补齐" if failed_days else "",
            "error": "部分日期补齐失败" if failed_days else "",
        })
    except InterruptedError:
        message = "历史数据报告补齐任务已由用户终止"
        _set_data_report_backfill_state(
            running=False, phase="terminated", message=message,
            completed_at=dt.datetime.now().isoformat(timespec="seconds"),
            current_date=None, error=None, results=list(results),
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        _set_data_report_backfill_state(
            running=False,
            phase="failed",
            message="历史数据报告补齐任务异常中止",
            completed_at=dt.datetime.now().isoformat(timespec="seconds"),
            error=error,
        )
        record_task_event({
            "action": "failed", "task_id": task_id,
            "label": COMMAND_LABELS["backfill_data_reports"], "category": "data",
            "source": "web", "failure_step": "逐日补齐调度", "error": error,
        })
    finally:
        DATA_REPORT_BACKFILL_LOCK.release()


def start_data_report_backfill(task_id: str = "", selected_dates: list[str] | None = None) -> dict:
    if not DATA_REPORT_BACKFILL_LOCK.acquire(blocking=False):
        return {"ok": False, "status": 409, "error": "一键补齐数据报告任务正在运行"}
    selected_task_id = str(task_id or "").strip() or (
        f"backfill-data-reports-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    )
    missing_dates = missing_data_report_dates()
    allowed = {day.isoformat() for day in missing_dates}
    normalized_dates = list(dict.fromkeys(str(value).strip()[:10] for value in (selected_dates or []) if str(value).strip()[:10] in allowed))
    if selected_dates and not normalized_dates:
        DATA_REPORT_BACKFILL_LOCK.release()
        return {"ok": False, "status": 400, "error": "所选日期均不在当前缺口列表中"}
    thread = threading.Thread(
        target=_run_data_report_backfill,
        args=(selected_task_id, normalized_dates or None),
        name="data-report-backfill",
        daemon=True,
    )
    thread.start()
    return {"ok": True, "status": 202, "task_id": selected_task_id, "message": "逐日补齐任务已启动"}


def _scheduled_report_periods(trigger: str = "", schedule_key: str = "") -> tuple[str, ...]:
    """自动和人工完整更新统一生成日报、周报、月报。"""
    return REPORT_PERIODS


def _scheduled_window_end_defer_date(
    trigger: str = "",
    schedule_key: str = "",
    as_of_date: dt.date | None = None,
) -> dt.date | None:
    """只保留收盘完整更新，不再需要午间卖出窗口延后规则。"""
    return None


def execute_data_update(
    command: str = "update_all_data",
    trigger: str = "manual",
    schedule_key: str = "",
    task_id: str = "",
    db_path: Path | None = None,
    root: Path | None = None,
    runner=None,
    retry_failed_schedule: bool = False,
    auto_generate_reports: bool = True,
) -> dict:
    """串行执行数据更新；每个手工请求都会排队后独立执行一次。"""
    if command not in {"update_all_data", "update_history_cache", "update_market_snapshot"}:
        raise ValueError(f"unsupported data update command: {command}")
    selected_db = db_path or DB_PATH
    selected_root = root or ROOT
    selected_runner = runner or subprocess.run
    ensure_data_update_schema(selected_db)
    requested_at = dt.datetime.now().isoformat(timespec="seconds")
    run_id = f"data-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    history_task_id = str(task_id or "").strip() or f"data-update:{run_id}"
    normalized_schedule_key = str(schedule_key or "").strip() or None
    if normalized_schedule_key and retry_failed_schedule:
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.execute("""
                UPDATE data_update_runs
                SET schedule_key = NULL
                WHERE schedule_key = ? AND status = 'failed'
            """, (normalized_schedule_key,))
    try:
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.execute("""
                INSERT INTO data_update_runs (
                    run_id, command, trigger, schedule_key, requested_at, status
                ) VALUES (?, ?, ?, ?, ?, 'queued')
            """, (run_id, command, trigger, normalized_schedule_key, requested_at))
    except sqlite3.IntegrityError:
        return {
            "ok": True,
            "skipped": True,
            "output": f"定时更新 {normalized_schedule_key} 已经登记，本次不重复执行。",
            "schedule_key": normalized_schedule_key,
        }

    record_task_event({
        "action": "begin",
        "task_id": history_task_id,
        "label": COMMAND_LABELS.get(command, command),
        "category": "data",
        "source": "scheduler" if str(trigger).startswith("scheduled@") else "web",
        "detail": f"触发方式：{trigger}",
        "current_step": "等待数据更新执行锁",
    }, selected_db)

    is_manual = str(trigger).startswith("manual")
    if is_manual:
        with DATA_UPDATE_STATE_LOCK:
            DATA_UPDATE_STATE["waiting_manual"] = int(DATA_UPDATE_STATE.get("waiting_manual") or 0) + 1
    DATA_UPDATE_LOCK.acquire()
    if is_manual:
        with DATA_UPDATE_STATE_LOCK:
            DATA_UPDATE_STATE["waiting_manual"] = max(0, int(DATA_UPDATE_STATE.get("waiting_manual") or 0) - 1)

    started_at = dt.datetime.now().isoformat(timespec="seconds")
    with DATA_UPDATE_STATE_LOCK:
        DATA_UPDATE_STATE.update({
            "running": True,
            "command": command,
            "trigger": trigger,
            "requested_at": requested_at,
            "started_at": started_at,
            "completed_at": None,
            "last_error": None,
        })
    try:
        record_task_event({
            "action": "step", "task_id": history_task_id,
            "label": COMMAND_LABELS.get(command, command), "category": "data",
            "current_step": "检查缺失增量并写入本地数据库",
        }, selected_db)
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.execute(
                "UPDATE data_update_runs SET status = 'running', started_at = ? WHERE run_id = ?",
                (started_at, run_id),
            )
        update_command = list(COMMANDS[command])
        update_timeout = _data_update_config(selected_root).get(
            "timeout_seconds", DATA_UPDATE_TIMEOUT_SECONDS
        )
        if runner is None and selected_runner is ORIGINAL_SUBPROCESS_RUN:
            return_code, output = _run_task_subprocess(
                history_task_id, update_command, cwd=str(selected_root),
                timeout=update_timeout, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                db_path=selected_db,
            )
        else:
            proc = selected_runner(
                update_command, cwd=str(selected_root), text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=update_timeout, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            return_code = int(proc.returncode)
            output = str(proc.stdout or "")[-20000:]
        output = str(output or "")[-20000:]
        ok = return_code == 0
        error = None if ok else (output[-2000:] or f"return code {return_code}")
        validation_update = None
        validation_error = None
        auto_reports = None
        portfolio_refresh = None
        email_delivery = None
        if ok and command != "update_market_snapshot":
            defer_window_end_date = _scheduled_window_end_defer_date(
                trigger,
                normalized_schedule_key or "",
            )
            production_incremental_update = (
                auto_generate_reports
                and command == "update_all_data"
                and runner is None
                and selected_root.resolve() == ROOT.resolve()
                and selected_db.resolve() == DB_PATH.resolve()
            )
            if production_incremental_update:
                if _task_cancelled(history_task_id):
                    raise InterruptedError("任务已被用户终止")
                report_periods = _scheduled_report_periods(trigger, normalized_schedule_key or "")
                report_period_text = "、".join(
                    REPORT_PERIOD_LABELS[period] for period in report_periods
                )
                record_task_event({
                    "action": "step",
                    "task_id": history_task_id,
                    "label": COMMAND_LABELS.get(command, command),
                    "category": "data",
                    "current_step": f"数据已更新，自动生成{report_period_text}",
                }, selected_db)
                auto_reports = generate_all_reports(
                    task_id=f"{history_task_id}:reports",
                    source="scheduler" if str(trigger).startswith("scheduled@") else "web",
                    detail_prefix="检查并更新增量数据完成后自动执行",
                    periods=report_periods,
                )
                if _task_cancelled(history_task_id):
                    raise InterruptedError("任务已被用户终止")
                record_task_event({
                    "action": "step",
                    "task_id": history_task_id,
                    "label": COMMAND_LABELS.get(command, command),
                    "category": "data",
                    "current_step": "报告已生成，自动更新今日组合与模拟成交明细",
                }, selected_db)
                portfolio_refresh = refresh_portfolio_validation_after_reports(
                    selected_root,
                    selected_db,
                    report_result=auto_reports,
                    task_id=f"{history_task_id}:portfolio",
                    source="scheduler" if str(trigger).startswith("scheduled@") else "web",
                    defer_window_end_date=defer_window_end_date,
                )
                if _task_cancelled(history_task_id):
                    raise InterruptedError("任务已被用户终止")
                validation_update = portfolio_refresh.get("validation_update")
                validation_error = portfolio_refresh.get("validation_error") or None
                if str(trigger).startswith("scheduled@"):
                    match = re.search(r"scheduled@(\d{2}:\d{2})", str(trigger or ""))
                    session = "noon" if match and match.group(1).startswith("12:") else "evening"
                    email_delivery = send_email_notification(
                        selected_root,
                        selected_db,
                        session=session,
                        generated_reports=(auto_reports or {}).get("reports", []),
                        portfolio_refresh=portfolio_refresh,
                        batch_key=normalized_schedule_key or "",
                    )
            elif command != "update_market_snapshot":
                try:
                    validation_update = update_portfolio_validation(
                        selected_root,
                        selected_db,
                        defer_window_end_date=defer_window_end_date,
                    )
                except Exception as exc:
                    validation_error = f"{type(exc).__name__}: {exc}"
        if (
            ok
            and command == "update_history_cache"
            and str(trigger).startswith("scheduled@20:30")
        ):
            email_delivery = send_email_notification(
                selected_root,
                selected_db,
                session="evening",
                generated_reports=latest_report_entries(selected_root),
                portfolio_refresh=latest_portfolio_refresh(selected_db),
                batch_key=normalized_schedule_key or "",
            )
        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.execute("""
                UPDATE data_update_runs
                SET completed_at = ?, status = ?, return_code = ?, output = ?, error = ?
                WHERE run_id = ?
            """, (completed_at, "complete" if ok else "failed", return_code, output, error, run_id))
        with DATA_UPDATE_STATE_LOCK:
            DATA_UPDATE_STATE.update({
                "running": False,
                "completed_at": completed_at,
                "last_success_at": completed_at if ok else DATA_UPDATE_STATE.get("last_success_at"),
                "last_error": error,
            })
        record_task_event({
            "action": "complete" if ok else "failed",
            "task_id": history_task_id,
            "label": COMMAND_LABELS.get(command, command),
            "category": "data",
            "source": "scheduler" if str(trigger).startswith("scheduled@") else "web",
            "detail": output or ("数据更新完成" if ok else "数据更新失败"),
            "failure_step": "检查缺失增量并写入本地数据库" if not ok else "",
            "error": error or "",
        }, selected_db)
        return {
            "ok": ok,
            "output": output or ("数据更新完成" if ok else "数据更新失败"),
            "run_id": run_id,
            "command": command,
            "trigger": trigger,
            "requested_at": requested_at,
            "started_at": started_at,
            "completed_at": completed_at,
            "portfolio_validation": validation_update,
            "portfolio_validation_error": validation_error,
            "portfolio_refresh": portfolio_refresh,
            "auto_reports": auto_reports,
            "email_delivery": email_delivery,
        }
    except subprocess.TimeoutExpired as exc:
        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        partial_output = str(exc.stdout or "")[-20000:]
        error = (
            f"数据更新超过 {max(1, int(update_timeout // 3600))} 小时，已终止本批任务。"
            "通常是行情源响应缓慢或限流；已保留子进程最后输出，下一轮会按缓存状态继续。"
        )
        if partial_output:
            error = f"{error}\n最后进度：\n{partial_output[-8000:]}"
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.execute(
                "UPDATE data_update_runs SET completed_at = ?, status = 'failed', return_code = 124, output = ?, error = ? WHERE run_id = ?",
                (completed_at, partial_output, error, run_id),
            )
        with DATA_UPDATE_STATE_LOCK:
            DATA_UPDATE_STATE.update({"running": False, "completed_at": completed_at, "last_error": error})
        record_task_event({
            "action": "failed", "task_id": history_task_id,
            "label": COMMAND_LABELS.get(command, command), "category": "data",
            "detail": error, "failure_step": "执行数据更新", "error": error,
        }, selected_db)
        return {
            "ok": False, "output": error, "run_id": run_id, "command": command,
            "trigger": trigger, "requested_at": requested_at,
            "started_at": started_at, "completed_at": completed_at,
        }
    except Exception as exc:
        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        error = f"{type(exc).__name__}: {exc}"
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.execute("""
                UPDATE data_update_runs
                SET completed_at = ?, status = 'failed', error = ?
                WHERE run_id = ?
            """, (completed_at, error, run_id))
        with DATA_UPDATE_STATE_LOCK:
            DATA_UPDATE_STATE.update({
                "running": False,
                "completed_at": completed_at,
                "last_error": error,
            })
        record_task_event({
            "action": "failed", "task_id": history_task_id,
            "label": COMMAND_LABELS.get(command, command), "category": "data",
            "detail": error, "failure_step": "执行数据更新", "error": error,
        }, selected_db)
        return {
            "ok": False,
            "output": error,
            "run_id": run_id,
            "command": command,
            "trigger": trigger,
            "requested_at": requested_at,
            "started_at": started_at,
            "completed_at": completed_at,
        }
    finally:
        DATA_UPDATE_LOCK.release()



def _cycle_revalidation_result_summary(data_update: dict, training: dict) -> dict:
    validation_rows = 0
    usable_models = 0
    validated_cycles = 0
    usable_cycles = 0
    for cycle in training.get("cycles") or []:
        validated_cycles += 1
        models = cycle.get("models") or []
        validation_rows += max((int(row.get("validation_rows") or 0) for row in models), default=0)
        usable_models += sum(1 for row in models if row.get("is_usable"))
        if any(row.get("is_usable") for row in models):
            usable_cycles += 1
    promotion = training.get("promotion") if isinstance(training.get("promotion"), dict) else {}
    decisions = promotion.get("decisions") if isinstance(promotion.get("decisions"), list) else []
    promoted_cycles = sum(
        1 for row in decisions
        if str((row or {}).get("status") or "") in {"晋级上线", "首次上线"}
    )
    if promotion.get("promoted_any"):
        conclusion = f"{promoted_cycles or usable_cycles} 个周期模型通过验证并更新"
    elif usable_models:
        conclusion = "周期模型重新验证完成，现役版本继续保留"
    else:
        conclusion = "周期模型重新验证完成，本轮没有模型通过质量门槛"
    return {
        "data_update_run_id": data_update.get("run_id"),
        "data_updated_at": data_update.get("completed_at"),
        "training_run_id": training.get("training_run_id"),
        "data_through": training.get("data_end"),
        "validated_cycles": validated_cycles,
        "usable_cycles": usable_cycles,
        "validation_rows": validation_rows,
        "usable_models": usable_models,
        "conclusion": conclusion,
        "promotion": promotion,
        "output_dir": training.get("output_dir"),
    }


def _full_cycle_revalidation_config(root: Path, raw_config: dict | None = None) -> dict:
    """构造一键重新验证专用的全量周期训练配置。"""
    config = load_cycle_config(root, raw_config)
    config.update({
        # “数据更新并重新验证”不是实验室里的抽样训练：固定覆盖全部候选模型、
        # 短中长周期、正式个股池与 ETF 池，并使用引擎允许的最大样本上限。
        "models": list(CYCLE_MODEL_LABELS),
        "cycles": list(CYCLE_LABELS),
        "asset_types": ["stock", "etf"],
        "stock_sample_size": 0,
        "etf_sample_size": 0,
        "max_training_rows": FULL_TRAINING_MAX_ROWS,
        "max_validation_rows": FULL_VALIDATION_MAX_ROWS,
        "random_validation_cutoffs": False,
        "evaluation_only": False,
        "training_scope": "full",
    })
    return validate_cycle_training_config(config)


def start_cycle_data_revalidation(
    raw_config: dict | None = None,
    task_id: str = "",
    root: Path | None = None,
    db_path: Path | None = None,
) -> dict:
    """补齐缺失增量后，使用本地完整历史数据和全量配置重新训练并验证周期顶底模型。"""
    selected_root = Path(root or ROOT).resolve()
    selected_db = Path(
        db_path
        or (DB_PATH if selected_root == ROOT.resolve() else selected_root / "data" / "quant_data.sqlite")
    ).resolve()
    config = _full_cycle_revalidation_config(selected_root, raw_config)

    if not CYCLE_DATA_REVALIDATION_RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "status": 409, "error": "已有周期顶底数据更新并重新验证任务正在运行，请等待当前任务完成"}
    if not CYCLE_TRAINING_RUN_LOCK.acquire(blocking=False):
        CYCLE_DATA_REVALIDATION_RUN_LOCK.release()
        return {"ok": False, "status": 409, "error": "已有周期顶底训练正在运行，请等待当前训练完成"}

    started_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    history_task_id = str(task_id or "").strip() or f"cycle-revalidate-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    label = "数据更新并重新验证周期顶底模型"
    _update_cycle_data_revalidation_state({
        "running": True,
        "phase": "updating_data",
        "message": "正在检查正式名单、行情、历史日线和辅助数据，只补齐缺失增量并写入数据库",
        "percent": 2.0,
        "started_at": started_at,
        "completed_at": None,
        "task_id": history_task_id,
        "data_update_run_id": None,
        "training_run_id": None,
        "error": None,
        "config": config,
        "result": None,
    })
    try:
        record_task_event({
            "action": "begin",
            "task_id": history_task_id,
            "label": label,
            "category": "training",
            "source": "web",
            "detail": "先检查并补齐最新增量数据，成功后使用本地完整历史数据训练全部周期模型，并验证短中长周期、个股和 ETF",
            "current_step": "正在检查并补齐缺失增量数据",
        }, selected_db)
    except Exception as exc:
        _update_cycle_data_revalidation_state({
            "running": False,
            "phase": "error",
            "message": "数据更新并重新验证启动失败",
            "percent": 100.0,
            "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": f"{type(exc).__name__}: {exc}",
        })
        CYCLE_TRAINING_RUN_LOCK.release()
        CYCLE_DATA_REVALIDATION_RUN_LOCK.release()
        raise

    def fail_combined_task(message: str, error: str, result: dict | None = None) -> None:
        completed_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_cycle_data_revalidation_state({
            "running": False,
            "phase": "error",
            "message": message,
            "percent": 100.0,
            "completed_at": completed_at,
            "error": error,
            "result": result,
        })
        record_task_event({
            "action": "failed",
            "task_id": history_task_id,
            "label": label,
            "category": "training",
            "detail": error,
            "failure_step": message,
            "error": error,
        }, selected_db)

    def worker() -> None:
        try:
            data_result = execute_data_update(
                command="update_all_data",
                trigger="manual_cycle_revalidation",
                task_id=f"{history_task_id}:data",
                db_path=selected_db,
                root=selected_root,
                auto_generate_reports=False,
            )
            data_run_id = str(data_result.get("run_id") or "")
            _update_cycle_data_revalidation_state({"data_update_run_id": data_run_id or None})
            if not data_result.get("ok"):
                data_error = str(data_result.get("output") or data_result.get("error") or "最新数据更新失败")
                fail_combined_task(
                    "增量数据检查未完成，未启动周期顶底模型训练与验证",
                    data_error,
                    {"data_update_run_id": data_run_id or None},
                )
                return

            _update_cycle_data_revalidation_state({
                "phase": "preparing_training",
                "message": "最新增量数据已检查并入库，正在用本地完整历史数据准备全部周期模型的训练和时序验证",
                "percent": 20.0,
            })
            record_task_event({
                "action": "step",
                "task_id": history_task_id,
                "label": label,
                "category": "training",
                "current_step": "最新增量数据已入库，开始使用本地完整历史数据训练全部周期模型、短中长周期、个股和 ETF",
            }, selected_db)
            _, training_history_task_id = _begin_cycle_training(
                config,
                task_id=f"{history_task_id}:training",
                db_path=selected_db,
            )

            def sync_training_progress(values: dict) -> None:
                training_percent = max(0.0, min(100.0, float(values.get("percent") or 0.0)))
                message = str(values.get("message") or "正在重新训练并验证周期顶底模型")
                update = {
                    "phase": "training",
                    "message": f"最新增量数据已入库，{message}",
                    "percent": 20.0 + training_percent * 0.8,
                }
                if values.get("training_run_id"):
                    update["training_run_id"] = values.get("training_run_id")
                _update_cycle_data_revalidation_state(update)
                record_task_event({
                    "action": "step",
                    "task_id": history_task_id,
                    "label": label,
                    "category": "training",
                    "current_step": update["message"],
                }, selected_db)

            training_outcome = _execute_cycle_training(
                selected_root,
                selected_db,
                config,
                training_history_task_id,
                progress_hook=sync_training_progress,
            )
            if not training_outcome.get("ok"):
                fail_combined_task(
                    "最新增量数据已入库，但周期顶底模型训练与验证失败",
                    str(training_outcome.get("error") or "周期顶底训练失败"),
                    {"data_update_run_id": data_run_id or None},
                )
                return

            training_result = training_outcome.get("result") or {}
            summary = _cycle_revalidation_result_summary(data_result, training_result)
            completed_at = training_outcome.get("completed_at") or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            detail_parts = ["最新增量数据已入库，全部周期顶底模型重新训练和时序验证已完成"]
            if summary.get("data_through"):
                detail_parts.append(f"数据截止 {summary['data_through']}")
            if summary.get("training_run_id"):
                detail_parts.append(f"训练编号 {summary['training_run_id']}")
            if summary.get("validated_cycles"):
                detail_parts.append(f"验证周期 {summary['validated_cycles']} 个")
            if summary.get("validation_rows"):
                detail_parts.append(f"验证样本 {summary['validation_rows']} 条")
            if summary.get("conclusion"):
                detail_parts.append(summary["conclusion"])
            _update_cycle_data_revalidation_state({
                "running": False,
                "phase": "complete",
                "message": "增量数据检查、全部周期顶底模型训练和时序验证已完成",
                "percent": 100.0,
                "completed_at": completed_at,
                "data_update_run_id": data_run_id or None,
                "training_run_id": training_result.get("training_run_id"),
                "error": None,
                "result": summary,
            })
            record_task_event({
                "action": "complete",
                "task_id": history_task_id,
                "label": label,
                "category": "training",
                "detail": "；".join(detail_parts),
                "current_step": "数据更新和周期顶底模型重新验证已完成",
            }, selected_db)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            try:
                fail_combined_task("周期顶底数据更新并重新验证运行失败", error)
            except Exception:
                _update_cycle_data_revalidation_state({
                    "running": False,
                    "phase": "error",
                    "message": "周期顶底数据更新并重新验证运行失败",
                    "percent": 100.0,
                    "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "error": error,
                })
        finally:
            CYCLE_TRAINING_RUN_LOCK.release()
            CYCLE_DATA_REVALIDATION_RUN_LOCK.release()

    try:
        thread = threading.Thread(target=worker, name="cycle-data-revalidation", daemon=True)
        thread.start()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        try:
            fail_combined_task("数据更新并重新验证启动失败", error)
        finally:
            CYCLE_TRAINING_RUN_LOCK.release()
            CYCLE_DATA_REVALIDATION_RUN_LOCK.release()
        return {"ok": False, "status": 500, "error": error}

    return {
        "ok": True,
        "started": True,
        "started_at": started_at,
        "task_id": history_task_id,
        "config": config,
        "message": "增量数据检查与全部周期顶底模型训练验证已在后台启动",
    }

def _ml_revalidation_result_summary(data_update: dict, training: dict) -> dict:
    validation_rows = 0
    usable_models = 0
    for period in training.get("periods") or []:
        models = period.get("models") or []
        period_validation_rows = [int(row.get("validation_rows") or 0) for row in models]
        validation_rows += max(period_validation_rows, default=0)
        usable_models += sum(1 for row in models if row.get("is_usable"))
    promotion = training.get("promotion") if isinstance(training.get("promotion"), dict) else {}
    conclusion = str(
        promotion.get("calibrator_status")
        or promotion.get("reason")
        or ("新模型已通过验证并更新" if promotion.get("promoted_any") else "模型验证已完成")
    )
    return {
        "data_update_run_id": data_update.get("run_id"),
        "data_updated_at": data_update.get("completed_at"),
        "training_run_id": training.get("training_run_id"),
        "data_through": training.get("data_end"),
        "validation_rows": validation_rows,
        "usable_models": usable_models,
        "conclusion": conclusion,
        "promotion": promotion,
        "output_dir": training.get("output_dir"),
    }


def _full_ml_revalidation_config(root: Path, raw_config: dict | None = None) -> dict:
    """构造一键重新验证专用的全量机器学习配置。"""
    config = load_ml_config(root, raw_config)
    config.update({
        # 一键重新验证固定执行全部已注册模型和日/周/月周期，不能被页面旧值
        # 或快速实验参数缩成小样本。500000/200000 与命令行 --full-sample 一致。
        "models": list(MODEL_LABELS),
        "periods": list(PERIOD_HORIZONS),
        "max_training_rows": FULL_TRAINING_MAX_ROWS,
        "max_validation_rows": FULL_VALIDATION_MAX_ROWS,
        "random_validation_cutoffs": False,
        "evaluation_only": False,
        "training_scope": "full",
    })
    return validate_ml_training_config(config)


def start_ml_data_revalidation(
    raw_config: dict | None = None,
    task_id: str = "",
    root: Path | None = None,
    db_path: Path | None = None,
) -> dict:
    """补齐缺失增量后，使用本地完整历史数据和全量配置重新训练并验证机器学习模型。"""
    selected_root = Path(root or ROOT).resolve()
    selected_db = Path(
        db_path
        or (DB_PATH if selected_root == ROOT.resolve() else selected_root / "data" / "quant_data.sqlite")
    ).resolve()
    config = _full_ml_revalidation_config(selected_root, raw_config)

    if not ML_DATA_REVALIDATION_RUN_LOCK.acquire(blocking=False):
        return {"ok": False, "status": 409, "error": "已有数据更新并重新验证任务正在运行，请等待当前任务完成"}
    if not ML_TRAINING_RUN_LOCK.acquire(blocking=False):
        ML_DATA_REVALIDATION_RUN_LOCK.release()
        return {"ok": False, "status": 409, "error": "已有机器学习训练正在运行，请等待当前训练完成"}

    started_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    history_task_id = str(task_id or "").strip() or f"ml-revalidate-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    label = "数据更新并重新验证机器学习模型"
    _update_ml_data_revalidation_state({
        "running": True,
        "phase": "updating_data",
        "message": "正在检查正式名单、行情、历史日线和辅助数据，只补齐缺失增量并写入数据库",
        "percent": 2.0,
        "started_at": started_at,
        "completed_at": None,
        "task_id": history_task_id,
        "data_update_run_id": None,
        "training_run_id": None,
        "error": None,
        "config": config,
        "result": None,
    })
    try:
        record_task_event({
            "action": "begin",
            "task_id": history_task_id,
            "label": label,
            "category": "training",
            "source": "web",
            "detail": "先检查并补齐最新增量数据，成功后使用本地完整历史数据训练全部模型，并进行日报/周报/月报时序验证",
            "current_step": "正在检查并补齐缺失增量数据",
        }, selected_db)
    except Exception as exc:
        _update_ml_data_revalidation_state({
            "running": False,
            "phase": "error",
            "message": "数据更新并重新验证启动失败",
            "percent": 100.0,
            "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": f"{type(exc).__name__}: {exc}",
        })
        ML_TRAINING_RUN_LOCK.release()
        ML_DATA_REVALIDATION_RUN_LOCK.release()
        raise

    def fail_combined_task(message: str, error: str, result: dict | None = None) -> None:
        completed_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _update_ml_data_revalidation_state({
            "running": False,
            "phase": "error",
            "message": message,
            "percent": 100.0,
            "completed_at": completed_at,
            "error": error,
            "result": result,
        })
        record_task_event({
            "action": "failed",
            "task_id": history_task_id,
            "label": label,
            "category": "training",
            "detail": error,
            "failure_step": message,
            "error": error,
        }, selected_db)

    def worker() -> None:
        try:
            data_result = execute_data_update(
                command="update_all_data",
                trigger="manual_ml_revalidation",
                task_id=f"{history_task_id}:data",
                db_path=selected_db,
                root=selected_root,
                auto_generate_reports=False,
            )
            data_run_id = str(data_result.get("run_id") or "")
            _update_ml_data_revalidation_state({"data_update_run_id": data_run_id or None})
            if not data_result.get("ok"):
                data_error = str(data_result.get("output") or data_result.get("error") or "最新数据更新失败")
                fail_combined_task(
                    "增量数据检查未完成，未启动机器学习训练与验证",
                    data_error,
                    {"data_update_run_id": data_run_id or None},
                )
                return

            _update_ml_data_revalidation_state({
                "phase": "preparing_training",
                "message": "最新增量数据已检查并入库，正在用本地完整历史数据准备全部模型和全部报告周期的训练与时序验证",
                "percent": 20.0,
            })
            record_task_event({
                "action": "step",
                "task_id": history_task_id,
                "label": label,
                "category": "training",
                "current_step": "最新增量数据已入库，开始使用本地完整历史数据训练全部模型和日报/周报/月报",
            }, selected_db)
            _, training_history_task_id = _begin_ml_training(
                config,
                automatic=False,
                task_id=f"{history_task_id}:training",
                db_path=selected_db,
            )

            def sync_training_progress(values: dict) -> None:
                training_percent = max(0.0, min(100.0, float(values.get("percent") or 0.0)))
                message = str(values.get("message") or "正在重新训练并验证机器学习模型")
                update = {
                    "phase": "training",
                    "message": f"最新增量数据已入库，{message}",
                    "percent": 20.0 + training_percent * 0.8,
                }
                if values.get("training_run_id"):
                    update["training_run_id"] = values.get("training_run_id")
                _update_ml_data_revalidation_state(update)
                record_task_event({
                    "action": "step",
                    "task_id": history_task_id,
                    "label": label,
                    "category": "training",
                    "current_step": update["message"],
                }, selected_db)

            training_outcome = _execute_ml_training(
                selected_root,
                selected_db,
                config,
                training_history_task_id,
                progress_hook=sync_training_progress,
            )
            if not training_outcome.get("ok"):
                fail_combined_task(
                    "最新增量数据已入库，但机器学习模型训练与验证失败",
                    str(training_outcome.get("error") or "机器学习训练失败"),
                    {"data_update_run_id": data_run_id or None},
                )
                return

            training_result = training_outcome.get("result") or {}
            summary = _ml_revalidation_result_summary(data_result, training_result)
            completed_at = training_outcome.get("completed_at") or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            detail_parts = ["最新增量数据已入库，全部机器学习模型和报告周期的训练与时序验证已完成"]
            if summary.get("data_through"):
                detail_parts.append(f"数据截止 {summary['data_through']}")
            if summary.get("training_run_id"):
                detail_parts.append(f"训练编号 {summary['training_run_id']}")
            if summary.get("validation_rows"):
                detail_parts.append(f"验证样本 {summary['validation_rows']} 条")
            if summary.get("conclusion"):
                detail_parts.append(summary["conclusion"])
            detail = "；".join(detail_parts)
            _update_ml_data_revalidation_state({
                "running": False,
                "phase": "complete",
                "message": "增量数据检查、全部模型训练和时序验证已完成",
                "percent": 100.0,
                "completed_at": completed_at,
                "data_update_run_id": data_run_id or None,
                "training_run_id": training_result.get("training_run_id"),
                "error": None,
                "result": summary,
            })
            record_task_event({
                "action": "complete",
                "task_id": history_task_id,
                "label": label,
                "category": "training",
                "detail": detail,
                "current_step": "数据更新和模型重新验证已完成",
            }, selected_db)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            try:
                fail_combined_task("数据更新并重新验证运行失败", error)
            except Exception:
                _update_ml_data_revalidation_state({
                    "running": False,
                    "phase": "error",
                    "message": "数据更新并重新验证运行失败",
                    "percent": 100.0,
                    "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "error": error,
                })
        finally:
            ML_TRAINING_RUN_LOCK.release()
            ML_DATA_REVALIDATION_RUN_LOCK.release()

    try:
        thread = threading.Thread(target=worker, name="ml-data-revalidation", daemon=True)
        thread.start()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        try:
            fail_combined_task("数据更新并重新验证启动失败", error)
        finally:
            ML_TRAINING_RUN_LOCK.release()
            ML_DATA_REVALIDATION_RUN_LOCK.release()
        return {"ok": False, "status": 500, "error": error}

    return {
        "ok": True,
        "started": True,
        "started_at": started_at,
        "task_id": history_task_id,
        "config": config,
        "message": "增量数据检查与全部机器学习模型训练验证已在后台启动",
    }


def data_update_status_payload(db_path: Path | None = None, root: Path | None = None) -> dict:
    selected_root = root or ROOT
    selected_db = db_path or DB_PATH
    config = _data_update_config(selected_root)
    ensure_data_update_schema(selected_db)
    with DATA_UPDATE_STATE_LOCK:
        state = dict(DATA_UPDATE_STATE)
    summary_path = selected_root / "data" / "data_update_summary.json"
    try:
        update_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(update_summary, dict):
            update_summary = {}
    except Exception:
        update_summary = {}
    recent = []
    portfolio_refresh_at = None
    with sqlite3.connect(selected_db, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        recent = [dict(row) for row in conn.execute("""
            SELECT run_id, command, trigger, schedule_key, requested_at, started_at,
                   completed_at, status, return_code, error
            FROM data_update_runs
            ORDER BY requested_at DESC, run_id DESC
            LIMIT 10
        """).fetchall()]
        validation_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'portfolio_validation_updates'"
        ).fetchone()
        if validation_table:
            latest_validation = conn.execute(
                "SELECT created_at FROM portfolio_validation_updates ORDER BY created_at DESC, update_id DESC LIMIT 1"
            ).fetchone()
            portfolio_refresh_at = latest_validation["created_at"] if latest_validation else None
    last_success = next((row for row in recent if row.get("status") == "complete"), None)
    if not state.get("last_success_at") and last_success:
        state["last_success_at"] = last_success.get("completed_at")
    catchup_batches = _startup_catchup_batches(
        config,
        selected_db,
        dt.datetime.now(config["timezone"]),
    )
    return {
        **state,
        "enabled": config["enabled"],
        "times": config["times"],
        "snapshot_times": config.get("snapshot_times", []),
        "history_retry_times": config.get("history_retry_times", []),
        "timezone": config["timezone_name"],
        "weekdays_only": config["weekdays_only"],
        "next_scheduled_at": _next_scheduled_data_update(config),
        "catchup_pending_count": len(catchup_batches),
        "catchup_schedule_keys": [batch["schedule_key"] for batch in catchup_batches],
        "portfolio_refresh_at": portfolio_refresh_at,
        "target_trade_date": update_summary.get("target_trade_date", ""),
        # 将“实时快照时间”和“历史日 K 截止日”分开返回，避免页面把
        # 免费历史源尚未发布当日 OHLC 误显示成实时行情未更新。
        "snapshot_summary": update_summary.get("snapshots") or update_summary.get("list_refresh", {}),
        "file_times": update_summary.get("file_times", {}),
        "incremental_summary": update_summary.get("incremental_summary", {}),
        "auxiliary_summary": update_summary.get("auxiliary", {}),
        "fundamental_summary": update_summary.get("fundamentals", {}),
        "last_update_summary_ok": update_summary.get("ok"),
        "last_update_summary_errors": update_summary.get("errors", []),
        "last_update_summary_at": update_summary.get("generated_at", ""),
        "recent_runs": recent,
    }


def _data_update_scheduler_loop(root: Path | None = None, db_path: Path | None = None) -> None:
    selected_root = root or ROOT
    selected_db = db_path or DB_PATH
    first_cycle = True
    while not DATA_UPDATE_SCHEDULER_STOP.is_set():
        try:
            config = _data_update_config(selected_root)
            now = dt.datetime.now(config["timezone"])
            eligible_day = not config["weekdays_only"] or now.weekday() < 5
            due_batches: list[dict] = []
            if config["enabled"] and eligible_day:
                current_time = now.strftime("%H:%M")
                if current_time in config.get("snapshot_times", []):
                    due_batches.append({
                        "time": current_time,
                        "schedule_key": f"{now.date().isoformat()}@{current_time}@snapshot",
                        "trigger": f"scheduled@{current_time}/snapshot",
                        "command": "update_market_snapshot",
                        "retry_failed_schedule": False,
                    })
                elif current_time in config.get("history_retry_times", []):
                    due_batches.append({
                        "time": current_time,
                        "schedule_key": f"{now.date().isoformat()}@{current_time}@history",
                        "trigger": f"scheduled@{current_time}/history-retry",
                        "command": "update_history_cache",
                        "retry_failed_schedule": False,
                    })
                elif current_time in config["times"]:
                    due_batches.append({
                        "time": current_time,
                        "schedule_key": f"{now.date().isoformat()}@{current_time}",
                        "trigger": f"scheduled@{current_time}",
                        "command": "update_all_data",
                        "retry_failed_schedule": False,
                    })
            if first_cycle and config["enabled"] and config["run_missed_after_start"]:
                catchups = _startup_catchup_batches(config, selected_db, now)
                if catchups:
                    due_batches = [
                        {
                            **catchup,
                            "trigger": f"scheduled@{catchup['time']}/startup-catchup",
                            "auto_generate_reports": index == len(catchups) - 1,
                        }
                        for index, catchup in enumerate(catchups)
                    ]
            if config["enabled"] and not due_batches:
                failed_retry = _failed_schedule_retry_batch(config, selected_db, now)
                if failed_retry:
                    due_batches.append(failed_retry)
            if due_batches:
                thread = threading.Thread(
                    target=_execute_scheduled_update_batches,
                    args=(due_batches, selected_root, selected_db),
                    name="scheduled-data-update-batches",
                    daemon=True,
                )
                thread.start()
        except Exception as exc:
            with DATA_UPDATE_STATE_LOCK:
                DATA_UPDATE_STATE["last_error"] = f"调度器：{type(exc).__name__}: {exc}"
        first_cycle = False
        DATA_UPDATE_SCHEDULER_STOP.wait(15)


def start_data_update_scheduler(root: Path | None = None, db_path: Path | None = None) -> threading.Thread:
    DATA_UPDATE_SCHEDULER_STOP.clear()
    thread = threading.Thread(
        target=_data_update_scheduler_loop,
        kwargs={"root": root or ROOT, "db_path": db_path or DB_PATH},
        name="daily-data-update-scheduler",
        daemon=True,
    )
    thread.start()
    return thread


def _freshness_time(value) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    if getattr(parsed, "tzinfo", None) is not None:
        parsed = parsed.tz_localize(None)
    return parsed


def _expected_quote_date(now: dt.datetime, root: Path | None = None) -> dt.date:
    """返回页面应看到的最近行情日，优先使用已确认的 A 股交易日历。"""
    date = now.date()
    if now.weekday() < 5 and now.time() >= dt.time(9, 45):
        fallback = date
    else:
        fallback = date - dt.timedelta(days=1)
        while fallback.weekday() >= 5:
            fallback -= dt.timedelta(days=1)

    if root is None:
        return fallback
    selected_root = Path(root)
    calendar_path = selected_root / "data" / "cache" / "calendar" / "trade_dates.csv"
    state_path = selected_root / "data" / "cache" / "update_meta" / "trade_calendar.json"
    try:
        frame = pd.read_csv(calendar_path)
    except Exception:
        return fallback
    date_column = next(
        (column for column in ("trade_date", "日期", "date") if column in frame.columns),
        None,
    )
    if date_column is None:
        return fallback
    dates = sorted({
        value
        for raw in frame[date_column].tolist()
        if (value := parse_date_value(raw)) is not None
    })
    if not dates:
        return fallback
    coverage = parse_date_value(read_json(state_path).get("last_checked_through"))
    # last_checked_through 证明“该日期不在开市日列表”确实是休市，而不是日历
    # 文件太旧。若日历本身含有更晚开市日，也同样能证明已经覆盖 fallback。
    if not ((coverage is not None and coverage >= fallback) or dates[-1] >= fallback):
        return fallback
    eligible = [value for value in dates if value <= fallback]
    return eligible[-1] if eligible else fallback


def _freshness_item(
    key: str,
    label: str,
    category: str,
    updated_at: pd.Timestamp | None,
    stale: bool,
    message: str,
    action: str,
    missing: bool = False,
) -> dict:
    status = "missing" if missing else ("stale" if stale else "fresh")
    return {
        "key": key,
        "label": label,
        "category": category,
        "status": status,
        "severity": "danger" if status in {"missing", "stale"} else "ok",
        "updated_at": updated_at.strftime("%Y-%m-%d %H:%M:%S") if updated_at is not None else "",
        "message": message,
        "action": action,
    }


def _latest_complete_data_update(db_path: Path | None = None) -> dict | None:
    selected_db = db_path or DB_PATH
    if not selected_db.exists():
        return None
    try:
        ensure_data_update_schema(selected_db)
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("""
                SELECT run_id, command, trigger, completed_at
                FROM data_update_runs
                WHERE status = 'complete'
                ORDER BY completed_at DESC, requested_at DESC
                LIMIT 1
            """).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def _latest_failed_data_update(db_path: Path | None = None) -> dict | None:
    selected_db = db_path or DB_PATH
    if not selected_db.exists():
        return None
    try:
        ensure_data_update_schema(selected_db)
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("""
                SELECT run_id, command, trigger, completed_at, error
                FROM data_update_runs
                WHERE status = 'failed'
                ORDER BY completed_at DESC, requested_at DESC
                LIMIT 1
            """).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def _latest_complete_ml_training(db_path: Path | None = None) -> dict | None:
    selected_db = Path(db_path or DB_PATH)
    if not selected_db.exists():
        return None
    try:
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ml_training_runs'"
            ).fetchone()
            if not table:
                return None
            row = conn.execute("""
                SELECT training_run_id, completed_at
                FROM ml_training_runs
                WHERE status = 'complete' AND completed_at IS NOT NULL
                ORDER BY completed_at DESC, created_at DESC
                LIMIT 1
            """).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def _latest_complete_cycle_training(db_path: Path | None = None) -> dict | None:
    selected_db = Path(db_path or DB_PATH)
    if not selected_db.exists():
        return None
    try:
        with sqlite3.connect(selected_db, timeout=30) as conn:
            conn.row_factory = sqlite3.Row
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cycle_training_runs'"
            ).fetchone()
            if not table:
                return None
            row = conn.execute("""
                SELECT training_run_id, completed_at
                FROM cycle_training_runs
                WHERE status = 'complete' AND completed_at IS NOT NULL
                ORDER BY completed_at DESC, created_at DESC
                LIMIT 1
            """).fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def _file_mtime(path: Path) -> pd.Timestamp | None:
    return pd.Timestamp.fromtimestamp(path.stat().st_mtime) if path.exists() else None


def _csv_latest_time(path: Path, date_columns: list[str], time_columns: list[str] | None = None) -> pd.Timestamp | None:
    if not path.exists():
        return None
    try:
        sample = pd.read_csv(path, nrows=500)
    except Exception:
        return None
    for column in time_columns or []:
        if column in sample.columns:
            parsed = pd.to_datetime(sample[column], errors="coerce")
            parsed = parsed.dropna()
            if not parsed.empty:
                return _freshness_time(parsed.max())
    for column in date_columns:
        if column in sample.columns:
            parsed = pd.to_datetime(sample[column], errors="coerce")
            parsed = parsed.dropna()
            if not parsed.empty:
                return _freshness_time(parsed.max())
    return None


def _update_aware_stale_message(
    label: str,
    updated: pd.Timestamp | None,
    expected_date: dt.date,
    last_update: dict | None,
    default_missing: str,
) -> tuple[bool, str, bool]:
    stale = updated is None or updated.date() < expected_date
    if updated is None:
        return stale, default_missing, False
    completed_at = _freshness_time((last_update or {}).get("completed_at"))
    if stale and completed_at is not None and completed_at.date() >= expected_date:
        return (
            stale,
            f"最近一次增量检查已完成于 {completed_at.strftime('%Y-%m-%d %H:%M:%S')}，但{label}文件仍停在 {updated.strftime('%Y-%m-%d %H:%M:%S')}；通常表示数据源本次没有返回新数据，系统沿用了旧缓存。",
            True,
        )
    return (
        stale,
        f"文件时间 {updated.strftime('%Y-%m-%d %H:%M:%S')}，当前应至少达到 {expected_date.isoformat()}。",
        False,
    )


def _confirmed_snapshot_check(
    update_summary: dict,
    component: str,
    expected_date: dt.date,
) -> dict | None:
    """返回能证明当前目标交易日已经检查过的快照摘要。

    全市场快照接口本身不支持逐行增量。当前仅在晚间收盘批次执行，
    同一收盘桶再次执行时不会重写名单或行情文件，因此不能再仅凭文件修改
    时间判断本轮更新失败。
    """
    snapshots = update_summary.get("snapshots")
    if not isinstance(snapshots, dict):
        # 兼容升级前已经落盘的摘要字段。
        snapshots = update_summary.get("list_refresh")
    state = snapshots.get(component) if isinstance(snapshots, dict) else None
    if not isinstance(state, dict):
        return None
    if state.get("ok") is not True or state.get("status") not in {
        "updated",
        "skipped_current_bucket",
    }:
        return None
    target_time = _freshness_time(update_summary.get("target_trade_date"))
    if target_time is None or target_time.date() < expected_date:
        return None
    return state


def _summary_expected_quote_date(
    update_summary: dict,
    current: dt.datetime,
    fallback: dt.date,
) -> dt.date:
    """在本轮摘要足够新时，使用交易日历确认的目标日替代工作日猜测。

    这样法定节假日不会被当成缺行情；陈旧摘要不会掩盖之后交易日的数据
    缺口。
    """
    target_time = _freshness_time(update_summary.get("target_trade_date"))
    generated_at = _freshness_time(update_summary.get("generated_at"))
    if target_time is None or generated_at is None:
        return fallback
    calendar = update_summary.get("calendar")
    if isinstance(calendar, dict) and calendar.get("status") in {
        "failed",
        "skipped_retry_cooldown",
    }:
        return fallback
    if generated_at.date() < fallback or generated_at > pd.Timestamp(current) + pd.Timedelta(days=1):
        return fallback
    return min(fallback, target_time.date())


def _apply_snapshot_confirmation(
    *,
    label: str,
    updated: pd.Timestamp | None,
    stale: bool,
    message: str,
    stale_after_update: bool,
    confirmation: dict | None,
    update_summary: dict,
) -> tuple[bool, str, bool]:
    """把成功的时间桶检查纳入新鲜度判断，但绝不掩盖文件丢失。"""
    if updated is None or confirmation is None:
        return stale, message, stale_after_update
    target = str(update_summary.get("target_trade_date") or "").strip()
    bucket = str(confirmation.get("bucket") or "").strip()
    checked_at = _freshness_time(update_summary.get("generated_at"))
    checked_text = checked_at.strftime("%Y-%m-%d %H:%M:%S") if checked_at is not None else "最近一次"
    if confirmation.get("status") == "skipped_current_bucket":
        detail = "当前时段此前已经检查，本轮按规则未重复下载"
    else:
        detail = "当前时段的数据已经更新"
    scope = f"目标交易日 {target}" if target else "当前目标交易日"
    bucket_text = f"（检查批次 {bucket}）" if bucket else ""
    return (
        False,
        f"{checked_text} 已确认{label}覆盖{scope}{bucket_text}；{detail}。",
        False,
    )


def freshness_payload(now: dt.datetime | None = None, root: Path | None = None) -> dict:
    """统一判断报告、实时行情和生产模型是否已经过期。"""
    current = now or dt.datetime.now()
    selected_root = Path(root or ROOT)
    items: list[dict] = []
    update_summary = {}
    summary_path = selected_root / "data" / "data_update_summary.json"
    if summary_path.exists():
        try:
            update_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            update_summary = {}
    snapshots = update_summary.get("snapshots")
    if not isinstance(snapshots, dict):
        snapshots = update_summary.get("list_refresh")
    list_refresh = snapshots if isinstance(snapshots, dict) else {}

    expected_quote_date = _summary_expected_quote_date(
        update_summary,
        current,
        _expected_quote_date(current, selected_root),
    )
    last_update = _latest_complete_data_update(DB_PATH if selected_root.resolve() == ROOT.resolve() else selected_root / "data" / "quant_data.sqlite")
    latest_failed_update = _latest_failed_data_update(DB_PATH if selected_root.resolve() == ROOT.resolve() else selected_root / "data" / "quant_data.sqlite")

    for key, label, relative in [
        ("stock_list", "正式个股池", "lists/stocks.csv"),
        ("etf_list", "正式ETF池", "lists/etfs.csv"),
    ]:
        path = selected_root / relative
        updated = _file_mtime(path)
        stale, message, stale_after_update = _update_aware_stale_message(
            label, updated, expected_quote_date, last_update, f"尚未找到{label}文件。"
        )
        component = "stock" if key == "stock_list" else "etf"
        refresh_state = list_refresh.get(component)
        stale, message, stale_after_update = _apply_snapshot_confirmation(
            label=label,
            updated=updated,
            stale=stale,
            message=message,
            stale_after_update=stale_after_update,
            confirmation=_confirmed_snapshot_check(update_summary, component, expected_quote_date),
            update_summary=update_summary,
        )
        item = _freshness_item(
            key, label, "pool", updated, stale, message,
            "点击“检查并更新增量数据”重新检查正式名单。", missing=updated is None,
        )
        if stale and isinstance(refresh_state, dict) and not refresh_state.get("ok") and refresh_state.get("error"):
            item["message"] = f"{item['message']} 本次更新列表失败：{refresh_state['error']}"
        item["stale_after_latest_update"] = stale_after_update
        items.append(item)

    quote_specs = [
        ("stock_spot", "个股实时行情", "data/cache/spot/stock_zh_a_spot_em.csv", [], []),
        ("etf_spot", "ETF实时行情", "data/cache/spot/fund_etf_spot_em.csv", ["数据日期"], ["更新时间"]),
    ]
    for key, label, relative, date_columns, time_columns in quote_specs:
        path = selected_root / relative
        updated = _csv_latest_time(path, date_columns, time_columns) or _file_mtime(path)
        stale, message, stale_after_update = _update_aware_stale_message(
            label, updated, expected_quote_date, last_update, "尚未找到本地实时行情文件。"
        )
        component = "stock" if key == "stock_spot" else "etf"
        list_error = list_refresh.get(component)
        stale, message, stale_after_update = _apply_snapshot_confirmation(
            label=label,
            updated=updated,
            stale=stale,
            message=message,
            stale_after_update=stale_after_update,
            confirmation=_confirmed_snapshot_check(update_summary, component, expected_quote_date),
            update_summary=update_summary,
        )
        if stale and isinstance(list_error, dict) and not list_error.get("ok") and list_error.get("error"):
            message = f"{message} 本次更新列表阶段失败：{list_error['error']}"
        item = _freshness_item(
            key, label, "quote", updated, stale, message,
            "点击“检查并更新增量数据”补齐最新行情。", missing=updated is None,
        )
        item["stale_after_latest_update"] = stale_after_update
        items.append(item)

    report_limits = {"daily": 1, "weekly": 8, "monthly": 35}
    for kind, limit_days in report_limits.items():
        if selected_root.resolve() == ROOT.resolve():
            info = report_info(kind, "all", DEFAULT_RECOMMENDATION_ALGORITHM)
            path = selected_root / str(info.get("path") or "") if info.get("exists") else None
        else:
            folder = selected_root / "data" / "reports" / kind
            candidates = sorted(folder.glob("*.md"), key=lambda item: item.stat().st_mtime, reverse=True) if folder.exists() else []
            path = candidates[0] if candidates else None
        updated = pd.Timestamp.fromtimestamp(path.stat().st_mtime) if path and path.exists() else None
        if updated is None:
            stale = True
            age_days = None
        elif kind == "daily":
            age_days = max(0, len(pd.bdate_range(updated.date(), current.date())) - 1)
            stale = age_days > limit_days
        else:
            age_days = max(0, (current.date() - updated.date()).days)
            stale = age_days > limit_days
        limit_text = "1个交易日" if kind == "daily" else f"{limit_days}天"
        message = (
            f"更新时间 {updated.strftime('%Y-%m-%d %H:%M:%S')}，已过去 {age_days} 天；有效期 {limit_text}。"
            if updated is not None else f"尚未生成全部范围的{REPORT_PERIOD_LABELS[kind]}。"
        )
        items.append(_freshness_item(
            f"report_{kind}", f"{REPORT_PERIOD_LABELS[kind]}（全部范围）", "report",
            updated, stale, message, f"重新生成{REPORT_PERIOD_LABELS[kind]}。", missing=updated is None,
        ))

    selected_db = DB_PATH if selected_root.resolve() == ROOT.resolve() else selected_root / "data" / "quant_data.sqlite"
    ml_active_path = selected_root / "data" / "ml_models" / "active_manifest.json"
    ml_challenger_path = selected_root / "data" / "ml_models" / "challenger_manifest.json"

    def manifest_payload(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}

    ml_active_manifest = manifest_payload(ml_active_path)
    ml_challenger_manifest = manifest_payload(ml_challenger_path)
    ml_active_updated = _freshness_time(
        ml_active_manifest.get("completed_at") or ml_active_manifest.get("created_at")
    )
    ml_challenger_updated = _freshness_time(
        ml_challenger_manifest.get("completed_at") or ml_challenger_manifest.get("created_at")
    )
    latest_training = _latest_complete_ml_training(selected_db) or {}
    ml_database_updated = _freshness_time(latest_training.get("completed_at"))
    validation_candidates = [
        ("active", ml_active_updated),
        ("challenger", ml_challenger_updated),
        ("training_run", ml_database_updated),
    ]
    validation_candidates = [(source, value) for source, value in validation_candidates if value is not None]
    last_validation_source, ml_last_validated = max(
        validation_candidates,
        key=lambda row: row[1],
        default=("", None),
    )
    ml_max_age_days = int(load_ml_config(selected_root).get("retrain_max_age_days", 7))
    ml_age_days = max(0, (current.date() - ml_last_validated.date()).days) if ml_last_validated is not None else None
    ml_stale = ml_last_validated is None or ml_age_days >= ml_max_age_days
    if ml_active_updated is None:
        ml_message = "没有可核验的活动机器学习模型；请更新数据并重新训练验证。"
    elif ml_last_validated is not None and ml_last_validated > ml_active_updated:
        ml_message = (
            f"生产模型训练完成于 {ml_active_updated.strftime('%Y-%m-%d %H:%M:%S')}；"
            f"最近一次重新验证完成于 {ml_last_validated.strftime('%Y-%m-%d %H:%M:%S')}，"
            f"距今 {ml_age_days} 天；重新验证上限 {ml_max_age_days} 天。"
        )
    else:
        ml_message = (
            f"生产模型最近验证于 {ml_active_updated.strftime('%Y-%m-%d %H:%M:%S')}，"
            f"距今 {ml_age_days} 天；重新验证上限 {ml_max_age_days} 天。"
        )
    ml_item = _freshness_item(
        "ml_model",
        "推荐机器学习模型",
        "model",
        ml_last_validated,
        ml_stale,
        ml_message,
        "更新最新数据并重新训练、时序验证模型。",
        missing=ml_active_updated is None,
    )
    ml_item.update({
        "active_updated_at": ml_active_updated.strftime("%Y-%m-%d %H:%M:%S") if ml_active_updated is not None else "",
        "last_validated_at": ml_last_validated.strftime("%Y-%m-%d %H:%M:%S") if ml_last_validated is not None else "",
        "last_validation_source": last_validation_source,
    })
    items.append(ml_item)

    cycle_path = selected_root / "data" / "cycle_models" / "active_manifest.json"
    cycle_manifest = manifest_payload(cycle_path)
    cycle_manifest_updated = _freshness_time(
        cycle_manifest.get("completed_at") or cycle_manifest.get("created_at")
    )
    latest_cycle_training = _latest_complete_cycle_training(selected_db) or {}
    cycle_database_updated = _freshness_time(latest_cycle_training.get("completed_at"))
    cycle_validation_candidates = [
        ("active_manifest", cycle_manifest_updated),
        ("training_run", cycle_database_updated),
    ]
    cycle_validation_candidates = [
        (source, value) for source, value in cycle_validation_candidates if value is not None
    ]
    cycle_last_validation_source, cycle_updated = max(
        cycle_validation_candidates,
        key=lambda row: row[1],
        default=("", None),
    )
    cycle_age_days = max(0, (current.date() - cycle_updated.date()).days) if cycle_updated is not None else None
    cycle_stale = cycle_updated is None or cycle_age_days >= 30
    cycle_message = (
        f"最近一次训练/验证完成于 {cycle_updated.strftime('%Y-%m-%d %H:%M:%S')}，模型年龄 {cycle_age_days} 天；上限 30 天。"
        if cycle_updated is not None else "没有可核验的活动模型训练时间。"
    )
    cycle_item = _freshness_item(
        "cycle_model", "周期顶底模型", "model", cycle_updated, cycle_stale, cycle_message,
        "更新最新数据并重新训练、时序验证周期顶底模型。", missing=cycle_updated is None,
    )
    cycle_item.update({
        "active_updated_at": cycle_manifest_updated.strftime("%Y-%m-%d %H:%M:%S") if cycle_manifest_updated is not None else "",
        "last_validated_at": cycle_updated.strftime("%Y-%m-%d %H:%M:%S") if cycle_updated is not None else "",
        "last_validation_source": cycle_last_validation_source,
    })
    items.append(cycle_item)

    danger = [item for item in items if item["severity"] == "danger"]
    return {
        "checked_at": current.isoformat(timespec="seconds"),
        "expected_quote_date": expected_quote_date.isoformat(),
        "latest_complete_data_update": last_update or {},
        "latest_failed_data_update": latest_failed_update or {},
        "items": items,
        "danger_count": len(danger),
        "all_fresh": not danger,
    }


def status_payload() -> dict:
    """组装控制台所需的实时状态快照。

    该函数独立出来供 ``/api/status`` 和 ``/api/overview`` 共用，按钮刷新和
    自动轮询因此拿到完全相同的数据结构。
    """
    stocks = load_stock_list()
    etfs = load_etf_list()
    try:
        report_sync = sync_report_files()
    except Exception as exc:
        report_sync = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    database = database_status()
    md_docs = list_markdown_docs()
    return {
        "platform": {
            "name": PLATFORM_NAME,
            "report_title": DEFAULT_REPORT_TITLE,
            "database_display_name": DATABASE_DISPLAY_NAME,
        },
        "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stocks": stocks,
        "etfs": etfs,
        "cache": {
            "stock_hist": count_files(ROOT / "data" / "cache" / "stock_hist"),
            "etf_hist": count_files(ROOT / "data" / "cache" / "etf_hist"),
        },
        "database": database,
        "overview": data_overview(stocks, etfs, database),
        # 保留旧字段：默认展示“全部”报告。
        "reports": {kind: report_info(kind, "all") for kind in ["daily", "weekly", "monthly"]},
        # 新字段：四个范围分别展示，避免范围报告互相覆盖。
        "report_scopes": report_scope_info(),
        # 页面每 10 秒轮询状态，因此磁盘报告更新后也会自动增量解析入库。
        "report_sync": report_sync,
        "data_update": data_update_status_payload(),
        "data_report_backfill": data_report_backfill_status_payload(),
        "email_notifications": email_config_status(ROOT),
        "freshness": freshness_payload(),
        "task_history": task_history_payload(page=1, page_size=20),
        "markdown_docs": {
            "count": len(md_docs),
            "files": md_docs,
            "categories": markdown_category_catalog(md_docs),
        },
        "vnpy": vnpy_status(),
    }


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_text(self, text: str, content_type: str = "text/html; charset=utf-8", status: int = 200) -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/api/health":
            self.send_json({"ok": True, "service": "xingshu-dashboard", "platform": PLATFORM_NAME})
            return
        if path in ["/", "/dashboard.html"]:
            self.send_text((ROOT / "web" / "dashboard.html").read_text(encoding="utf-8"))
            return
        if path == "/api/config":
            self.send_json(config_bundle_payload())
            return
        if path == "/api/email/config":
            try:
                self.send_json(email_config_status(ROOT))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/data-report-backfill/status":
            self.send_json(data_report_backfill_status_payload())
            return
        if path == "/api/data-report-backfill/preview":
            try:
                self.send_json(data_report_backfill_preview_payload())
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/algorithms":
            self.send_json(algorithm_catalog_payload())
            return
        if path == "/api/algorithm-guides":
            try:
                self.send_json(algorithm_guides_payload())
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/ml/status":
            try:
                self.send_json(ml_training_status_payload())
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/model-governance":
            try:
                self.send_json(model_governance_payload(ROOT, DB_PATH))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/ml/training-report":
            training_run_id = str(query.get("training_run_id", [""])[0]).strip()
            if not re.fullmatch(r"ml_[0-9T]+_[a-f0-9]{8}", training_run_id):
                self.send_text("invalid machine learning training id", status=400)
                return
            report_path = ROOT / "data" / "ml_models" / training_run_id / "机器学习训练报告.md"
            if not report_path.exists():
                self.send_text("机器学习训练报告不存在", status=404)
                return
            self.send_text(markdown_to_html(report_path.read_text(encoding="utf-8")))
            return
        if path == "/api/cycle/status":
            try:
                self.send_json(cycle_training_status_payload())
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/cycle/training-report":
            training_run_id = str(query.get("training_run_id", [""])[0]).strip()
            if not re.fullmatch(r"cycle_[0-9T]+_[a-f0-9]{8}", training_run_id):
                self.send_text("invalid cycle training id", status=400)
                return
            report_path = ROOT / "data" / "cycle_models" / training_run_id / "周期顶底训练报告.md"
            if not report_path.exists():
                self.send_text("周期顶底训练报告不存在", status=404)
                return
            self.send_text(markdown_to_html(report_path.read_text(encoding="utf-8")))
            return
        if path == "/api/historical-experiments/status":
            self.send_json(historical_experiment_status_payload())
            return
        if path == "/api/historical-experiments/result":
            result = load_historical_experiment(ROOT, query.get("experiment_id", [""])[0])
            if result is None:
                self.send_json({"ok": False, "error": "历史实验结果不存在"}, status=404)
            else:
                self.send_json(result)
            return
        if path == "/api/historical-experiments/report":
            result = load_historical_experiment(ROOT, query.get("experiment_id", [""])[0])
            if result is None:
                self.send_text("历史实验报告不存在", status=404)
                return
            report_rel = str((result.get("files") or {}).get("中文报告") or "")
            report_path = (ROOT / report_rel).resolve()
            try:
                report_path.relative_to(ROOT.resolve())
            except ValueError:
                self.send_text("invalid historical experiment report path", status=400)
                return
            if not report_path.exists():
                self.send_text("历史实验报告文件不存在", status=404)
                return
            self.send_text(markdown_to_html(report_path.read_text(encoding="utf-8")))
            return
        if path == "/api/pool/search":
            try:
                result = search_pool_candidates(
                    query.get("q", [""])[0],
                    query.get("asset_type", [""])[0],
                    ROOT,
                    DB_PATH,
                    int(query.get("limit", ["20"])[0]),
                )
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/algorithm-runs":
            try:
                page = int(query.get("page", ["1"])[0])
                page_size = int(query.get("page_size", ["10"])[0])
            except Exception:
                page = 1
                page_size = 10
            result = recommendation_history_payload(page, page_size)
            self.send_json(result, status=200 if result.get("ok") else 500)
            return
        if path == "/api/algorithm-run-report":
            result = recommendation_run_report_payload(query.get("run_id", [""])[0])
            if not result.get("ok"):
                message = html.escape(str(result.get("error") or "报告读取失败"))
                self.send_text(
                    f"<!doctype html><html lang='zh-CN'><meta charset='utf-8'><body><p>{message}</p></body></html>",
                    status=int(result.get("status") or 404),
                )
                return
            self.send_text(str(result.get("html") or ""))
            return
        if path == "/api/report-data":
            run_id = str(query.get("run_id", [""])[0]).strip()
            if run_id:
                try:
                    self.send_json(report_data_payload("", "", "", run_id=run_id, sync_reports=False))
                except sqlite3.Error as exc:
                    self.send_json({"ok": False, "error": f"SQLite: {exc}"}, status=500)
                return
            period = str(query.get("period", ["daily"])[0]).strip().lower()
            if period not in REPORT_PERIOD_LABELS:
                self.send_json({"ok": False, "error": "unknown report period"}, status=400)
                return
            scope = requested_scope(query.get("scope", ["all"])[0])
            if scope is None:
                self.send_json({"ok": False, "error": "unknown scope"}, status=400)
                return
            algorithm = requested_algorithm(query.get("algorithm", [DEFAULT_RECOMMENDATION_ALGORITHM])[0])
            if algorithm is None:
                self.send_json({"ok": False, "error": "unknown algorithm"}, status=400)
                return
            try:
                self.send_json(report_data_payload(period, scope, algorithm, sync_reports=False))
            except sqlite3.Error as exc:
                self.send_json({"ok": False, "error": f"SQLite: {exc}"}, status=500)
            return
        if path == "/api/executable-portfolio":
            scope = requested_scope(query.get("scope", ["all"])[0])
            if scope is None:
                self.send_json({"ok": False, "error": "unknown scope"}, status=400)
                return
            algorithm = requested_algorithm(query.get("algorithm", [DEFAULT_RECOMMENDATION_ALGORITHM])[0])
            if algorithm is None:
                self.send_json({"ok": False, "error": "unknown algorithm"}, status=400)
                return
            try:
                # 组合裁决必须锚定股票和 ETF 共同覆盖的最新行情日；
                # 凌晨跨日时不能把“今天”当成已有收盘数据。
                business_date = latest_common_market_date(
                    DB_PATH,
                    ROOT,
                    fallback=dt.date.today(),
                )
                self.send_json(build_executable_portfolio(
                    ROOT,
                    DB_PATH,
                    scope,
                    algorithm,
                    as_of_date=business_date,
                ))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/portfolio-holdings":
            try:
                self.send_json({"ok": True, "holdings": list_portfolio_holdings(DB_PATH)})
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/portfolio-validation":
            algorithm = str(query.get("algorithm", [""])[0]).strip()
            scope = str(query.get("scope", [""])[0]).strip().lower()
            try:
                page = int(query.get("page", ["1"])[0])
                page_size = int(query.get("page_size", ["20"])[0])
                self.send_json(portfolio_validation_payload(
                    ROOT, DB_PATH, algorithm=algorithm, scope=scope,
                    page=page, page_size=page_size,
                    selection_source=str(query.get("selection_source", [""])[0]).strip(),
                    status=str(query.get("status", [""])[0]).strip(),
                    asset_type=str(query.get("asset_type", [""])[0]).strip().lower(),
                    search=str(query.get("search", [""])[0]).strip(),
                ))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/portfolio-validation/profit-ranking":
            try:
                self.send_json(portfolio_profit_ranking_payload(
                    DB_PATH,
                    algorithm=str(query.get("algorithm", [""])[0]).strip(),
                    asset_type=str(query.get("asset_type", [""])[0]).strip().lower(),
                ))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/portfolio-validation/pnl-calendar":
            try:
                self.send_json(portfolio_pnl_calendar_payload(
                    DB_PATH,
                    view=str(query.get("view", ["daily"])[0]).strip().lower(),
                    anchor=str(query.get("anchor", [""])[0]).strip(),
                    status=str(query.get("status", ["all"])[0]).strip().lower(),
                    algorithm=str(query.get("algorithm", [""])[0]).strip(),
                ))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/industry-volume-ranking":
            try:
                self.send_json(industry_volume_ranking_payload(
                    DB_PATH,
                    as_of_date=str(query.get("as_of_date", [""])[0]).strip(),
                ))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/portfolio-validation/trade":
            try:
                result = portfolio_trade_detail_payload(
                    ROOT, DB_PATH, str(query.get("trade_id", [""])[0]),
                )
                self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 400))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/backtest":
            try:
                item_limit = int(query.get("item_limit", ["100"])[0])
                history_limit = int(query.get("history_limit", ["20"])[0])
                result = backtest_dashboard_payload(ROOT, DB_PATH, item_limit, history_limit)
                self.send_json(result)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/backtest-analysis":
            try:
                result = backtest_analysis_payload(
                    ROOT,
                    DB_PATH,
                    period=query.get("period", [""])[0],
                    algorithm=query.get("algorithm", [""])[0],
                    asset_type=query.get("asset_type", [""])[0],
                    scope=query.get("scope", [""])[0],
                    outcome_status=query.get("outcome_status", [""])[0],
                    symbol=query.get("symbol", [""])[0],
                    page=int(query.get("page", ["1"])[0]),
                    page_size=int(query.get("page_size", ["20"])[0]),
                    sort=query.get("sort", ["report_date_desc"])[0],
                    history_limit=int(query.get("history_limit", ["30"])[0]),
                )
                result = include_unrun_algorithms_in_backtest(result)
                self.send_json(result)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path == "/api/task-history":
            try:
                page = int(query.get("page", ["1"])[0])
                page_size = int(query.get("page_size", query.get("limit", ["20"]))[0])
                self.send_json(task_history_payload(page=page, page_size=page_size))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return
        if path in ["/api/status", "/api/overview"]:
            self.send_json(status_payload())
            return
        if path == "/api/md/list":
            files = list_markdown_docs()
            self.send_json({"ok": True, "files": files, "categories": markdown_category_catalog(files)})
            return
        if path == "/api/md/read":
            rel_path = query.get("path", [""])[0]
            md_path = resolve_markdown_path(rel_path)
            if md_path is None:
                self.send_json({"ok": False, "error": "invalid markdown path"}, status=400)
                return
            stat = md_path.stat()
            self.send_json({
                "ok": True,
                "path": md_path.relative_to(ROOT).as_posix(),
                "content": md_path.read_text(encoding="utf-8"),
                "updated_at": pd.Timestamp.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "size": stat.st_size,
            })
            return
        if path == "/api/md/render":
            rel_path = query.get("path", [""])[0]
            md_path = resolve_markdown_path(rel_path)
            if md_path is None:
                self.send_text("invalid markdown path", status=400)
                return
            self.send_text(markdown_to_html(md_path.read_text(encoding="utf-8")))
            return
        if path.startswith("/report/"):
            kind = path.rsplit("/", 1)[-1]
            if kind not in ["daily", "weekly", "monthly"]:
                self.send_text("unknown report", status=404)
                return
            scope = requested_scope(query.get("scope", ["all"])[0])
            if scope is None:
                self.send_text("unknown scope", status=400)
                return
            algorithm = requested_algorithm(query.get("algorithm", [DEFAULT_RECOMMENDATION_ALGORITHM])[0])
            if algorithm is None:
                self.send_text("unknown algorithm", status=400)
                return
            report = latest_report(kind, scope, algorithm)
            if report is None:
                self.send_text(f"暂无{REPORT_SCOPE_LABELS.get(scope, scope)}范围的{algorithm}算法报告", status=404)
                return
            self.send_text(markdown_to_html(report.read_text(encoding="utf-8")))
            return
        self.send_text("not found", status=404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(body)
        except Exception:
            payload = {}

        if path == "/api/task-history/event":
            try:
                self.send_json(record_task_event(payload))
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/email/config":
            try:
                result = save_email_config(ROOT, payload if isinstance(payload, dict) else {})
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/email/test":
            try:
                result = send_email_notification(
                    ROOT,
                    DB_PATH,
                    session="test",
                    generated_reports=[],
                    portfolio_refresh={"decisions": [], "algorithm_count": 0},
                    force=True,
                    ignore_schedule=True,
                )
                self.send_json(result, status=200 if result.get("ok") else 400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/data-report-backfill/start":
            result = start_data_report_backfill(
                str(payload.get("task_id") or "") if isinstance(payload, dict) else "",
                payload.get("selected_dates") if isinstance(payload, dict) and isinstance(payload.get("selected_dates"), list) else None,
            )
            status = int(result.pop("status", 202 if result.get("ok") else 400))
            self.send_json(result, status=status)
            return


        if path == "/api/algorithm-guides/save":
            try:
                result = save_algorithm_guide(
                    payload.get("algorithm", "") if isinstance(payload, dict) else "",
                    payload.get("period", "") if isinstance(payload, dict) else "",
                    payload.get("content", "") if isinstance(payload, dict) else "",
                )
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/task-history/delete":
            try:
                task_ids = payload.get("task_ids") if isinstance(payload, dict) else []
                delete_all = bool(payload.get("delete_all")) if isinstance(payload, dict) else False
                result = delete_task_history(
                    task_ids if isinstance(task_ids, list) else [],
                    delete_all=delete_all,
                )
                self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/task-history/terminate":
            try:
                result = terminate_task(
                    str(payload.get("task_id") or "") if isinstance(payload, dict) else ""
                )
                self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/cycle/train":
            try:
                result = start_cycle_training(
                    payload.get("config") if isinstance(payload, dict) else None,
                    str(payload.get("task_id") or "") if isinstance(payload, dict) else "",
                )
                status = int(result.pop("status", 202 if result.get("ok") else 400))
                self.send_json(result, status=status)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/cycle/update-and-revalidate":
            try:
                result = start_cycle_data_revalidation(
                    payload.get("config") if isinstance(payload, dict) else None,
                    task_id=str(payload.get("task_id") or "") if isinstance(payload, dict) else "",
                )
                status = int(result.pop("status", 202 if result.get("ok") else 400))
                self.send_json(result, status=status)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/cycle/scan":
            try:
                result = scan_cycle_predictions(
                    ROOT,
                    DB_PATH,
                    scope=str(payload.get("scope") or "all"),
                    asset_type=str(payload.get("asset_type") or "all"),
                    limit=int(payload.get("limit") or 120),
                )
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/ml/update-and-revalidate":
            try:
                result = start_ml_data_revalidation(
                    task_id=str(payload.get("task_id") or "") if isinstance(payload, dict) else "",
                )
                status = int(result.pop("status", 202 if result.get("ok") else 400))
                self.send_json(result, status=status)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/ml/train":
            try:
                result = start_ml_training(
                    payload.get("config") if isinstance(payload, dict) else None,
                    task_id=str(payload.get("task_id") or "") if isinstance(payload, dict) else "",
                )
                status = int(result.pop("status", 202 if result.get("ok") else 400))
                self.send_json(result, status=status)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/model-governance/evaluate":
            try:
                result = evaluate_challenger_promotion(ROOT, DB_PATH)
                self.send_json(result)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/historical-experiments/run":
            try:
                result = start_historical_experiment(
                    payload.get("config") if isinstance(payload, dict) else None,
                    str(payload.get("task_id") or "") if isinstance(payload, dict) else "",
                )
                status = int(result.pop("status", 202 if result.get("ok") else 400))
                self.send_json(result, status=status)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/historical-experiments/delete":
            try:
                ids = payload.get("experiment_ids") if isinstance(payload, dict) else []
                if not ids and isinstance(payload, dict) and payload.get("experiment_id"):
                    ids = [payload.get("experiment_id")]
                result = delete_historical_experiments(
                    ids if isinstance(ids, list) else [],
                    delete_all=bool(payload.get("delete_all")) if isinstance(payload, dict) else False,
                )
                self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/pool/add":
            try:
                result = add_pool_instrument(
                    payload.get("query") or payload.get("code") or payload.get("name") or "",
                    payload.get("asset_type", ""),
                    ROOT,
                    DB_PATH,
                )
                status = int(result.pop("status", 200 if result.get("ok") else 400))
                self.send_json(result, status=status)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/backtest/update":
            if not BACKTEST_LOCK.acquire(blocking=False):
                self.send_json({"ok": False, "error": "回测结果正在更新，请稍后再试"}, status=409)
                return
            try:
                update = update_backtest_results(ROOT, DB_PATH)
                update["portfolio_validation"] = update_portfolio_validation(ROOT, DB_PATH)
                update["automatic_ml_training"] = maybe_start_automatic_ml_training(update)
                result = backtest_dashboard_payload(ROOT, DB_PATH, 100, 20)
                result["update"] = update
                result["model_governance"] = model_governance_payload(ROOT, DB_PATH)
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            finally:
                BACKTEST_LOCK.release()
            return

        if path == "/api/portfolio-validation/update":
            if not BACKTEST_LOCK.acquire(blocking=False):
                self.send_json({"ok": False, "error": "真实收益正在更新，请稍后再试"}, status=409)
                return
            try:
                update = update_portfolio_validation(ROOT, DB_PATH)
                result = portfolio_validation_payload(
                    ROOT, DB_PATH,
                    algorithm=str(payload.get("algorithm") or ""),
                    scope=str(payload.get("scope") or ""),
                    page=int(payload.get("page") or 1),
                    page_size=int(payload.get("page_size") or 20),
                )
                result["update"] = update
                self.send_json(result)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            finally:
                BACKTEST_LOCK.release()
            return

        if path == "/api/algorithm-runs/delete":
            run_ids = payload.get("run_ids") if isinstance(payload, dict) else []
            if not run_ids and isinstance(payload, dict) and payload.get("run_id"):
                run_ids = [payload.get("run_id")]
            result = delete_recommendation_runs(
                run_ids if isinstance(run_ids, list) else [],
                delete_all=bool(payload.get("delete_all")) if isinstance(payload, dict) else False,
                delete_report_files=True,
            )
            self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            return

        if path == "/api/ml-training/delete":
            run_ids = payload.get("training_run_ids") if isinstance(payload, dict) else []
            if not run_ids and isinstance(payload, dict) and payload.get("training_run_id"):
                run_ids = [payload.get("training_run_id")]
            result = delete_training_runs(
                "ml",
                run_ids if isinstance(run_ids, list) else [],
                delete_all=bool(payload.get("delete_all")) if isinstance(payload, dict) else False,
            )
            self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            return

        if path == "/api/cycle-training/delete":
            run_ids = payload.get("training_run_ids") if isinstance(payload, dict) else []
            if not run_ids and isinstance(payload, dict) and payload.get("training_run_id"):
                run_ids = [payload.get("training_run_id")]
            result = delete_training_runs(
                "cycle",
                run_ids if isinstance(run_ids, list) else [],
                delete_all=bool(payload.get("delete_all")) if isinstance(payload, dict) else False,
            )
            self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            return

        if path == "/api/portfolio-holdings/save":
            try:
                holding = upsert_portfolio_holding(DB_PATH, payload if isinstance(payload, dict) else {})
                self.send_json({"ok": True, "holding": holding, "message": "真实持仓已保存"})
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/executable-portfolio/manual-selection":
            try:
                selection = set_portfolio_manual_selection(
                    DB_PATH,
                    payload if isinstance(payload, dict) else {},
                )
                portfolio = build_executable_portfolio(
                    ROOT,
                    DB_PATH,
                    selection["scope"],
                    selection["algorithm_key"],
                    dt.date.fromisoformat(selection["as_of_date"]),
                )
                portfolio["manual_selection_message"] = (
                    f"已人工选择 {selection['symbol']}，并按原有风险约束重新分配仓位"
                    if selection["enabled"]
                    else f"已取消 {selection['symbol']} 的人工选择"
                )
                self.send_json(portfolio)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/portfolio-holdings/delete":
            try:
                deleted = delete_portfolio_holding(DB_PATH, str(payload.get("symbol") or ""))
                self.send_json({"ok": True, "deleted": deleted, "message": "持仓已删除" if deleted else "持仓不存在"})
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path in ["/api/config/validate", "/api/config/debug", "/api/config/save"]:
            try:
                if path == "/api/config/save":
                    result = save_config_bundle(payload.get("configs"))
                else:
                    result = config_debug_payload(payload.get("configs"), payload.get("scope", "all"))
                    if path == "/api/config/validate":
                        result["message"] = "YAML 语法和参数关系校验通过"
                self.send_json(result)
            except ValueError as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=400)
            except Exception as exc:
                self.send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)
            return

        if path == "/api/md/save":
            rel_path = payload.get("path", "")
            content = payload.get("content", "")
            md_path = resolve_markdown_path(rel_path)
            if md_path is None:
                self.send_json({"ok": False, "error": "invalid markdown path"}, status=400)
                return
            md_path.write_text(str(content), encoding="utf-8")
            stat = md_path.stat()
            result = {
                "ok": True,
                "path": md_path.relative_to(ROOT).as_posix(),
                "updated_at": pd.Timestamp.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "size": stat.st_size,
            }
            if result["path"].startswith("data/reports/"):
                try:
                    result["report_sync"] = sync_report_files()
                except Exception as exc:
                    result["report_sync"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.send_json(result)
            return

        if path == "/api/md/delete":
            result = delete_markdown_doc(payload.get("path", "") if isinstance(payload, dict) else "")
            self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            return

        if path == "/api/md/delete-all":
            result = delete_markdown_docs_by_category(payload.get("category", "all") if isinstance(payload, dict) else "all")
            self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            return

        if path != "/api/run":
            self.send_json({"ok": False, "output": "not found"}, status=404)
            return

        command = payload.get("command")
        if command == "backfill_data_reports":
            result = start_data_report_backfill(
                str(payload.get("task_id") or "") if isinstance(payload, dict) else ""
            )
            status = int(result.pop("status", 202 if result.get("ok") else 400))
            self.send_json(result, status=status)
            return
        if command == "run_all_reports":
            task_id = str(payload.get("task_id") or "").strip() or f"server-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
            result = generate_all_reports(task_id=task_id, source="web")
            if result.get("ok") or result.get("generated"):
                result["portfolio_refresh"] = refresh_portfolio_validation_after_reports(
                    ROOT,
                    DB_PATH,
                    report_result=result,
                    task_id=f"{task_id}:portfolio",
                    source="web",
                )
            result["task_id"] = task_id
            self.send_json(result, status=200 if result.get("ok") else int(result.get("status") or 500))
            return
        if command not in COMMANDS:
            self.send_json({"ok": False, "output": "unknown command"}, status=400)
            return
        task_id = str(payload.get("task_id") or "").strip() or f"server-{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        task_label = COMMAND_LABELS.get(command, str(command))
        if command in {"update_all_data", "update_history_cache"}:
            trigger = "manual" if command == "update_all_data" else "manual_history"
            result = execute_data_update(command=command, trigger=trigger, task_id=task_id)
            result["task_id"] = task_id
            self.send_json(result)
            return
        record_task_event({
            "action": "begin", "task_id": task_id, "label": task_label,
            "category": "report" if command in REPORT_COMMANDS else "system",
            "source": "web", "detail": str(payload.get("task_detail") or "后台已接收任务"),
            "current_step": "校验任务参数",
        })
        cmd = list(COMMANDS[command])
        response_meta = {}
        if command in REPORT_COMMANDS:
            scope = requested_scope(payload.get("scope", "all"))
            if scope is None:
                record_task_event({
                    "action": "failed", "task_id": task_id, "label": task_label,
                    "category": "report", "failure_step": "校验报告范围", "error": "unknown scope",
                })
                self.send_json({"ok": False, "output": "unknown scope"}, status=400)
                return
            algorithm = requested_algorithm(payload.get("algorithm"))
            if algorithm is None:
                record_task_event({
                    "action": "failed", "task_id": task_id, "label": task_label,
                    "category": "report", "failure_step": "校验推荐算法", "error": "unknown algorithm",
                })
                self.send_json({"ok": False, "output": "unknown algorithm"}, status=400)
                return
            period = {
                "run_daily": "daily",
                "run_weekly": "weekly",
                "run_monthly": "monthly",
            }[command]
            gate = algorithm_period_gate(algorithm, period)
            if not gate or not gate.get("enabled"):
                reason = str((gate or {}).get("reason") or "当前算法与所选报告周期不匹配")
                record_task_event({
                    "action": "failed", "task_id": task_id, "label": task_label,
                    "category": "report", "failure_step": "算法与报告周期质量门禁", "error": reason,
                })
                self.send_json({
                    "ok": False,
                    "output": f"已阻止生成{REPORT_PERIOD_LABELS[period]}：{reason}",
                    "scope": scope,
                    "algorithm": algorithm,
                    "period": period,
                    "availability": gate or {},
                }, status=409)
                return
            cmd.extend(["--scope", scope, "--algorithm", algorithm])
            response_meta = {"scope": scope, "algorithm": algorithm}
        record_task_event({
            "action": "step", "task_id": task_id, "label": task_label,
            "category": "report" if command in REPORT_COMMANDS else "system",
            "current_step": "执行报告生成脚本" if command in REPORT_COMMANDS else "执行系统测试脚本",
        })
        try:
            return_code, output = _run_task_subprocess(
                task_id, cmd, cwd=str(ROOT), timeout=1800,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except Exception as exc:
            return_code = 1
            output = f"{task_label}启动失败：{type(exc).__name__}: {exc}"
        report_sync_error = ""
        if return_code == 0 and command in REPORT_COMMANDS:
            try:
                try:
                    raw_data_cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8")) or {}
                    sync_retries = int(raw_data_cfg.get("report_sync_retries", 2))
                except Exception:
                    sync_retries = 2
                sync_attempts = max(1, min(4, sync_retries + 1))
                sync_delay = 2.0
                for attempt in range(1, sync_attempts + 1):
                    try:
                        sync_report_files()
                        report_sync_error = ""
                        break
                    except Exception as exc:
                        report_sync_error = f"{type(exc).__name__}: {exc}"
                        if attempt < sync_attempts:
                            time.sleep(sync_delay)
                if report_sync_error:
                    raise RuntimeError(report_sync_error)
                portfolio_refresh = refresh_portfolio_validation_after_reports(
                    ROOT,
                    DB_PATH,
                    algorithms=[algorithm],
                    scope=scope,
                    task_id=f"{task_id}:portfolio",
                    source="web",
                )
                response_meta["portfolio_refresh"] = portfolio_refresh
                decision = (portfolio_refresh.get("decisions") or [{}])[0]
                response_meta["portfolio_decision"] = {
                    "decision_id": decision.get("decision_id"),
                    "conclusion": decision.get("conclusion"),
                    "selected_count": decision.get("selected_count", 0),
                }
            except Exception as exc:
                if report_sync_error:
                    response_meta["report_sync_error"] = report_sync_error
                else:
                    response_meta["portfolio_decision_error"] = f"{type(exc).__name__}: {exc}"
        ok = return_code == 0 and not report_sync_error
        record_task_event({
            "action": "complete" if ok else "failed", "task_id": task_id, "label": task_label,
            "category": "report" if command in REPORT_COMMANDS else "system",
            "detail": output or (f"{task_label}完成" if ok else f"{task_label}失败"),
            "failure_step": ("执行报告生成脚本" if command in REPORT_COMMANDS else "执行系统测试脚本") if not ok else "",
            "error": output[-4000:] if not ok else "",
        })
        self.send_json({"ok": ok, "output": output, "task_id": task_id, "return_code": return_code, **response_meta})

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    QuantApp()._ensure_recommendation_tables()
    with sqlite3.connect(DB_PATH) as conn:
        ensure_portfolio_schema(conn)
    ensure_data_update_schema()
    ensure_task_history_schema()
    recover_interrupted_background_tasks()
    start_data_update_scheduler()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"platform={PLATFORM_NAME}")
    print(f"dashboard=http://127.0.0.1:{port}")
    server.serve_forever()
