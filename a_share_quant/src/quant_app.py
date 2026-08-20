from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src.backtest_engine import ensure_backtest_schema
from src.cycle_engine import CYCLE_LABELS, CyclePredictor, ensure_cycle_schema
from src.concentrated_fusion import (
    ALGORITHM_KEY as CONCENTRATED_FUSION_ALGORITHM_KEY,
    ENGINE_VERSION as CONCENTRATED_FUSION_ENGINE_VERSION,
    select_concentrated_signals,
)
from src.incremental_update import (
    latest_frame_date,
    merge_incremental_frames,
    parse_date_value,
    read_json,
    write_json,
)
from src.ml_engine import FEATURE_VERSION, MODEL_LABELS, MLPredictor, ensure_ml_schema
from src.multi_timeframe_strategy import (
    ALGORITHM_KEY as MULTI_TIMEFRAME_ALGORITHM_KEY,
    ENGINE_VERSION as MULTI_TIMEFRAME_ENGINE_VERSION,
    ETF_STRATEGIES as MULTI_TIMEFRAME_ETF_STRATEGIES,
    STOCK_STRATEGIES as MULTI_TIMEFRAME_STOCK_STRATEGIES,
    correlation as multi_timeframe_correlation,
    etf_premium_map,
    inverse_volatility_weights,
    load_fundamentals,
    merged_config as multi_timeframe_config,
    normalize_code as normalize_multi_timeframe_code,
    rank_etf_records,
    rank_stock_records,
    select_etfs,
    stock_entry_mask,
    valuation_map,
)


from src.portfolio_engine import ensure_portfolio_schema
from src.symbols import filter_non_beijing_stocks, is_beijing_stock


RECOMMENDATION_DB_WRITE_LOCK = threading.Lock()
STOCK_NAME_CACHE_LOCK = threading.Lock()
TENCENT_HISTORY_REQUEST_LOCK = threading.Lock()
ROOT = Path(__file__).resolve().parents[1]
PLATFORM_NAME = "星枢量化"
DEFAULT_REPORT_TITLE = f"{PLATFORM_NAME}信号报告"
DATABASE_DISPLAY_NAME = f"{PLATFORM_NAME}数据库"
SIGNAL_ENGINE_VERSION = "period_rules_v2"


def ensure_platform_metadata(conn: sqlite3.Connection) -> None:
    """确保数据库保存当前平台品牌，兼容旧版无主键的 meta 表。"""
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT, value TEXT)")
    for key, value in {
        "platform_name": PLATFORM_NAME,
        "report_title": DEFAULT_REPORT_TITLE,
        "database_display_name": DATABASE_DISPLAY_NAME,
    }.items():
        conn.execute("DELETE FROM meta WHERE key = ?", (key,))
        conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, value))


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _to_float(value) -> float:
    try:
        if value is None:
            return float("nan")
        if isinstance(value, str):
            value = value.replace(",", "").replace("%", "")
        return float(value)
    except Exception:
        return float("nan")


def _safe_pct(a: float, b: float) -> float:
    if b in (0, None) or pd.isna(b):
        return float("nan")
    return (a / b) - 1.0


def _rank_series(s: pd.Series, ascending: bool = False) -> pd.Series:
    if s.empty:
        return s
    return s.rank(method="average", ascending=ascending, pct=True)


def _zscore(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    std = s.std(ddof=0)
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _max_drawdown(close: pd.Series, window: int = 60) -> pd.Series:
    roll_max = close.rolling(window).max()
    return close / roll_max - 1.0


def _safe_tail(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.tail(n).copy()


def _normalize_code(code: str) -> str:
    code = str(code).strip()
    if code.endswith((".SH", ".SZ")):
        return code
    if code.startswith(("0", "1", "2", "3")):
        return f"{code}.SZ"
    if code.startswith(("5", "6", "9")):
        return f"{code}.SH"
    return code


def _ak_market_code(symbol: str) -> str:
    code = str(symbol)[:6]
    normalized = _normalize_code(code)
    prefix = "sh" if normalized.endswith(".SH") else "sz"
    return f"{prefix}{code}"


def _today_yyyymmdd() -> str:
    return dt.date.today().strftime("%Y%m%d")


def _enabled_value(value) -> bool:
    return str(value).strip().lower() not in {"false", "0", "no", "n", "否", "停用"}


def _configured_pool_path(root: Path, data_cfg: dict, key: str, default: str) -> Path:
    """返回股票池配置指向的文件，兼容相对项目目录和绝对路径。"""
    raw_path = str(data_cfg.get(key, default) or default).strip()
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else root / path


def _normalize_scope(scope: str) -> str:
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
    return aliases.get(value, value if value in {"all", "sh", "cyb", "kcb"} else "all")


def _scope_label(scope: str) -> str:
    return {
        "all": "全部",
        "sh": "沪深股市",
        "cyb": "创业板",
        "kcb": "科创板",
    }.get(_normalize_scope(scope), "全部")


# 报告需要按范围分别落盘，避免生成创业板报告时覆盖“全部”报告。
# 这些值同时也是前端下拉框和命令行参数使用的稳定键。
REPORT_SCOPES = ("all", "sh", "cyb", "kcb")

DEFAULT_RECOMMENDATION_ALGORITHM = "balanced"
DEFAULT_RECOMMENDATION_ALGORITHMS = {
    "balanced": {
        "label": "综合平衡",
        "version": "2.1",
        "description": "周期化规则基线叠加机器学习校准，保留当前全部合格信号作为其它算法的基准组。",
        "min_algorithm_score": -999.0,
        "min_base_score": -999.0,
        "max_stop_risk_pct": 1.0,
        "min_reward_risk": 0.0,
        "risk_penalty": 0.0,
        "reward_risk_bonus": 0.0,
        "observation_weight": 1.0,
        "asset_weights": {"stock": 1.0, "etf": 1.0},
        "strategy_weights": {},
        "excluded_strategies": [],
    },
    "momentum": {
        "label": "趋势动量",
        "version": "2.1",
        "description": "偏好日报触发、周线趋势延续和月度配置，并用对应周期的机器学习能力校准。",
        "min_algorithm_score": 45.0,
        "min_base_score": -999.0,
        "max_stop_risk_pct": 0.18,
        "min_reward_risk": 0.6,
        "risk_penalty": 0.4,
        "reward_risk_bonus": 1.5,
        "observation_weight": 0.75,
        "asset_weights": {"stock": 1.0, "etf": 1.05},
        "strategy_weights": {
            "daily_trigger": 1.18,
            "daily_etf_trigger": 1.12,
            "weekly_trend_continuation": 1.20,
            "weekly_etf_rotation": 1.15,
            "monthly_core_allocation": 1.08,
            "monthly_etf_allocation": 1.05,
            "etf_rotation_spot_fallback": 0.75,
        },
        "excluded_strategies": ["daily_low_buy"],
    },
    "reversal": {
        "label": "低吸反转",
        "version": "2.1",
        "description": "偏好日报低吸，并用短周期反弹概率和下行风险校准；周报、月报候选作为趋势过滤参考。",
        "min_algorithm_score": 42.0,
        "min_base_score": -999.0,
        "max_stop_risk_pct": 0.20,
        "min_reward_risk": 0.5,
        "risk_penalty": 0.6,
        "reward_risk_bonus": 1.0,
        "observation_weight": 0.95,
        "asset_weights": {"stock": 1.0, "etf": 1.02},
        "strategy_weights": {
            "daily_low_buy": 1.28,
            "daily_trigger": 0.80,
            "daily_etf_trigger": 0.82,
            "weekly_trend_continuation": 0.88,
            "weekly_etf_rotation": 0.88,
            "monthly_core_allocation": 0.92,
            "monthly_etf_allocation": 0.95,
        },
        "excluded_strategies": [],
    },
    "defensive": {
        "label": "稳健低波",
        "version": "2.1",
        "description": "强化周期化止损、盈亏比和模型下行风险约束，偏好 ETF、核心配置和较低风险候选。",
        "min_algorithm_score": 40.0,
        "min_base_score": -999.0,
        "max_stop_risk_pct": 0.12,
        "min_reward_risk": 1.0,
        "risk_penalty": 1.6,
        "reward_risk_bonus": 2.0,
        "observation_weight": 0.82,
        "asset_weights": {"stock": 0.95, "etf": 1.12},
        "strategy_weights": {
            "daily_etf_trigger": 1.10,
            "weekly_etf_rotation": 1.12,
            "monthly_etf_allocation": 1.15,
            "monthly_core_allocation": 1.02,
            "daily_trigger": 0.96,
            "daily_low_buy": 0.92,
            "weekly_trend_continuation": 0.98,
            "etf_rotation_spot_fallback": 0.88,
        },
        "excluded_strategies": [],
    },
    "cycle_turning": {
        "label": "周期顶底轮回",
        "version": "1.1",
        "description": "分别预测短线10日、中线周周期20日和长线60日顶部/底部；周报只使用通过时序验证的20日模型。",
        "min_algorithm_score": 50.0,
        "min_base_score": -999.0,
        "max_stop_risk_pct": 0.20,
        "min_reward_risk": 0.0,
        "risk_penalty": 0.3,
        "reward_risk_bonus": 0.8,
        "observation_weight": 1.0,
        "ml_enabled": False,
        "cycle_required": True,
        "asset_weights": {"stock": 1.0, "etf": 1.03},
        "strategy_weights": {
            "cycle_short_bottom": 1.05,
            "cycle_medium_bottom": 1.10,
            "cycle_long_bottom": 1.12,
            "cycle_short_top": 1.0,
            "cycle_medium_top": 1.05,
            "cycle_long_top": 1.08,
        },
        "included_strategies": [
            "cycle_short_bottom",
            "cycle_medium_bottom",
            "cycle_long_bottom",
            "cycle_short_top",
            "cycle_medium_top",
            "cycle_long_top",
        ],
        "excluded_strategies": [],
    },
    CONCENTRATED_FUSION_ALGORITHM_KEY: {
        "label": "单吊·趋势加速",
        "version": "5.0",
        "description": "独立筛选质量趋势股票，以趋势加速和建设性回调两类买点执行，使用分阶段止损、时间止损、ATR跟踪、市场门控和相关性约束，最多持有2只股且允许空仓。",
        "signal_engine": CONCENTRATED_FUSION_ENGINE_VERSION,
        "concentrated_fusion": True,
        "provisional_report_enabled": True,
        "ml_enabled": False,
        "automatic_report_update": True,
        "production_gate": {
            "required_periods": ["daily", "weekly", "monthly"],
            "min_evaluated_count": 300,
            "min_win_rate": 65.0,
            "min_profit_factor": 1.5,
            "min_avg_return_pct": 0.0,
        },
        "asset_weights": {"stock": 1.0, "etf": 0.0},
        "strategy_weights": {},
        "excluded_strategies": [],
    },
    MULTI_TIMEFRAME_ALGORITHM_KEY: {
        "label": "多周期质量趋势轮动",
        "version": "1.4",
        "description": "月度建立未过热的质量趋势核心池，周度完成轮动排名，日度只执行稳定趋势与低波动ETF的买点。",
        "signal_engine": MULTI_TIMEFRAME_ENGINE_VERSION,
        "provisional_report_enabled": True,
        "production_gate": {
            "required_periods": ["daily", "weekly", "monthly"],
            "min_evaluated_count": 300,
            "min_win_rate": 65.0,
            "min_profit_factor": 1.5,
            "min_avg_return_pct": 0.0,
        },
        "min_algorithm_score": 0.0,
        "min_base_score": 0.0,
        "max_stop_risk_pct": 0.20,
        "min_reward_risk": 0.0,
        "risk_penalty": 0.0,
        "reward_risk_bonus": 0.0,
        "observation_weight": 1.0,
        "ml_enabled": False,
        "direct_market_sizing": True,
        "asset_weights": {"stock": 1.0, "etf": 1.0},
        "strategy_weights": {
            **{value: 1.0 for value in MULTI_TIMEFRAME_STOCK_STRATEGIES.values()},
            **{value: 1.0 for value in MULTI_TIMEFRAME_ETF_STRATEGIES.values()},
        },
        "included_strategies": [
            *MULTI_TIMEFRAME_STOCK_STRATEGIES.values(),
            *MULTI_TIMEFRAME_ETF_STRATEGIES.values(),
        ],
        "excluded_strategies": [],
    },
}


def _deep_merge_dict(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def _normalize_algorithm_key(value: str) -> str:
    key = re.sub(r"[^a-z0-9_]+", "_", str(value or DEFAULT_RECOMMENDATION_ALGORITHM).strip().lower())
    return key.strip("_") or DEFAULT_RECOMMENDATION_ALGORITHM


def _stock_scope_for_code(code: str) -> str:
    code = str(code)[:6]
    if code.startswith(("300", "301")):
        return "cyb"
    if code.startswith(("688", "689")):
        return "kcb"
    return "sh"


def _price_decimals(asset_type: str) -> int:
    return 3 if str(asset_type).lower() == "etf" else 2


def _forecast_sell_price(
    entry_price: float,
    stop_loss: float,
    asset_type: str,
    period: str,
    technical_target: Optional[float] = None,
) -> float:
    """Estimate a numeric sell target from risk/reward and nearby resistance.

    The target is intentionally bounded by holding period so a stale historical
    high cannot produce an obviously unrealistic price. It is a planning level,
    while ``take_profit_rule`` remains the dynamic exit condition.
    """
    entry = _to_float(entry_price)
    if not np.isfinite(entry) or entry <= 0:
        return 0.0

    horizon = str(period or "daily").lower()
    profiles = {
        "daily": {"rr": 1.5, "min_return": 0.03, "max_risk": 0.06, "stock_cap": 0.18, "etf_cap": 0.12},
        "weekly": {"rr": 2.0, "min_return": 0.06, "max_risk": 0.10, "stock_cap": 0.35, "etf_cap": 0.25},
        "monthly": {"rr": 2.5, "min_return": 0.10, "max_risk": 0.15, "stock_cap": 0.60, "etf_cap": 0.40},
    }
    profile = profiles.get(horizon, profiles["daily"])
    stop = _to_float(stop_loss)
    raw_risk = entry - stop if np.isfinite(stop) and 0 < stop < entry else entry * 0.03
    max_risk = profile["max_risk"] * (0.75 if str(asset_type).lower() == "etf" else 1.0)
    risk = min(max(raw_risk, entry * 0.015), entry * max_risk)

    candidates = [
        entry * (1 + profile["min_return"]),
        entry + risk * profile["rr"],
    ]
    technical = _to_float(technical_target)
    if np.isfinite(technical) and technical > entry:
        candidates.append(technical)

    cap_return = profile["etf_cap"] if str(asset_type).lower() == "etf" else profile["stock_cap"]
    target = min(max(candidates), entry * (1 + cap_return))
    return round(float(target), _price_decimals(asset_type))


def _shift_weekdays(value: dt.date, offset: int) -> dt.date:
    """Shift by weekdays; exchange holidays are handled by the report warning."""
    current = value
    steps = int(offset)
    if steps == 0:
        while current.weekday() >= 5:
            current += dt.timedelta(days=1)
        return current
    direction = 1 if steps > 0 else -1
    remaining = abs(steps)
    while remaining:
        current += dt.timedelta(days=direction)
        if current.weekday() < 5:
            remaining -= 1
    return current


def _report_date_window(report_cfg: dict, report_date: dt.date, period: str) -> dict[str, str]:
    defaults = {
        "daily": {
            "buy_start_trade_days": 1,
            "buy_end_trade_days": 3,
            "sell_start_trade_days": 2,
            "sell_end_trade_days": 8,
            "valid_trade_days": 3,
        },
        "weekly": {
            "buy_start_trade_days": 1,
            "buy_end_trade_days": 5,
            "sell_start_trade_days": 5,
            "sell_end_trade_days": 20,
            "valid_trade_days": 5,
        },
        "monthly": {
            "buy_start_trade_days": 1,
            "buy_end_trade_days": 10,
            "sell_start_trade_days": 20,
            "sell_end_trade_days": 60,
            "valid_trade_days": 10,
        },
    }
    horizon = str(period or "daily").lower()
    base = defaults.get(horizon, defaults["daily"])
    raw = (report_cfg or {}).get("date_windows", {}).get(horizon, {})

    def non_negative_int(key: str) -> int:
        try:
            return max(0, int(raw.get(key, base[key])))
        except Exception:
            return int(base[key])

    buy_start_days = non_negative_int("buy_start_trade_days")
    buy_end_days = max(buy_start_days, non_negative_int("buy_end_trade_days"))
    sell_start_days = max(buy_start_days, non_negative_int("sell_start_trade_days"))
    sell_end_days = max(sell_start_days, non_negative_int("sell_end_trade_days"))
    valid_days = max(buy_end_days, non_negative_int("valid_trade_days"))

    buy_start = _shift_weekdays(report_date, buy_start_days)
    buy_end = _shift_weekdays(report_date, buy_end_days)
    sell_start = _shift_weekdays(report_date, sell_start_days)
    sell_end = _shift_weekdays(report_date, sell_end_days)
    valid_until = _shift_weekdays(report_date, valid_days)
    return {
        "recommendation_date": report_date.isoformat(),
        "buy_start": buy_start.isoformat(),
        "buy_end": buy_end.isoformat(),
        "sell_start": sell_start.isoformat(),
        "sell_end": sell_end.isoformat(),
        "valid_from": buy_start.isoformat(),
        "valid_until": valid_until.isoformat(),
        "calendar_note": "日期按工作日估算；如遇A股法定休市，对应区间顺延。",
    }


@dataclass
class SignalRow:
    symbol: str
    name: str
    asset_type: str
    strategy_name: str
    signal_type: str
    score: float
    entry_price: float
    invalid_price: float
    stop_loss: float
    take_profit_rule: str
    max_position_pct: float
    reason: str
    risk_note: str
    trade_action: str = "buy"
    holding_entry_date: str = ""
    holding_trade_days: int = 0
    current_weight_pct: float = 0.0
    high_water_price: float = 0.0
    predicted_sell_price: float = 0.0
    base_score: float = 0.0
    data_trade_date: str = ""
    daily_volume: Optional[float] = None
    daily_amount: Optional[float] = None
    volume_ratio_5: Optional[float] = None
    volume_ratio_20: Optional[float] = None
    amount_ratio_5: Optional[float] = None
    amount_ratio_20: Optional[float] = None
    turnover_rate: Optional[float] = None
    volume_strength: Optional[float] = None
    volume_score: float = 0.0
    volume_state: str = "暂无量能"
    ml_used: bool = False
    ml_model_key: str = ""
    ml_model_label: str = ""
    ml_model_version: str = ""
    ml_feature_version: str = ""
    ml_feature_date: str = ""
    ml_expected_return_pct: float = 0.0
    ml_win_probability: float = 0.0
    ml_expected_upside_pct: float = 0.0
    ml_expected_drawdown_pct: float = 0.0
    ml_uncertainty_pct: float = 0.0
    ml_return_signal_available: bool = False
    ml_probability_signal_available: bool = False
    ml_quality_score: float = 0.0
    ml_confidence: float = 0.0
    ml_score_adjustment: float = 0.0
    ml_calibrated: bool = False
    ml_explanation: str = ""
    ml_features_json: str = ""
    ml_cross_sectional_percentile: float = 0.0
    ml_meta_label_available: bool = False
    ml_meta_trade_probability: float = 0.0
    ml_uncertainty_rejected: bool = False
    ml_trade_decision: str = "规则候选"
    ml_challenger_json: str = ""
    market_regime_bucket: str = "range"
    regime_score_adjustment: float = 0.0
    cycle_used: bool = False
    cycle_key: str = ""
    cycle_label: str = ""
    cycle_signal: str = ""
    cycle_model_key: str = ""
    cycle_model_label: str = ""
    cycle_training_run_id: str = ""
    cycle_top_probability: float = 0.0
    cycle_bottom_probability: float = 0.0
    cycle_rule_top_probability: float = 0.0
    cycle_rule_bottom_probability: float = 0.0
    cycle_quality_score: float = 0.0
    cycle_confidence: float = 0.0
    cycle_explanation: str = ""


class QuantApp:
    def __init__(self) -> None:
        self.root = ROOT
        self.data_cfg = _load_yaml(self.root / "configs" / "data.yaml")
        self.strategy_cfg = _load_yaml(self.root / "configs" / "strategy.yaml")
        self.risk_cfg = _load_yaml(self.root / "configs" / "risk.yaml")
        self.report_cfg = _load_yaml(self.root / "configs" / "report.yaml")
        self.cache_dir = self.root / self.data_cfg.get("cache_dir", "data/cache")
        self.report_dir = self.root / self.data_cfg.get("report_dir", "data/reports")
        self.db_path = self.root / "data" / "quant_data.sqlite"
        self.ml_predictor = MLPredictor(self.root, self.db_path)
        self.ml_challenger_predictor = MLPredictor(self.root, self.db_path)
        self.ml_challenger_predictor.manifest_path = self.root / "data" / "ml_models" / "challenger_manifest.json"
        self.ml_challenger_predictor._latest_feature_cache = self.ml_predictor._latest_feature_cache
        self.cycle_predictor = CyclePredictor(self.root, self.db_path)
        self.ml_predictions_enabled = True
        # 报告、扫描、回测和训练默认只能读取本地数据。只有增量更新入口会显式
        # 开启 allow_remote_data_refresh，避免生成页面内容时偷偷批量访问行情接口。
        self.allow_remote_data_refresh = False
        self.data_update_target_date: Optional[dt.date] = None
        # 专用更新任务可注入统一时钟，确保计划、冷却和状态时间使用同一时刻；
        # 普通页面不设置时仍使用当前本地时间。
        self.data_update_now: Optional[dt.datetime] = None
        self.akshare_client = None
        # 兼容旧脚本/测试；新更新流程不再使用“强制所有标的联网”的语义。
        self.force_data_refresh = False
        self.last_aux_update_summary: dict = {}
        self.last_run_id = ""
        self.today = dt.date.today()
        self._history_frame_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
        self._stock_history_name_cache: Optional[dict[str, str]] = None
        self._instrument_metrics_cache: dict[int, tuple[pd.DataFrame, Optional[dict]]] = {}
        self._period_signal_cache: dict[tuple[str, str, str], tuple[list[SignalRow], list[SignalRow]]] = {}
        self._report_market_cache: dict[tuple[str, str, str], dict] = {}
        self._aux_data_memory_cache: Optional[dict] = None
        for sub in ["quotes", "spot", "stock_hist", "etf_hist", "history_meta/stock", "history_meta/etf", "update_meta", "calendar", "etf", "lhb", "margin", "announcements", "northbound"]:
            _ensure_dir(self.cache_dir / sub)
        for sub in ["daily", "weekly", "monthly"]:
            _ensure_dir(self.report_dir / sub)

    def _algorithm_definitions(self) -> tuple[str, dict[str, dict]]:
        raw = self.strategy_cfg.get("recommendation_algorithms", {})
        raw_definitions = raw.get("definitions", {}) if isinstance(raw, dict) else {}
        if not isinstance(raw_definitions, dict):
            raw_definitions = {}

        definitions: dict[str, dict] = {}
        for key, defaults in DEFAULT_RECOMMENDATION_ALGORITHMS.items():
            override = raw_definitions.get(key, {})
            definitions[key] = _deep_merge_dict(defaults, override if isinstance(override, dict) else {})
        for raw_key, override in raw_definitions.items():
            key = _normalize_algorithm_key(raw_key)
            if key in definitions or not isinstance(override, dict):
                continue
            definitions[key] = _deep_merge_dict(DEFAULT_RECOMMENDATION_ALGORITHMS[DEFAULT_RECOMMENDATION_ALGORITHM], override)

        # 机器学习候选自动映射为独立推荐算法，避免训练中心已有模型、报告按钮却缺少入口。
        for model_key, model_label in MODEL_LABELS.items():
            key = f"ml_{model_key}"
            if key in definitions:
                continue
            definitions[key] = _deep_merge_dict(DEFAULT_RECOMMENDATION_ALGORITHMS[DEFAULT_RECOMMENDATION_ALGORITHM], {
                "label": f"ML·{model_label}",
                "version": "3.0",
                "description": f"只使用已通过样本外门槛的{model_label}能力生成推荐；未通过的周期明确显示为不可用。",
                "min_algorithm_score": 25.0,
                "max_stop_risk_pct": 0.18,
                "min_reward_risk": 0.6,
                "risk_penalty": 0.5,
                "reward_risk_bonus": 1.0,
                "observation_weight": 0.70,
                "ml_enabled": True,
                "ml_required": True,
                "ml_model_key": model_key,
                "ml_blend_weight": 0.75,
                "ml_score_weight": 2.0,
                "ml_min_probability": 0.50,
                "ml_min_expected_return_pct": 0.0,
                "ml_min_quality": 0.25,
                "ml_adjust_sell_target": True,
                "ml_adjust_stop_loss": True,
                "ml_scale_position": True,
                "asset_weights": {"stock": 1.0, "etf": 1.05},
                "strategy_weights": {},
                "excluded_strategies": [],
            })

        disabled = {
            _normalize_algorithm_key(item)
            for item in (raw.get("disabled", []) if isinstance(raw, dict) else [])
            if str(item).strip()
        }
        definitions = {key: value for key, value in definitions.items() if key not in disabled}

        default_key = _normalize_algorithm_key(raw.get("default", DEFAULT_RECOMMENDATION_ALGORITHM) if isinstance(raw, dict) else DEFAULT_RECOMMENDATION_ALGORITHM)
        if default_key not in definitions:
            default_key = DEFAULT_RECOMMENDATION_ALGORITHM
        return default_key, definitions

    def recommendation_algorithm_catalog(self) -> dict:
        default_key, definitions = self._algorithm_definitions()
        algorithms = []
        for key, profile in definitions.items():
            parameters = dict(profile)
            parameters["signal_engine_version"] = SIGNAL_ENGINE_VERSION
            algorithms.append({
                "key": key,
                "label": str(profile.get("label", key)),
                "version": str(profile.get("version", "1.0")),
                "description": str(profile.get("description", "")),
                "signal_engine_version": SIGNAL_ENGINE_VERSION,
                "parameters": parameters,
            })
        return {
            "default": default_key,
            "signal_engine_version": SIGNAL_ENGINE_VERSION,
            "algorithms": algorithms,
        }

    def _algorithm_profile(self, algorithm: str | None) -> tuple[str, dict]:
        default_key, definitions = self._algorithm_definitions()
        key = _normalize_algorithm_key(algorithm or default_key)
        if key not in definitions:
            raise ValueError(f"unknown recommendation algorithm: {key}")
        profile = dict(definitions[key])
        profile["key"] = key
        profile["signal_engine_version"] = SIGNAL_ENGINE_VERSION
        return key, profile

    @staticmethod
    def _signal_trade_metrics(signal: SignalRow) -> tuple[float, float, float]:
        entry = _to_float(signal.entry_price)
        stop = _to_float(signal.stop_loss)
        target = _to_float(signal.predicted_sell_price)
        if not np.isfinite(entry) or entry <= 0:
            return 1.0, 0.0, 0.0
        risk_pct = (entry - stop) / entry if np.isfinite(stop) and 0 < stop < entry else 0.03
        reward_pct = (target - entry) / entry if np.isfinite(target) and target > entry else 0.0
        reward_risk = reward_pct / risk_pct if risk_pct > 0 else 0.0
        return float(max(0.0, risk_pct)), float(max(0.0, reward_pct)), float(max(0.0, reward_risk))

    def _apply_machine_learning_overlay(
        self,
        signals: list[SignalRow],
        period: str,
        profile: dict,
    ) -> tuple[list[SignalRow], dict]:
        ml_cfg = self.strategy_cfg.get("machine_learning", {})
        globally_enabled = bool(ml_cfg.get("enabled", True)) if isinstance(ml_cfg, dict) else True
        profile_enabled = bool(profile.get("ml_enabled", False))
        runtime = {
            "enabled": globally_enabled and profile_enabled and self.ml_predictions_enabled,
            "available": False,
            "training_run_id": "",
            "model_key": str(profile.get("ml_model_key", "ensemble")),
            "predicted_count": 0,
            "fallback_count": 0,
            "meta_passed_count": 0,
            "meta_rejected_count": 0,
            "uncertainty_rejected_count": 0,
            "cross_sectional_ranked_count": 0,
            "message": "当前算法未启用机器学习融合",
        }
        if not runtime["enabled"]:
            if globally_enabled and profile_enabled and not self.ml_predictions_enabled:
                runtime["message"] = "当前执行环境已关闭机器学习预测，以防止历史截点使用未来训练模型"
            return signals, runtime
        if not self.ml_predictor.available:
            runtime["message"] = "尚无可用训练模型，已保留规则模型安全回退"
            runtime["fallback_count"] = len(signals)
            return signals, runtime

        def number(name: str, default: float) -> float:
            value = _to_float(profile.get(name, default))
            return float(value) if np.isfinite(value) else float(default)

        def prediction_number(name: str, default: float) -> float:
            value = _to_float(prediction.get(name, default))
            return float(value) if np.isfinite(value) else float(default)

        blend_weight = float(np.clip(number("ml_blend_weight", 0.35), 0.0, 1.0))
        score_weight = float(np.clip(number("ml_score_weight", 1.0), 0.0, 10.0))
        adjust_target = bool(profile.get("ml_adjust_sell_target", True))
        adjust_stop = bool(profile.get("ml_adjust_stop_loss", True))
        scale_position = bool(profile.get("ml_scale_position", True))
        model_key = str(profile.get("ml_model_key", "ensemble") or "ensemble")
        cross_sectional_enabled = bool(ml_cfg.get("cross_sectional_enabled", True))
        cross_sectional_weight = float(ml_cfg.get("cross_sectional_score_weight", 8.0))
        meta_label_enabled = bool(ml_cfg.get("meta_label_enabled", True))
        meta_label_min_probability = float(ml_cfg.get("meta_label_min_probability", 0.52))
        meta_label_min_samples = int(ml_cfg.get("meta_label_min_samples", 100))
        uncertainty_rejection_enabled = bool(ml_cfg.get("uncertainty_rejection_enabled", True))
        uncertainty_max_pct = float(ml_cfg.get("uncertainty_max_pct", 8.0))
        uncertainty_min_confidence = float(ml_cfg.get("uncertainty_min_confidence", 0.35))
        return_caps = {
            "daily": {"stock": 18.0, "etf": 12.0},
            "weekly": {"stock": 35.0, "etf": 25.0},
            "monthly": {"stock": 60.0, "etf": 40.0},
        }
        history_cache: dict[tuple[str, str], pd.DataFrame] = {}
        output: list[SignalRow] = []
        for signal in signals:
            history_key = (signal.asset_type, signal.symbol)
            if history_key not in history_cache:
                history_cache[history_key] = (
                    self._get_etf_hist(signal.symbol)
                    if signal.asset_type == "etf"
                    else self._get_stock_hist(signal.symbol)
                )
            prediction = self.ml_predictor.predict(
                history_cache[history_key],
                period,
                signal.asset_type,
                signal=signal,
                model_key=model_key,
            )
            if not prediction.get("available"):
                runtime["fallback_count"] += 1
                output.append(signal)
                continue

            entry = _to_float(signal.entry_price)
            rule_target = _to_float(signal.predicted_sell_price)
            rule_stop = _to_float(signal.stop_loss)
            expected_return = prediction_number("expected_return_pct", 0.0)
            win_probability = float(np.clip(prediction_number("win_probability", 0.5), 0.0, 1.0))
            expected_upside = prediction_number("expected_upside_pct", max(0.0, expected_return))
            expected_drawdown = prediction_number("expected_drawdown_pct", -3.0)
            uncertainty = max(0.0, prediction_number("uncertainty_pct", 0.0))
            quality = float(np.clip(prediction_number("quality_score", 0.0), 0.0, 1.0))
            confidence = float(np.clip(prediction_number("confidence", 0.0), 0.0, 1.0))
            return_signal_available = bool(prediction.get("return_signal_available"))
            probability_signal_available = bool(prediction.get("probability_signal_available"))
            meta_label_available = bool(prediction.get("meta_label_available"))
            meta_trade_probability = float(np.clip(prediction_number("meta_trade_probability", win_probability), 0.0, 1.0))
            meta_sample_count = int(prediction.get("probability_calibration_sample_count") or 0)
            uncertainty_rejected = bool(
                uncertainty_rejection_enabled
                and (uncertainty > uncertainty_max_pct or confidence < uncertainty_min_confidence)
            )
            meta_rejected = bool(
                meta_label_enabled and meta_label_available and meta_sample_count >= meta_label_min_samples
                and meta_trade_probability < meta_label_min_probability
            )
            trade_decision = (
                "拒绝：不确定性过高" if uncertainty_rejected
                else "拒绝：Meta-label不通过" if meta_rejected
                else "通过ML交易门禁"
            )
            if uncertainty_rejected:
                runtime["uncertainty_rejected_count"] += 1
            elif meta_rejected:
                runtime["meta_rejected_count"] += 1
            elif meta_label_available:
                runtime["meta_passed_count"] += 1
            effective_blend_weight = blend_weight * float(np.clip(0.35 + confidence, 0.35, 1.0))

            challenger_prediction = {}
            if self.ml_challenger_predictor.available:
                challenger_prediction = self.ml_challenger_predictor.predict(
                    history_cache[history_key], period, signal.asset_type,
                    signal=signal, model_key="ensemble",
                )
            challenger_json = json.dumps({
                key: challenger_prediction.get(key) for key in [
                    "available", "training_run_id", "model_key", "model_label",
                    "expected_return_pct", "win_probability", "meta_trade_probability",
                    "uncertainty_pct", "confidence", "calibrated",
                ]
            }, ensure_ascii=False, sort_keys=True) if challenger_prediction.get("available") else ""

            adjusted_target = rule_target
            if adjust_target and np.isfinite(entry) and entry > 0:
                rule_target_pct = max(0.0, (rule_target / entry - 1.0) * 100.0) if np.isfinite(rule_target) else 0.0
                ml_target_pct = max(1.0, expected_return, expected_upside * 0.60 - uncertainty * 0.15)
                cap = return_caps.get(period, return_caps["daily"]).get(signal.asset_type, 18.0)
                ml_target_pct = float(np.clip(ml_target_pct, 1.0, cap))
                blended_target_pct = (1.0 - effective_blend_weight) * rule_target_pct + effective_blend_weight * ml_target_pct
                adjusted_target = round(entry * (1.0 + blended_target_pct / 100.0), _price_decimals(signal.asset_type))

            adjusted_stop = rule_stop
            if adjust_stop and np.isfinite(entry) and entry > 0:
                predicted_risk_pct = float(np.clip(abs(min(expected_drawdown, -1.5)) + uncertainty * 0.15, 1.5, 20.0))
                ml_stop = entry * (1.0 - predicted_risk_pct / 100.0)
                if np.isfinite(rule_stop) and 0 < rule_stop < entry:
                    blended_stop = (1.0 - effective_blend_weight) * rule_stop + effective_blend_weight * ml_stop
                    # 机器学习只能收紧规则止损，不能把原有风险边界放宽。
                    adjusted_stop = max(rule_stop, blended_stop)
                else:
                    adjusted_stop = ml_stop
                adjusted_stop = round(float(adjusted_stop), _price_decimals(signal.asset_type))

            adjusted_position = _to_float(signal.max_position_pct)
            if not np.isfinite(adjusted_position):
                adjusted_position = 0.0
            if scale_position and adjusted_position > 0:
                probability_edge = float(np.clip((win_probability - 0.42) / 0.30, 0.0, 1.0)) if probability_signal_available else 0.35
                expected_edge = float(np.clip((expected_return + 1.0) / 8.0, 0.0, 1.0)) if return_signal_available else 0.35
                position_multiplier = float(np.clip(0.20 + 0.80 * (0.45 * confidence + 0.35 * probability_edge + 0.20 * expected_edge), 0.20, 1.0))
                adjusted_position *= position_multiplier

            return_edge = expected_return * 1.5 if return_signal_available else 0.0
            probability_edge = (win_probability - 0.5) * 40.0 if probability_signal_available else 0.0
            quality_edge = (quality - 0.50) * 4.0
            score_adjustment = score_weight * max(0.20, confidence) * (
                return_edge + probability_edge + quality_edge - uncertainty * 0.20
            )
            capability_text = "、".join([
                label for enabled, label in [
                    (return_signal_available, "收益排序"),
                    (probability_signal_available, "涨跌概率"),
                ] if enabled
            ]) or "真实结果校准"
            return_text = f"预期{period}净收益 {expected_return:+.2f}%" if return_signal_available else "收益回归未通过门槛"
            probability_text = f"上涨概率 {win_probability * 100:.1f}%" if probability_signal_available else "方向分类未通过门槛"
            explanation = (
                f"{prediction.get('model_label', model_key)}（已验证能力：{capability_text}）：{return_text}，"
                f"{probability_text}，预期区间 {expected_drawdown:.2f}%~{expected_upside:+.2f}%，"
                f"置信度 {confidence * 100:.1f}%"
            )
            output.append(replace(
                signal,
                predicted_sell_price=adjusted_target,
                stop_loss=adjusted_stop,
                max_position_pct=round(float(adjusted_position), 4),
                ml_used=True,
                ml_model_key=str(prediction.get("model_key") or model_key),
                ml_model_label=str(prediction.get("model_label") or model_key),
                ml_model_version=str(prediction.get("model_version") or ""),
                ml_feature_version=str(prediction.get("feature_version") or FEATURE_VERSION),
                ml_feature_date=str(prediction.get("feature_date") or ""),
                ml_expected_return_pct=round(float(expected_return), 4),
                ml_win_probability=round(float(win_probability), 6),
                ml_expected_upside_pct=round(float(expected_upside), 4),
                ml_expected_drawdown_pct=round(float(expected_drawdown), 4),
                ml_uncertainty_pct=round(float(uncertainty), 4),
                ml_return_signal_available=return_signal_available,
                ml_probability_signal_available=probability_signal_available,
                ml_quality_score=round(float(quality), 6),
                ml_confidence=round(float(confidence), 6),
                ml_score_adjustment=round(float(score_adjustment), 4),
                ml_calibrated=bool(prediction.get("calibrated")),
                ml_meta_label_available=meta_label_available,
                ml_meta_trade_probability=round(meta_trade_probability, 6),
                ml_uncertainty_rejected=uncertainty_rejected,
                ml_trade_decision=trade_decision,
                ml_challenger_json=challenger_json,
                ml_explanation=explanation,
                ml_features_json=json.dumps(prediction.get("features") or {}, ensure_ascii=False, sort_keys=True),
            ))
            runtime["predicted_count"] += 1

        if cross_sectional_enabled:
            rankable_indexes = [
                index for index, signal in enumerate(output)
                if signal.ml_used and signal.ml_return_signal_available
            ]
            if rankable_indexes:
                runtime["cross_sectional_ranked_count"] = len(rankable_indexes)
                values = pd.Series([output[index].ml_expected_return_pct for index in rankable_indexes], dtype=float)
                percentiles = values.rank(method="average", pct=True).to_list()
                for index, percentile in zip(rankable_indexes, percentiles):
                    signal = output[index]
                    rank_adjustment = (float(percentile) - 0.5) * 2.0 * cross_sectional_weight
                    output[index] = replace(
                        signal,
                        ml_cross_sectional_percentile=round(float(percentile), 6),
                        ml_score_adjustment=round(float(signal.ml_score_adjustment + rank_adjustment), 4),
                        ml_explanation=(
                            f"{signal.ml_explanation}；当日横截面强度分位 {float(percentile) * 100:.1f}%，"
                            f"Meta-label交易概率 {signal.ml_meta_trade_probability * 100:.1f}%，"
                            f"门禁结论：{signal.ml_trade_decision}"
                        ),
                    )

        runtime["available"] = runtime["predicted_count"] > 0
        runtime["training_run_id"] = self.ml_predictor.training_run_id
        runtime["message"] = (
            f"已使用训练版本 {runtime['training_run_id']} 为 {runtime['predicted_count']} 条信号生成机器学习预测；"
            f"{runtime['fallback_count']} 条因特征不足使用规则回退"
        )
        return output, runtime

    def _apply_recommendation_algorithm(
        self,
        signals: list[SignalRow],
        period: str,
        algorithm: str | None,
        market: dict | None = None,
    ) -> tuple[str, dict, list[SignalRow]]:
        key, profile = self._algorithm_profile(algorithm)
        period_override = (
            profile.get("period_overrides", {}).get(period, {})
            if isinstance(profile.get("period_overrides"), dict)
            else {}
        )
        if isinstance(period_override, dict):
            profile = _deep_merge_dict(profile, period_override)
        signals, ml_runtime = self._apply_machine_learning_overlay(signals, period, profile)
        profile["ml_runtime"] = ml_runtime

        def number(name: str, default: float) -> float:
            value = _to_float(profile.get(name, default))
            return float(value) if np.isfinite(value) else float(default)

        min_score = number("min_algorithm_score", -999.0)
        min_base_score = number("min_base_score", -999.0)
        max_risk = number("max_stop_risk_pct", 1.0)
        min_reward_risk = number("min_reward_risk", 0.0)
        risk_penalty = number("risk_penalty", 0.0)
        reward_risk_bonus = number("reward_risk_bonus", 0.0)
        observation_weight = number("observation_weight", 1.0)
        strategy_weights = profile.get("strategy_weights", {}) if isinstance(profile.get("strategy_weights"), dict) else {}
        strategy_bonuses = profile.get("strategy_bonuses", {}) if isinstance(profile.get("strategy_bonuses"), dict) else {}
        asset_weights = profile.get("asset_weights", {}) if isinstance(profile.get("asset_weights"), dict) else {}
        excluded = {str(item) for item in profile.get("excluded_strategies", []) if str(item).strip()}
        included = {str(item) for item in profile.get("included_strategies", []) if str(item).strip()}
        observation_strategies = {"stock_observation", "etf_rotation_spot_fallback"}
        ml_required = bool(profile.get("ml_required", False))
        ml_min_probability = number("ml_min_probability", 0.0)
        ml_min_expected_return_pct = number("ml_min_expected_return_pct", -999.0)
        ml_min_quality = number("ml_min_quality", 0.0)
        ml_require_return_signal = bool(profile.get("ml_require_return_signal", False))
        ml_require_probability_signal = bool(profile.get("ml_require_probability_signal", False))
        cycle_required = bool(profile.get("cycle_required", False))
        direct_market_sizing = bool(profile.get("direct_market_sizing", False))
        ml_cfg = self.strategy_cfg.get("machine_learning", {}) if isinstance(self.strategy_cfg.get("machine_learning"), dict) else {}
        cross_sectional_min = float(ml_cfg.get("cross_sectional_min_percentile", 0.55))
        market_context = market or getattr(self, "_recommendation_market_context", {})
        regime_text = str((market_context or {}).get("regime") or "").lower()
        if any(token in regime_text for token in ["可交易", "偏多", "进攻", "strong", "trend"]):
            regime_bucket = "trend"
        elif any(token in regime_text for token in ["防守", "偏弱", "下跌", "weak", "bear"]):
            regime_bucket = "decline"
        else:
            regime_bucket = "range"
        regime_policy = {
            "trend": {"position_multiplier": 1.0, "preferred": {"daily_trigger", "daily_etf_trigger", "weekly_trend_continuation", "monthly_core_allocation"}, "bonus": 4.0},
            "range": {"position_multiplier": 0.8, "preferred": {"daily_low_buy", "weekly_etf_rotation", "monthly_core_allocation"}, "bonus": 3.0},
            "decline": {"position_multiplier": 0.5, "preferred": {"daily_etf_trigger", "weekly_etf_rotation"}, "bonus": 1.0},
        }[regime_bucket]

        selected: list[SignalRow] = []
        for signal in signals:
            if cycle_required and not signal.cycle_used:
                continue
            if ml_required and not signal.ml_used:
                continue
            if signal.ml_used:
                if signal.ml_uncertainty_rejected or signal.ml_trade_decision.startswith("拒绝"):
                    continue
                if ml_required and signal.ml_return_signal_available and signal.ml_cross_sectional_percentile < cross_sectional_min:
                    continue
                if signal.ml_quality_score < ml_min_quality:
                    continue
                if ml_require_return_signal and not signal.ml_return_signal_available:
                    continue
                if ml_require_probability_signal and not signal.ml_probability_signal_available:
                    continue
                if signal.ml_probability_signal_available and signal.ml_win_probability < ml_min_probability:
                    continue
                if signal.ml_return_signal_available and signal.ml_expected_return_pct < ml_min_expected_return_pct:
                    continue
            if signal.strategy_name in excluded:
                continue
            if included and signal.strategy_name not in included:
                continue
            is_cycle_top = signal.cycle_used and signal.cycle_signal == "top"
            is_risk_action = signal.trade_action in {"reduce", "sell"}
            if not is_cycle_top and not is_risk_action and (
                not np.isfinite(_to_float(signal.predicted_sell_price))
                or _to_float(signal.predicted_sell_price) <= _to_float(signal.entry_price)
            ):
                signal.predicted_sell_price = _forecast_sell_price(
                    signal.entry_price,
                    signal.stop_loss,
                    signal.asset_type,
                    period,
                )
            risk_pct, _, reward_risk = (
                (0.0, 0.0, 0.0)
                if is_cycle_top or is_risk_action
                else self._signal_trade_metrics(signal)
            )
            if not is_cycle_top and not is_risk_action and (risk_pct > max_risk or reward_risk < min_reward_risk):
                continue

            raw_base = _to_float(signal.base_score)
            base_score = raw_base if np.isfinite(raw_base) and raw_base != 0 else _to_float(signal.score)
            if not np.isfinite(base_score):
                continue
            if base_score < min_base_score:
                continue
            strategy_weight = _to_float(strategy_weights.get(signal.strategy_name, 1.0))
            asset_weight = _to_float(asset_weights.get(signal.asset_type, 1.0))
            strategy_bonus = _to_float(strategy_bonuses.get(signal.strategy_name, 0.0))
            if not np.isfinite(strategy_weight):
                strategy_weight = 1.0
            if not np.isfinite(asset_weight):
                asset_weight = 1.0
            if not np.isfinite(strategy_bonus):
                strategy_bonus = 0.0
            if signal.strategy_name in observation_strategies:
                strategy_weight *= observation_weight
            regime_adjustment = (
                0.0
                if direct_market_sizing
                else (
                    float(regime_policy["bonus"])
                    if signal.strategy_name in regime_policy["preferred"]
                    else (-4.0 if regime_bucket == "decline" else -1.0)
                )
            )

            algorithm_score = (
                base_score * strategy_weight * asset_weight
                + strategy_bonus
                - risk_pct * 100 * risk_penalty
                + min(reward_risk, 5.0) * reward_risk_bonus
                + signal.ml_score_adjustment
                + regime_adjustment
            )
            if algorithm_score < min_score:
                continue
            selected.append(replace(
                signal,
                score=round(float(algorithm_score), 2),
                base_score=round(float(base_score), 2),
                max_position_pct=round(float(
                    max(0.0, _to_float(signal.max_position_pct) if np.isfinite(_to_float(signal.max_position_pct)) else 0.0)
                    * (1.0 if direct_market_sizing else regime_policy["position_multiplier"])
                ), 4),
                market_regime_bucket=regime_bucket,
                regime_score_adjustment=regime_adjustment,
            ))
        selected.sort(key=lambda item: (item.score, item.base_score, item.symbol), reverse=True)
        return key, profile, selected

    def _ensure_recommendation_tables(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with RECOMMENDATION_DB_WRITE_LOCK, sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS recommendation_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    report_date TEXT NOT NULL,
                    period TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    algorithm_key TEXT NOT NULL,
                    algorithm_label TEXT NOT NULL,
                    algorithm_version TEXT NOT NULL,
                    algorithm_description TEXT,
                    config_hash TEXT NOT NULL,
                    config_snapshot TEXT NOT NULL,
                    algorithm_config TEXT NOT NULL,
                    market_regime TEXT,
                    market_position REAL,
                    market_reason TEXT,
                    base_candidate_count INTEGER NOT NULL,
                    recommendation_count INTEGER NOT NULL,
                    report_path TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recommendation_items (
                    run_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT,
                    asset_type TEXT,
                    strategy_name TEXT,
                    signal_type TEXT,
                    trade_action TEXT NOT NULL DEFAULT 'buy',
                    holding_entry_date TEXT,
                    holding_age_trade_days INTEGER,
                    current_weight_pct REAL,
                    high_water_price REAL,
                    base_score REAL,
                    algorithm_score REAL,
                    entry_price REAL,
                    predicted_sell_price REAL,
                    invalid_price REAL,
                    stop_loss REAL,
                    max_position_pct REAL,
                    reward_risk_ratio REAL,
                    data_trade_date TEXT,
                    daily_volume REAL,
                    daily_amount REAL,
                    volume_ratio_5 REAL,
                    volume_ratio_20 REAL,
                    amount_ratio_5 REAL,
                    amount_ratio_20 REAL,
                    turnover_rate REAL,
                    volume_strength REAL,
                    volume_score REAL NOT NULL DEFAULT 0,
                    volume_state TEXT,
                    buy_start TEXT,
                    buy_end TEXT,
                    sell_start TEXT,
                    sell_end TEXT,
                    valid_until TEXT,
                    take_profit_rule TEXT,
                    reason TEXT,
                    risk_note TEXT,
                    ml_used INTEGER NOT NULL DEFAULT 0,
                    ml_model_key TEXT,
                    ml_model_label TEXT,
                    ml_model_version TEXT,
                    ml_feature_version TEXT,
                    ml_feature_date TEXT,
                    ml_expected_return_pct REAL,
                    ml_win_probability REAL,
                    ml_expected_upside_pct REAL,
                    ml_expected_drawdown_pct REAL,
                    ml_uncertainty_pct REAL,
                    ml_return_signal_available INTEGER NOT NULL DEFAULT 0,
                    ml_probability_signal_available INTEGER NOT NULL DEFAULT 0,
                    ml_quality_score REAL,
                    ml_confidence REAL,
                    ml_score_adjustment REAL,
                    ml_calibrated INTEGER NOT NULL DEFAULT 0,
                    ml_explanation TEXT,
                    ml_cross_sectional_percentile REAL,
                    ml_meta_label_available INTEGER NOT NULL DEFAULT 0,
                    ml_meta_trade_probability REAL,
                    ml_uncertainty_rejected INTEGER NOT NULL DEFAULT 0,
                    ml_trade_decision TEXT,
                    ml_challenger_json TEXT,
                    market_regime_bucket TEXT,
                    regime_score_adjustment REAL,
                    cycle_used INTEGER NOT NULL DEFAULT 0,
                    cycle_key TEXT,
                    cycle_label TEXT,
                    cycle_signal TEXT,
                    cycle_model_key TEXT,
                    cycle_model_label TEXT,
                    cycle_training_run_id TEXT,
                    cycle_top_probability REAL,
                    cycle_bottom_probability REAL,
                    cycle_rule_top_probability REAL,
                    cycle_rule_bottom_probability REAL,
                    cycle_quality_score REAL,
                    cycle_confidence REAL,
                    cycle_explanation TEXT,
                    outcome_status TEXT NOT NULL DEFAULT 'pending',
                    entry_fill_price REAL,
                    exit_price REAL,
                    return_pct REAL,
                    max_gain_pct REAL,
                    max_drawdown_pct REAL,
                    evaluated_at TEXT,
                    PRIMARY KEY (run_id, rank),
                    FOREIGN KEY (run_id) REFERENCES recommendation_runs(run_id)
                );
                CREATE INDEX IF NOT EXISTS idx_recommendation_runs_lookup
                    ON recommendation_runs(report_date, period, scope, algorithm_key);
                CREATE INDEX IF NOT EXISTS idx_recommendation_items_symbol
                    ON recommendation_items(symbol, outcome_status);
            """)
            ensure_backtest_schema(conn)
            existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(recommendation_items)")}
            item_columns = {
                "trade_action": "TEXT NOT NULL DEFAULT 'buy'",
                "holding_entry_date": "TEXT",
                "holding_age_trade_days": "INTEGER",
                "current_weight_pct": "REAL",
                "high_water_price": "REAL",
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
                "ml_used": "INTEGER NOT NULL DEFAULT 0",
                "ml_model_key": "TEXT",
                "ml_model_label": "TEXT",
                "ml_model_version": "TEXT",
                "ml_feature_version": "TEXT",
                "ml_feature_date": "TEXT",
                "ml_expected_return_pct": "REAL",
                "ml_win_probability": "REAL",
                "ml_expected_upside_pct": "REAL",
                "ml_expected_drawdown_pct": "REAL",
                "ml_uncertainty_pct": "REAL",
                "ml_return_signal_available": "INTEGER NOT NULL DEFAULT 0",
                "ml_probability_signal_available": "INTEGER NOT NULL DEFAULT 0",
                "ml_quality_score": "REAL",
                "ml_confidence": "REAL",
                "ml_score_adjustment": "REAL",
                "ml_calibrated": "INTEGER NOT NULL DEFAULT 0",
                "ml_explanation": "TEXT",
                "ml_cross_sectional_percentile": "REAL",
                "ml_meta_label_available": "INTEGER NOT NULL DEFAULT 0",
                "ml_meta_trade_probability": "REAL",
                "ml_uncertainty_rejected": "INTEGER NOT NULL DEFAULT 0",
                "ml_trade_decision": "TEXT",
                "ml_challenger_json": "TEXT",
                "market_regime_bucket": "TEXT",
                "regime_score_adjustment": "REAL",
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
            for column, sql_type in item_columns.items():
                if column not in existing_columns:
                    conn.execute(f"ALTER TABLE recommendation_items ADD COLUMN {column} {sql_type}")
            ensure_ml_schema(conn)
            ensure_cycle_schema(conn)
            ensure_platform_metadata(conn)

    def _config_snapshot(self) -> tuple[str, str]:
        payload = {
            "data": self.data_cfg,
            "strategy": self.strategy_cfg,
            "risk": self.risk_cfg,
            "report": self.report_cfg,
        }
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest(), text

    def _record_recommendation_run(
        self,
        run_id: str,
        period: str,
        scope: str,
        algorithm_key: str,
        algorithm_profile: dict,
        market: dict,
        base_signals: list[SignalRow],
        selected_signals: list[SignalRow],
        report_path: Path,
    ) -> None:
        self._ensure_recommendation_tables()
        config_hash, config_snapshot = self._config_snapshot()
        window_period = "daily" if algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY else period
        date_window = _report_date_window(self.report_cfg, self.today, window_period)
        try:
            relative_report_path = report_path.relative_to(self.root).as_posix()
        except Exception:
            relative_report_path = str(report_path)
        created_at = dt.datetime.now().isoformat(timespec="seconds")
        run_row = (
            run_id,
            created_at,
            self.today.isoformat(),
            period,
            _normalize_scope(scope),
            algorithm_key,
            str(algorithm_profile.get("label", algorithm_key)),
            str(algorithm_profile.get("version", "1.0")),
            str(algorithm_profile.get("description", "")),
            config_hash,
            config_snapshot,
            json.dumps(algorithm_profile, ensure_ascii=False, sort_keys=True, default=str),
            str(market.get("regime", "")),
            _to_float(market.get("position", 0.0)),
            str(market.get("reason", "")),
            len(base_signals),
            len(selected_signals),
            relative_report_path,
            "complete",
        )
        item_rows = []
        prediction_rows = []
        shadow_rows = []
        for rank, signal in enumerate(selected_signals, start=1):
            _, _, reward_risk = self._signal_trade_metrics(signal)
            item_rows.append((
                run_id,
                rank,
                signal.symbol,
                signal.name,
                signal.asset_type,
                signal.strategy_name,
                signal.signal_type,
                signal.trade_action,
                signal.holding_entry_date,
                int(signal.holding_trade_days or 0),
                signal.current_weight_pct,
                signal.high_water_price,
                signal.base_score,
                signal.score,
                signal.entry_price,
                signal.predicted_sell_price,
                signal.invalid_price,
                signal.stop_loss,
                signal.max_position_pct,
                round(reward_risk, 4),
                signal.data_trade_date,
                signal.daily_volume,
                signal.daily_amount,
                signal.volume_ratio_5,
                signal.volume_ratio_20,
                signal.amount_ratio_5,
                signal.amount_ratio_20,
                signal.turnover_rate,
                signal.volume_strength,
                signal.volume_score,
                signal.volume_state,
                date_window["buy_start"],
                date_window["buy_end"],
                date_window["sell_start"],
                date_window["sell_end"],
                date_window["valid_until"],
                signal.take_profit_rule,
                signal.reason,
                signal.risk_note,
                int(bool(signal.ml_used)),
                signal.ml_model_key,
                signal.ml_model_label,
                signal.ml_model_version,
                signal.ml_feature_version,
                signal.ml_feature_date,
                signal.ml_expected_return_pct if signal.ml_used else None,
                signal.ml_win_probability if signal.ml_used else None,
                signal.ml_expected_upside_pct if signal.ml_used else None,
                signal.ml_expected_drawdown_pct if signal.ml_used else None,
                signal.ml_uncertainty_pct if signal.ml_used else None,
                int(bool(signal.ml_return_signal_available)),
                int(bool(signal.ml_probability_signal_available)),
                signal.ml_quality_score if signal.ml_used else None,
                signal.ml_confidence if signal.ml_used else None,
                signal.ml_score_adjustment if signal.ml_used else None,
                int(bool(signal.ml_calibrated)),
                signal.ml_explanation,
                signal.ml_cross_sectional_percentile if signal.ml_used else None,
                int(bool(signal.ml_meta_label_available)),
                signal.ml_meta_trade_probability if signal.ml_meta_label_available else None,
                int(bool(signal.ml_uncertainty_rejected)),
                signal.ml_trade_decision,
                signal.ml_challenger_json,
                signal.market_regime_bucket,
                signal.regime_score_adjustment,
                int(bool(signal.cycle_used)),
                signal.cycle_key,
                signal.cycle_label,
                signal.cycle_signal,
                signal.cycle_model_key,
                signal.cycle_model_label,
                signal.cycle_training_run_id,
                signal.cycle_top_probability if signal.cycle_used else None,
                signal.cycle_bottom_probability if signal.cycle_used else None,
                signal.cycle_rule_top_probability if signal.cycle_used else None,
                signal.cycle_rule_bottom_probability if signal.cycle_used else None,
                signal.cycle_quality_score if signal.cycle_used else None,
                signal.cycle_confidence if signal.cycle_used else None,
                signal.cycle_explanation,
                "pending",
            ))
            if signal.ml_used:
                prediction_rows.append((
                    run_id,
                    rank,
                    signal.symbol,
                    self.today.isoformat(),
                    period,
                    signal.asset_type,
                    signal.strategy_name,
                    signal.ml_model_key,
                    signal.ml_model_version,
                    signal.ml_feature_version,
                    signal.ml_features_json,
                    signal.ml_expected_return_pct,
                    signal.ml_win_probability,
                    signal.ml_expected_upside_pct,
                    signal.ml_expected_drawdown_pct,
                    signal.ml_uncertainty_pct,
                    signal.ml_confidence,
                    None,
                    "pending",
                    created_at,
                    None,
                ))
            if signal.ml_challenger_json:
                try:
                    challenger = json.loads(signal.ml_challenger_json)
                except Exception:
                    challenger = {}
                if challenger.get("available"):
                    governance_cfg = self.strategy_cfg.get("machine_learning", {})
                    challenger_meta_probability = float(challenger.get("meta_trade_probability") or challenger.get("win_probability") or 0.5)
                    challenger_uncertainty = float(challenger.get("uncertainty_pct") or 0.0)
                    challenger_confidence = float(challenger.get("confidence") or 0.0)
                    would_trade = bool(
                        challenger_meta_probability >= float(governance_cfg.get("meta_label_min_probability", 0.52))
                        and challenger_uncertainty <= float(governance_cfg.get("uncertainty_max_pct", 8.0))
                        and challenger_confidence >= float(governance_cfg.get("uncertainty_min_confidence", 0.35))
                    )
                    shadow_rows.append((
                        run_id, rank, signal.symbol, self.today.isoformat(), period,
                        str(challenger.get("training_run_id") or ""),
                        str(challenger.get("model_key") or "ensemble"),
                        challenger.get("expected_return_pct"), challenger.get("win_probability"),
                        challenger_meta_probability, challenger_uncertainty, challenger_confidence,
                        int(would_trade), None, "pending", created_at, None,
                    ))
        with RECOMMENDATION_DB_WRITE_LOCK, sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM recommendation_items WHERE run_id = ?", (run_id,))
            conn.execute("""
                INSERT OR REPLACE INTO recommendation_runs (
                    run_id, created_at, report_date, period, scope, algorithm_key,
                    algorithm_label, algorithm_version, algorithm_description,
                    config_hash, config_snapshot, algorithm_config, market_regime,
                    market_position, market_reason, base_candidate_count,
                    recommendation_count, report_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, run_row)
            item_insert_columns = [
                "run_id", "rank", "symbol", "name", "asset_type", "strategy_name", "signal_type",
                "trade_action", "holding_entry_date", "holding_age_trade_days", "current_weight_pct", "high_water_price",
                "base_score", "algorithm_score", "entry_price", "predicted_sell_price",
                "invalid_price", "stop_loss", "max_position_pct", "reward_risk_ratio",
                "data_trade_date", "daily_volume", "daily_amount", "volume_ratio_5",
                "volume_ratio_20", "amount_ratio_5", "amount_ratio_20", "turnover_rate",
                "volume_strength", "volume_score", "volume_state",
                "buy_start", "buy_end", "sell_start", "sell_end", "valid_until",
                "take_profit_rule", "reason", "risk_note",
                "ml_used", "ml_model_key", "ml_model_label", "ml_model_version",
                "ml_feature_version", "ml_feature_date", "ml_expected_return_pct",
                "ml_win_probability", "ml_expected_upside_pct", "ml_expected_drawdown_pct",
                "ml_uncertainty_pct", "ml_return_signal_available",
                "ml_probability_signal_available", "ml_quality_score", "ml_confidence",
                "ml_score_adjustment", "ml_calibrated", "ml_explanation",
                "ml_cross_sectional_percentile", "ml_meta_label_available",
                "ml_meta_trade_probability", "ml_uncertainty_rejected",
                "ml_trade_decision", "ml_challenger_json", "market_regime_bucket",
                "regime_score_adjustment",
                "cycle_used", "cycle_key", "cycle_label", "cycle_signal",
                "cycle_model_key", "cycle_model_label", "cycle_training_run_id",
                "cycle_top_probability", "cycle_bottom_probability",
                "cycle_rule_top_probability", "cycle_rule_bottom_probability",
                "cycle_quality_score", "cycle_confidence", "cycle_explanation",
                "outcome_status",
            ]
            conn.executemany(
                f"INSERT INTO recommendation_items ({', '.join(item_insert_columns)}) "
                f"VALUES ({', '.join('?' for _ in item_insert_columns)})",
                item_rows,
            )
            if prediction_rows:
                conn.executemany("""
                    INSERT OR REPLACE INTO ml_prediction_log (
                        recommendation_run_id, rank, symbol, report_date, period,
                        asset_type, strategy_name, model_key, model_version,
                        feature_version, features_json, expected_return_pct,
                        win_probability, expected_upside_pct, expected_drawdown_pct,
                        uncertainty_pct, confidence, actual_return_pct, outcome_status,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, prediction_rows)
            if shadow_rows:
                conn.executemany("""
                    INSERT OR REPLACE INTO ml_shadow_predictions (
                        recommendation_run_id, rank, symbol, report_date, period,
                        challenger_training_run_id, model_key, expected_return_pct,
                        win_probability, meta_trade_probability, uncertainty_pct,
                        confidence, would_trade, actual_return_pct, outcome_status,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, shadow_rows)

    def _snapshot_path(self, scope: str = "all") -> Path:
        scope_key = _normalize_scope(scope)
        suffix = "" if scope_key == "all" else f"_{scope_key}"
        return self.cache_dir / f"signal_snapshot_{self.today.isoformat()}{suffix}.json"

    def _cache_path(self, category: str, key: str) -> Path:
        safe_key = str(key).replace("/", "_").replace(".", "_")
        return self.cache_dir / category / f"{safe_key}.csv"

    def _is_cache_fresh(self, path: Path, max_age_days: Optional[int] = None) -> bool:
        if not path.exists():
            return False
        max_age = self.data_cfg.get("cache_max_age_days", 1) if max_age_days is None else max_age_days
        modified = dt.datetime.fromtimestamp(path.stat().st_mtime).date()
        return (self.today - modified).days <= int(max_age)

    def _read_cache(self, category: str, key: str, max_age_days: Optional[int] = None, allow_stale: bool = True) -> pd.DataFrame:
        path = self._cache_path(category, key)
        if not path.exists():
            return pd.DataFrame()
        if not allow_stale and not self._is_cache_fresh(path, max_age_days=max_age_days):
            return pd.DataFrame()
        try:
            df = pd.read_csv(path)
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
            return df
        except Exception:
            return pd.DataFrame()

    def _write_cache(self, category: str, key: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        path = self._cache_path(category, key)
        _ensure_dir(path.parent)
        df.to_csv(path, index=False, encoding="utf-8-sig")

    def _load_snapshot(self, scope: str = "all") -> dict:
        path = self._snapshot_path(scope)
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("signal_engine_version") != SIGNAL_ENGINE_VERSION:
                return {}
            if payload.get("date") != self.today.isoformat():
                return {}
            if _normalize_scope(payload.get("scope", "all")) != _normalize_scope(scope):
                return {}
            return payload
        except Exception:
            return {}

    def _save_snapshot(self, market: dict, signals: list[SignalRow], aux: dict, scope: str = "all") -> None:
        path = self._snapshot_path(scope)
        payload = {
            "date": self.today.isoformat(),
            "scope": _normalize_scope(scope),
            "signal_engine_version": SIGNAL_ENGINE_VERSION,
            "market": market,
            "signals": [s.__dict__ for s in signals],
            "aux": {
                k: (int(len(v)) if isinstance(v, pd.DataFrame) else 0)
                for k, v in aux.items()
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_akshare(self):
        if self.akshare_client is not None:
            return self.akshare_client
        try:
            import akshare as ak
            return ak
        except Exception:
            return None

    def _remote_refresh_allowed(self) -> bool:
        """只有专用数据更新流程可以联网；force_data_refresh仅作向后兼容。"""
        return bool(self.allow_remote_data_refresh or self.force_data_refresh)

    def _data_target_day(self) -> dt.date:
        value = self.data_update_target_date
        if isinstance(value, dt.datetime):
            return value.date()
        if isinstance(value, dt.date):
            return value
        parsed = parse_date_value(value)
        return parsed or self.today

    def _data_update_clock(self) -> dt.datetime:
        value = self.data_update_now
        if isinstance(value, dt.datetime):
            return value.replace(tzinfo=None)
        return dt.datetime.now().replace(tzinfo=None)

    def _get_spot_a_share(self) -> pd.DataFrame:
        cached = self._read_cache("spot", "stock_zh_a_spot_em", allow_stale=True)
        if not self._remote_refresh_allowed():
            return cached
        if not self.force_data_refresh and not cached.empty and self._is_cache_fresh(
            self._cache_path("spot", "stock_zh_a_spot_em")
        ):
            return cached
        if not self.data_cfg.get("refresh_stock_spot", True):
            return cached
        ak = self._load_akshare()
        if ak is None:
            return cached
        funcs = [
            "stock_zh_a_spot_em",
            "stock_zh_a_spot",
        ]
        for func in funcs:
            if hasattr(ak, func):
                try:
                    df = getattr(ak, func)()
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        self._write_cache("spot", "stock_zh_a_spot_em", df)
                        return df
                except Exception:
                    continue
        return cached

    def _get_etf_spot(self) -> pd.DataFrame:
        cached = self._read_cache("spot", "fund_etf_spot_em", allow_stale=True)
        if not self._remote_refresh_allowed():
            return cached
        if not self.force_data_refresh and not cached.empty and self._is_cache_fresh(
            self._cache_path("spot", "fund_etf_spot_em")
        ):
            return cached
        ak = self._load_akshare()
        if ak is None:
            return cached
        funcs = [
            "fund_etf_spot_em",
            "fund_name_em",
        ]
        for func in funcs:
            if hasattr(ak, func):
                try:
                    df = getattr(ak, func)()
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        self._write_cache("spot", "fund_etf_spot_em", df)
                        return df
                except Exception:
                    continue
        return cached

    def _history_start_day(self, start_date: Optional[str] = None) -> dt.date:
        raw = start_date or self.data_cfg.get("history_start_date")
        if raw:
            try:
                return min(pd.Timestamp(raw).date(), self.today)
            except Exception:
                pass
        return self.today - dt.timedelta(days=520)

    def _history_coverage_path(self, asset_type: str, cache_key: str) -> Path:
        return self.cache_dir / "history_meta" / asset_type / f"{cache_key}.json"

    def _read_history_coverage(self, asset_type: str, cache_key: str) -> dict:
        return read_json(self._history_coverage_path(asset_type, cache_key))

    def _history_range_was_requested(self, asset_type: str, cache_key: str, target_day: dt.date) -> bool:
        payload = self._read_history_coverage(asset_type, cache_key)
        try:
            requested = pd.Timestamp(payload.get("requested_start")).date()
            return requested <= target_day and int(payload.get("rows") or 0) > 0
        except Exception:
            return False

    def _history_checked_through(self, asset_type: str, cache_key: str, target_day: dt.date) -> bool:
        payload = self._read_history_coverage(asset_type, cache_key)
        checked = parse_date_value(payload.get("last_checked_through"))
        if checked is None or checked < target_day:
            return False
        latest = parse_date_value(payload.get("latest_available"))
        if latest is not None and latest >= target_day:
            return True
        # 旧版会把“返回了旧数据”误写成已检查到目标日。该状态不能永久
        # 阻止重试；真正的空响应只在当日批次内去重，下一天继续核验。
        if latest is not None and checked > latest and int(payload.get("last_result_rows") or 0) > 0:
            return False
        checked_at = pd.to_datetime(payload.get("last_checked_at"), errors="coerce")
        return not pd.isna(checked_at) and checked_at.date() >= self._data_update_clock().date()

    def _write_history_state(self, asset_type: str, cache_key: str, updates: dict) -> dict:
        path = self._history_coverage_path(asset_type, cache_key)
        payload = self._read_history_coverage(asset_type, cache_key)
        payload.update({key: value for key, value in updates.items() if value is not None})
        payload.setdefault("asset_type", asset_type)
        payload.setdefault("symbol", cache_key)
        write_json(path, payload)
        return payload

    def _write_history_coverage(
        self,
        asset_type: str,
        cache_key: str,
        requested_start: dt.date,
        hist: pd.DataFrame,
        source: str,
        adjustment: str,
        *,
        requested_end: dt.date | None = None,
        request_start: dt.date | None = None,
        request_end: dt.date | None = None,
        result_rows: int | None = None,
        checked_through: dt.date | None = None,
    ) -> None:
        if hist.empty:
            return
        dates = pd.to_datetime(hist["trade_date"], errors="coerce").dropna()
        if dates.empty:
            return
        previous = self._read_history_coverage(asset_type, cache_key)
        previous_start = parse_date_value(previous.get("requested_start"))
        confirmed_start = min(
            [value for value in (previous_start, requested_start) if value is not None],
            default=requested_start,
        )
        now_text = self._data_update_clock().isoformat(timespec="seconds")
        payload = {
            "asset_type": asset_type,
            "symbol": cache_key,
            "requested_start": confirmed_start.isoformat(),
            "requested_end": (requested_end or request_end or dates.max().date()).isoformat(),
            "earliest_available": dates.min().date().isoformat(),
            "latest_available": dates.max().date().isoformat(),
            "rows": int(len(hist)),
            "source": f"AkShare.{source}",
            "adjustment": adjustment or "none",
            "updated_at": now_text,
            "last_checked_at": now_text,
            "last_attempted_at": now_text,
            "last_attempted_target": (requested_end or request_end or checked_through or dates.max().date()).isoformat(),
            "last_checked_through": (checked_through or dates.max().date()).isoformat(),
            "last_request_start": (request_start or requested_start).isoformat(),
            "last_request_end": (request_end or requested_end or dates.max().date()).isoformat(),
            "last_result_rows": int(result_rows if result_rows is not None else len(hist)),
            "last_error": "",
            "synthetic_rows": 0,
        }
        self._write_history_state(asset_type, cache_key, payload)

    def _record_history_attempt(
        self,
        asset_type: str,
        cache_key: str,
        target_day: dt.date,
        request_start: dt.date,
        result_rows: int,
        *,
        error: str = "",
        checked: bool = False,
    ) -> None:
        now_text = self._data_update_clock().isoformat(timespec="seconds")
        updates = {
            "last_attempted_at": now_text,
            "last_attempted_target": target_day.isoformat(),
            "last_request_start": request_start.isoformat(),
            "last_request_end": target_day.isoformat(),
            "last_result_rows": int(result_rows),
            "last_error": str(error or ""),
        }
        if checked:
            updates.update({
                "last_checked_at": now_text,
                "last_checked_through": target_day.isoformat(),
            })
        self._write_history_state(asset_type, cache_key, updates)

    def _history_memory_key(self, asset_type: str, cache_key: str, target_day: dt.date) -> tuple[str, str, str]:
        return asset_type, cache_key, target_day.isoformat()

    def _stock_history_name_map(self) -> dict[str, str]:
        """读取当前正式股票名单中的代码和名称。

        增量历史会并发处理大量标的，因此只在当前 ``QuantApp``
        实例中加载一次，避免为每个新标的重复读取 CSV。
        """
        cached = getattr(self, "_stock_history_name_cache", None)
        if isinstance(cached, dict):
            return cached
        with STOCK_NAME_CACHE_LOCK:
            cached = getattr(self, "_stock_history_name_cache", None)
            if isinstance(cached, dict):
                return cached
            universe = self._stock_list_universe()
            if isinstance(universe, pd.DataFrame) and not universe.empty:
                cached = {
                    _normalize_code(str(row["symbol"])): str(row.get("name") or "").strip()
                    for _, row in universe.iterrows()
                }
            else:
                cached = {}
            self._stock_history_name_cache = cached
            return cached

    def _is_first_day_listing_symbol(self, cache_key: str) -> bool:
        """N 前缀是交易所对首日上市股票的当日标记。"""
        name = self._stock_history_name_map().get(_normalize_code(cache_key), "")
        return str(name).lstrip().upper().startswith("N")

    def _mark_pre_target_new_listings_checked(
        self,
        symbols: list[str],
        target_day: dt.date,
        requested_start: dt.date,
    ) -> list[str]:
        """将目标交易日之后才首日上市的 N 股记为“已检查无历史”。

        午间更新的历史目标是上一个已收盘交易日。若当天刚上市的
        ``N`` 股已进入实时名单，它在该目标日本来就没有任何日线。
        AkShare 的腾讯/新浪备用接口在这种情况下会抛出 ``IndexError`` 或
        ``KeyError('date')``，不应被误判为数据更新失败。
        """
        current_day = self._data_update_clock().date()
        if target_day > current_day:
            return []
        marked: list[str] = []
        for raw_symbol in dict.fromkeys(str(value) for value in symbols if str(value).strip()):
            cache_key = _normalize_code(raw_symbol)
            if not self._is_first_day_listing_symbol(cache_key):
                continue
            history_path = self._cache_path("stock_hist", cache_key)
            meta = self._read_history_coverage("stock", cache_key)
            if history_path.exists() or parse_date_value(meta.get("latest_available")) is not None:
                continue
            # 当日刚上市的 N 股在目标日通常还没有可用完整日线，先记为已检查无历史。
            # 下一交易日名称不再带 N 时，计划器会重新尝试获取首个真实交易日。
            self._record_history_attempt(
                "stock",
                cache_key,
                target_day,
                requested_start,
                0,
                checked=True,
            )
            marked.append(cache_key)
        return marked

    def _remember_history(
        self,
        asset_type: str,
        cache_key: str,
        target_day: dt.date,
        hist: pd.DataFrame,
    ) -> pd.DataFrame:
        if isinstance(hist, pd.DataFrame) and not hist.empty:
            self._history_frame_cache[self._history_memory_key(asset_type, cache_key, target_day)] = hist
        return hist

    def _load_local_history(
        self,
        asset_type: str,
        symbol: str,
        start_date: Optional[str] = None,
    ) -> pd.DataFrame:
        cache_key = _normalize_code(symbol)
        target_day = self._history_start_day(start_date)
        memory_key = self._history_memory_key(asset_type, cache_key, target_day)
        cached = self._history_frame_cache.get(memory_key)
        if isinstance(cached, pd.DataFrame):
            return cached
        category = "etf_hist" if asset_type == "etf" else "stock_hist"
        hist = self._standardize_hist(self._read_cache(category, cache_key, allow_stale=True))
        return self._remember_history(asset_type, cache_key, target_day, hist)

    def prepare_report_batch(self, jobs: list[dict] | None = None) -> dict[str, int]:
        """并发预载批量报告会反复使用的本地历史数据和技术指标。"""
        selected_jobs = jobs or []
        scopes = {
            _normalize_scope(job.get("scope", "all"))
            for job in selected_jobs
            if isinstance(job, dict)
        } or {"all"}
        stock_symbols: list[str] = []
        for scope in sorted(scopes):
            stock_symbols.extend(self._stock_universe_for_scope(scope)["symbol"].astype(str).tolist())
        stock_symbols = list(dict.fromkeys(stock_symbols))
        etf_symbols = list(dict.fromkeys(self._etf_universe()["symbol"].astype(str).tolist()))
        items = [("stock", symbol) for symbol in stock_symbols] + [("etf", symbol) for symbol in etf_symbols]
        workers = max(1, min(16, int(self.data_cfg.get("report_prepare_workers", self.data_cfg.get("data_update_workers", 8)))))
        loaded = {"stock": 0, "etf": 0}

        def load_item(asset_type: str, symbol: str) -> tuple[str, bool]:
            hist = self._load_local_history(asset_type, symbol)
            if hist.empty:
                return asset_type, False
            self._instrument_metrics(hist)
            return asset_type, True

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="report-prepare") as executor:
            futures = [executor.submit(load_item, asset_type, symbol) for asset_type, symbol in items]
            for future in as_completed(futures):
                try:
                    asset_type, ok = future.result()
                except Exception:
                    continue
                if ok:
                    loaded[asset_type] += 1
        return {
            "requested": len(items),
            "loaded": loaded["stock"] + loaded["etf"],
            "stock": loaded["stock"],
            "etf": loaded["etf"],
        }

    def _get_stock_hist(self, symbol: str, start_date: Optional[str] = None) -> pd.DataFrame:
        return self._get_history_incrementally("stock", symbol, start_date)

    def _get_etf_hist(self, symbol: str, start_date: Optional[str] = None) -> pd.DataFrame:
        return self._get_history_incrementally("etf", symbol, start_date)

    def _get_history_incrementally(
        self,
        asset_type: str,
        symbol: str,
        start_date: Optional[str] = None,
    ) -> pd.DataFrame:
        cache_key = _normalize_code(symbol)
        category = "etf_hist" if asset_type == "etf" else "stock_hist"
        requested_start = self._history_start_day(start_date)
        target_end = self._data_target_day()
        memory_key = self._history_memory_key(asset_type, cache_key, requested_start)
        cached_history = self._standardize_hist(self._read_cache(category, cache_key, allow_stale=True))

        # 北交所旧缓存允许继续留在本地，但不再联网写入、更新或参与后续信号。
        if asset_type == "stock" and is_beijing_stock(symbol):
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)

        # 页面、报告、扫描、回测和训练只能读本地历史。缺文件时也不在这里偷偷联网。
        if not self._remote_refresh_allowed():
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)

        # 当日刚上市的 N 股在上一个已收盘交易日并无历史可下载。
        # 这项检查放在失败冷却之前，以便旧版留下的 KeyError 状态可以
        # 立即自愈，无需等待冷却期结束。
        if asset_type == "stock" and cached_history.empty:
            marked = self._mark_pre_target_new_listings_checked(
                [cache_key], target_end, requested_start
            )
            if marked:
                return self._remember_history(
                    asset_type, cache_key, requested_start, cached_history
                )

        range_requested = self._history_range_was_requested(asset_type, cache_key, requested_start)
        latest_cached = (
            pd.Timestamp(cached_history["trade_date"].max()).date()
            if not cached_history.empty and "trade_date" in cached_history.columns
            else None
        )
        if range_requested and (
            (latest_cached is not None and latest_cached >= target_end)
            or self._history_checked_through(asset_type, cache_key, target_end)
        ):
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)

        meta = self._read_history_coverage(asset_type, cache_key)
        attempted_target = parse_date_value(meta.get("last_attempted_target"))
        attempted_at = pd.to_datetime(meta.get("last_attempted_at"), errors="coerce")
        source_lag = str(meta.get("last_error") or "").startswith("history source has not published ")
        cooldown_minutes = max(0, int(self.data_cfg.get("history_retry_cooldown_minutes", 30)))
        if (
            meta.get("last_error")
            and not source_lag
            and attempted_target == target_end
            and not pd.isna(attempted_at)
            and pd.Timestamp(self._data_update_clock()) - attempted_at < pd.Timedelta(minutes=cooldown_minutes)
        ):
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)

        if asset_type == "etf" and not self.data_cfg.get("refresh_etf_history", True):
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)
        ak = self._load_akshare()
        if ak is None:
            self._record_history_attempt(
                asset_type, cache_key, target_end, requested_start, 0,
                error="AkShare unavailable", checked=False,
            )
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)

        request_start = requested_start
        if range_requested and latest_cached is not None:
            overlap_days = max(1, int(self.data_cfg.get("history_update_overlap_days", 15)))
            request_start = max(requested_start, latest_cached - dt.timedelta(days=overlap_days))
        start = request_start.strftime("%Y%m%d")
        end = target_end.strftime("%Y%m%d")
        code = str(symbol)[:6]
        if asset_type == "etf":
            funcs = [
                ("fund_etf_hist_em", {"symbol": code, "period": "daily", "start_date": start, "end_date": end, "adjust": "qfq"}),
                ("stock_zh_a_hist_tx", {"symbol": _ak_market_code(symbol), "start_date": start, "end_date": end, "adjust": "qfq"}),
            ]
        else:
            funcs = [
                ("stock_zh_a_hist", {"symbol": code, "period": "daily", "start_date": start, "end_date": end, "adjust": "qfq"}),
                ("stock_zh_a_hist_tx", {"symbol": _ak_market_code(symbol), "start_date": start, "end_date": end, "adjust": "qfq"}),
            ]

        retries = max(1, int(self.data_cfg.get("history_request_retries", 3)))
        delay = max(0.0, float(self.data_cfg.get("history_retry_delay_seconds", 1.5)))
        successful_response = False
        successful_latest: dt.date | None = None
        source_lag_latest: dt.date | None = None
        source_lag_result_rows = 0
        errors: list[str] = []
        for func, kwargs in funcs:
            if not hasattr(ak, func):
                continue
            for attempt in range(retries):
                try:
                    request = getattr(ak, func)
                    if func == "stock_zh_a_hist_tx":
                        with TENCENT_HISTORY_REQUEST_LOCK:
                            frame = request(**kwargs)
                    else:
                        frame = request(**kwargs)
                    if not isinstance(frame, pd.DataFrame):
                        errors.append(f"{func}: invalid response type {type(frame).__name__}")
                        break
                    if frame.empty:
                        # 接口明确返回空表，只能证明这次请求成功，不能证明目标交易日
                        # 已经发布。普通股票若本地仍落后目标日，下一批必须继续检查。
                        successful_response = True
                        break
                    incoming = self._standardize_hist(frame)
                    if not incoming.empty:
                        result_rows = int(len(incoming))
                        successful_latest = pd.Timestamp(incoming["trade_date"].max()).date()
                        hist = incoming
                        if not cached_history.empty:
                            hist = pd.concat([cached_history, incoming], ignore_index=True)
                            hist = hist.drop_duplicates("trade_date", keep="last").sort_values("trade_date")
                        self._write_cache(category, cache_key, hist)
                        # 数据源有时在收盘后仍只返回前一交易日。此时只记录实际
                        # 覆盖日期，不能把 requested_end 冒充为已检查完成日期。
                        checked_through = (
                            target_end if successful_latest >= target_end else successful_latest
                        )
                        self._write_history_coverage(
                            asset_type,
                            cache_key,
                            requested_start,
                            hist,
                            func,
                            str(kwargs.get("adjust", "")),
                            requested_end=target_end,
                            request_start=request_start,
                            request_end=target_end,
                            result_rows=result_rows,
                            checked_through=checked_through,
                        )
                        if successful_latest >= target_end:
                            return self._remember_history(asset_type, cache_key, requested_start, hist)
                        cached_history = hist
                        source_lag_latest = max(
                            [value for value in (source_lag_latest, successful_latest) if value is not None]
                        )
                        source_lag_result_rows = max(source_lag_result_rows, result_rows)
                        errors.append(
                            f"{func}: latest {successful_latest.isoformat()} behind target {target_end.isoformat()}"
                        )
                        break
                    # 非空但字段无法识别不是“无新增”，必须继续尝试备用源并在
                    # 全部失败后进入冷却，避免把损坏响应误标为已补齐。
                    errors.append(f"{func}: response schema cannot be standardized")
                    break
                except Exception as exc:
                    errors.append(f"{func}: {type(exc).__name__}: {exc}")
                    if attempt + 1 < retries and delay:
                        time.sleep(delay * (attempt + 1))
            if successful_response:
                # 同一数据源已明确返回空集，就不再仅因复权参数不同重复访问。
                # 该目标日记为已检查，下一交易日再重新评估。
                break

        if source_lag_latest is not None:
            self._record_history_attempt(
                asset_type, cache_key, target_end, request_start, source_lag_result_rows,
                error=(
                    f"history source has not published {target_end.isoformat()} yet; "
                    f"latest={source_lag_latest.isoformat()}"
                ),
                checked=False,
            )
            return self._remember_history(asset_type, cache_key, requested_start, cached_history)

        # 空响应只有在本地已经覆盖目标日，或该标的确实没有任何历史（新股/退市
        # 等）时才能记为已检查。普通股票本地落后目标日时保留缺口，下一批继续抓取。
        if successful_response:
            latest_cached = (
                pd.Timestamp(cached_history["trade_date"].max()).date()
                if not cached_history.empty and "trade_date" in cached_history.columns
                else None
            )
            checked = latest_cached is None or latest_cached >= target_end
            if checked:
                self._record_history_attempt(
                    asset_type, cache_key, target_end, request_start, 0, checked=True,
                )
            else:
                self._record_history_attempt(
                    asset_type, cache_key, target_end, request_start, 0,
                    error=f"history source has not published {target_end.isoformat()} yet",
                    checked=False,
                )
        else:
            # 新股首日收盘后，历史接口可能暂时还没有生成日线，且 AkShare 备用接口会用
            # KeyError('date')/IndexError 表示无数据。这不应阻断其他 1850 只标的的入库。
            if (
                asset_type == "stock"
                and cached_history.empty
                and self._is_first_day_listing_symbol(cache_key)
            ):
                self._record_history_attempt(
                    asset_type, cache_key, target_end, request_start, 0, checked=True
                )
                return self._remember_history(asset_type, cache_key, requested_start, cached_history)
            self._record_history_attempt(
                asset_type,
                cache_key,
                target_end,
                request_start,
                0,
                error=" | ".join(errors[-3:]) or "no available history endpoint",
                checked=False,
            )
        return self._remember_history(asset_type, cache_key, requested_start, cached_history)

    def _standardize_hist(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        data = df.copy()
        rename_map = {
            "日期": "trade_date",
            "date": "trade_date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "收盘价": "close",
            "前收盘": "pre_close",
            "前收盘价": "pre_close",
            "preclose": "pre_close",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover_rate",
        }
        data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})
        if "trade_date" in data.columns:
            data["trade_date"] = pd.to_datetime(data["trade_date"]).dt.date
        for col in ["open", "high", "low", "close", "pre_close", "volume", "amount", "turnover_rate"]:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors="coerce")
        cols = [c for c in ["trade_date", "open", "high", "low", "close", "pre_close", "volume", "amount", "turnover_rate"] if c in data.columns]
        if "trade_date" not in cols or "close" not in cols:
            return pd.DataFrame()
        return data[cols].dropna(subset=["trade_date", "close"]).sort_values("trade_date")

    def _stock_universe(self) -> pd.DataFrame:
        local_universe = self._stock_list_universe()
        prefer_local_pool = self.data_cfg.get(
            "prefer_local_stock_pool",
            # 兼容旧配置；新配置和前台不再展示 prefer_seed_universe。
            self.data_cfg.get("prefer_seed_universe", True),
        )
        if _enabled_value(prefer_local_pool) and not local_universe.empty:
            return local_universe
        # 报告、扫描、回测和训练阶段即使本地名单缺失，也不能绕过统一更新入口
        # 直接访问代码名单接口。专用增量更新流程显式开启联网后才允许降级查询。
        if not self._remote_refresh_allowed():
            return local_universe
        ak = self._load_akshare()
        if ak is None:
            return local_universe
        spot = self._get_spot_a_share()
        if not spot.empty:
            columns = spot.columns.tolist()
            sym_col = next((c for c in columns if c in ["代码", "symbol", "code"] or "代码" in c), None)
            name_col = next((c for c in columns if c in ["名称", "name"] or "名称" in c), None)
            market_col = next((c for c in columns if c == "总市值" or "总市值" in c), None)
            float_col = next((c for c in columns if c == "流通市值" or "流通市值" in c), None)
            amount_col = next((c for c in columns if c == "成交额" or "成交额" in c), None)
            price_col = next((c for c in columns if c in ["最新价", "最新", "close"]), None)
            if sym_col is not None and name_col is not None:
                out = pd.DataFrame({
                    "symbol": spot[sym_col].astype(str).map(_normalize_code),
                    "name": spot[name_col].astype(str),
                    "market_cap": spot[market_col].map(_to_float) if market_col else np.nan,
                    "float_market_cap": spot[float_col].map(_to_float) if float_col else np.nan,
                    "amount": spot[amount_col].map(_to_float) if amount_col else np.nan,
                    "price": spot[price_col].map(_to_float) if price_col else np.nan,
                })
                out["is_st"] = out["name"].str.contains("ST", case=False, na=False) | out["name"].str.contains("退", na=False)
                return filter_non_beijing_stocks(out.drop_duplicates("symbol"))
        if not local_universe.empty:
            return local_universe
        candidates = []
        for func in ["stock_info_a_code_name", "stock_info_sh_name_code", "stock_info_sz_name_code"]:
            if hasattr(ak, func):
                try:
                    df = getattr(ak, func)()
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        candidates.append(df)
                except Exception:
                    continue
        if not candidates:
            return pd.DataFrame(columns=["symbol", "name", "market_cap", "float_market_cap", "is_st"])
        df = pd.concat(candidates, ignore_index=True)
        columns = df.columns.tolist()
        sym_col = next((c for c in columns if "代码" in c or "symbol" in c.lower()), None)
        name_col = next((c for c in columns if "名称" in c or "name" in c.lower()), None)
        if sym_col is None or name_col is None:
            return pd.DataFrame(columns=["symbol", "name", "market_cap", "float_market_cap", "is_st"])
        out = pd.DataFrame({
            "symbol": df[sym_col].astype(str).map(_normalize_code),
            "name": df[name_col].astype(str),
        })
        out["is_st"] = out["name"].str.contains("ST", case=False, na=False) | out["name"].str.contains("退", na=False)
        out["market_cap"] = np.nan
        out["float_market_cap"] = np.nan
        out["amount"] = np.nan
        out["price"] = np.nan
        return filter_non_beijing_stocks(out.drop_duplicates("symbol"))

    def _stock_list_universe(self) -> pd.DataFrame:
        list_path = _configured_pool_path(
            self.root,
            self.data_cfg,
            "stock_pool_file",
            "lists/stocks.csv",
        )
        if list_path.exists():
            try:
                df = pd.read_csv(list_path, dtype={"code": str})
            except Exception:
                df = pd.DataFrame()
            if not df.empty:
                if "enabled" in df.columns:
                    df = df[df["enabled"].map(_enabled_value)]
                out = pd.DataFrame({
                    "symbol": df["code"].astype(str).str.zfill(6).map(_normalize_code),
                    "name": df["name"].astype(str),
                    "market_cap": df.get("market_cap", pd.Series(np.nan, index=df.index)).map(_to_float),
                    "float_market_cap": df.get("float_market_cap", df.get("market_cap", pd.Series(np.nan, index=df.index))).map(_to_float),
                    "industry": df.get("industry", pd.Series("", index=df.index)).astype(str),
                    "category": df.get("category", pd.Series("", index=df.index)).astype(str),
                    "note": df.get("note", pd.Series("", index=df.index)).astype(str),
                    "pe_ttm": df.get("pe_ttm", pd.Series(np.nan, index=df.index)).map(_to_float),
                    "pb": df.get("pb", pd.Series(np.nan, index=df.index)).map(_to_float),
                })
                out["amount"] = df.get("amount", pd.Series(np.nan, index=df.index)).map(_to_float)
                out["price"] = df.get("price", pd.Series(np.nan, index=df.index)).map(_to_float)
                out["is_st"] = out["name"].str.contains("ST", case=False, na=False) | out["name"].str.contains("退", na=False)
                return filter_non_beijing_stocks(out.drop_duplicates("symbol"))

        # 只为兼容历史配置保留内嵌种子池兜底；当前正式入口是 stock_pool_file。
        seed = self.data_cfg.get("stock_seed_universe", [])
        if not seed:
            return pd.DataFrame(columns=["symbol", "name", "market_cap", "float_market_cap", "amount", "price", "is_st"])
        out = pd.DataFrame(seed)
        out = out.rename(columns={"code": "symbol"})
        out["symbol"] = out["symbol"].astype(str).str.zfill(6).map(_normalize_code)
        out["name"] = out["name"].astype(str)
        if "market_cap" not in out.columns:
            out["market_cap"] = np.nan
        if "float_market_cap" not in out.columns:
            out["float_market_cap"] = out["market_cap"]
        out["amount"] = np.nan
        out["price"] = np.nan
        out["is_st"] = False
        return filter_non_beijing_stocks(out.drop_duplicates("symbol"))

    def _filter_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.data_cfg
        if df.empty:
            return df
        out = df.copy()
        out = filter_non_beijing_stocks(out)
        for keyword in cfg.get("exclude_name_keywords", ["ST", "*ST", "退"]):
            out = out[~out["name"].str.contains(str(keyword).replace("*", "\\*"), case=False, na=False, regex=True)]
        if "is_st" in out.columns:
            out = out[~out["is_st"].fillna(False)]
        out["market_cap"] = pd.to_numeric(out["market_cap"], errors="coerce")
        out = out[out["market_cap"] >= cfg.get("min_market_cap", 10_000_000_000)]
        return out.reset_index(drop=True)

    def _filter_stock_scope(self, df: pd.DataFrame, scope: str = "all") -> pd.DataFrame:
        scope_key = _normalize_scope(scope)
        if df.empty or scope_key == "all":
            return df.reset_index(drop=True) if not df.empty else df
        out = df.copy()
        out["_scope"] = out["symbol"].astype(str).map(_stock_scope_for_code)
        out = out[out["_scope"] == scope_key].drop(columns=["_scope"])
        return out.reset_index(drop=True)

    def _stock_universe_for_scope(self, scope: str = "all") -> pd.DataFrame:
        return self._filter_stock_scope(self._filter_universe(self._stock_universe()), scope)

    def _etf_universe(self) -> pd.DataFrame:
        list_path = _configured_pool_path(
            self.root,
            self.data_cfg,
            "etf_pool_file",
            "lists/etfs.csv",
        )
        if list_path.exists():
            try:
                df = pd.read_csv(list_path, dtype={"code": str})
            except Exception:
                df = pd.DataFrame()
            if not df.empty:
                if "enabled" in df.columns:
                    df = df[df["enabled"].map(_enabled_value)]
                out = pd.DataFrame({
                    "symbol": df["code"].astype(str).str.zfill(6).map(_normalize_code),
                    "name": df.get("name", df["code"]).astype(str),
                    "type": df.get("type", pd.Series("", index=df.index)).astype(str),
                    "category": df.get("category", pd.Series("", index=df.index)).astype(str),
                    "tracking": df.get("tracking", pd.Series("", index=df.index)).astype(str),
                    "note": df.get("note", pd.Series("", index=df.index)).astype(str),
                    "scale": df.get("scale", pd.Series(np.nan, index=df.index)).map(_to_float),
                })
                # 旧版文件没有 scale 列时保留兼容；正式名单有规模数据时严格执行100亿元门槛。
                if out["scale"].notna().any():
                    out = out[out["scale"] >= self.data_cfg.get("min_etf_scale", 10_000_000_000)]
                return out.drop_duplicates("symbol").reset_index(drop=True)
        # 只为兼容历史配置保留内嵌 ETF 代码兜底；当前正式入口是 etf_pool_file。
        codes = self.data_cfg.get("etf_universe", [])
        return pd.DataFrame({"symbol": [_normalize_code(x) for x in codes], "name": [str(x) for x in codes]})

    def _calc_features(self, hist: pd.DataFrame) -> pd.DataFrame:
        if hist.empty or len(hist) < 30:
            return pd.DataFrame()
        df = hist.copy().sort_values("trade_date")
        df["ret_1d"] = df["close"].pct_change(1)
        df["ret_5d"] = df["close"].pct_change(5)
        df["ret_20d"] = df["close"].pct_change(20)
        df["ret_60d"] = df["close"].pct_change(60)
        df["ma_5"] = df["close"].rolling(5).mean()
        df["ma_20"] = df["close"].rolling(20).mean()
        df["ma_60"] = df["close"].rolling(60).mean()
        df["ma_120"] = df["close"].rolling(120).mean()
        df["rsi_14"] = _rsi(df["close"], 14)
        df["atr_14"] = _atr(df, 14)
        df["volatility_20"] = df["close"].pct_change().rolling(20).std(ddof=0)
        df["max_drawdown_60"] = _max_drawdown(df["close"], 60)
        if "volume" in df.columns:
            df["volume_ma5"] = df["volume"].rolling(5).mean()
            df["volume_ma20"] = df["volume"].rolling(20).mean()
            df["volume_change_1d"] = df["volume"].pct_change()
        else:
            df["volume_ma5"] = np.nan
            df["volume_ma20"] = np.nan
            df["volume_change_1d"] = np.nan
        if "amount" in df.columns:
            df["amount_ma5"] = df["amount"].rolling(5).mean()
            df["amount_ma20"] = df["amount"].rolling(20).mean()
            df["amount_change_1d"] = df["amount"].pct_change()
        else:
            df["amount_ma5"] = np.nan
            df["amount_ma20"] = np.nan
            df["amount_change_1d"] = np.nan
        return df

    def _period_label(self, period: str) -> str:
        return {"daily": "日报", "weekly": "周报", "monthly": "月报"}.get(period, period)

    def _period_rule_number(self, period: str, key: str, default: float) -> float:
        rules = self.strategy_cfg.get("period_rules", {})
        period_rules = rules.get(period, {}) if isinstance(rules, dict) else {}
        value = _to_float(period_rules.get(key, default) if isinstance(period_rules, dict) else default)
        return float(value) if np.isfinite(value) else float(default)

    @staticmethod
    def _optional_number(value) -> Optional[float]:
        number = _to_float(value)
        return float(number) if np.isfinite(number) else None

    def _volume_signal_values(self, metrics: dict, volume_score: float = 0.0) -> dict:
        ratios = [
            _to_float(metrics.get("volume_ratio_5")),
            _to_float(metrics.get("volume_ratio_20")),
            _to_float(metrics.get("amount_ratio_5")),
            _to_float(metrics.get("amount_ratio_20")),
        ]
        usable = [value for value in ratios if np.isfinite(value) and value >= 0]
        strength = float(np.mean(usable)) if usable else float("nan")
        if not np.isfinite(strength):
            state = "暂无量能"
        elif strength >= 1.50:
            state = "显著放量"
        elif strength >= 1.15:
            state = "温和放量"
        elif strength <= 0.70:
            state = "明显缩量"
        elif strength <= 0.90:
            state = "温和缩量"
        else:
            state = "量能正常"
        trade_date = metrics.get("trade_date")
        if hasattr(trade_date, "isoformat"):
            trade_date = trade_date.isoformat()
        return {
            "data_trade_date": str(trade_date or ""),
            "daily_volume": self._optional_number(metrics.get("daily_volume")),
            "daily_amount": self._optional_number(metrics.get("daily_amount")),
            "volume_ratio_5": self._optional_number(metrics.get("volume_ratio_5")),
            "volume_ratio_20": self._optional_number(metrics.get("volume_ratio_20")),
            "amount_ratio_5": self._optional_number(metrics.get("amount_ratio_5")),
            "amount_ratio_20": self._optional_number(metrics.get("amount_ratio_20")),
            "turnover_rate": self._optional_number(metrics.get("turnover_rate")),
            "volume_strength": self._optional_number(strength),
            "volume_score": round(float(volume_score), 4),
            "volume_state": state,
        }

    def _volume_score_adjustment(self, metrics: dict, mode: str = "trend") -> float:
        values = [
            _to_float(metrics.get("volume_ratio_5")),
            _to_float(metrics.get("volume_ratio_20")),
            _to_float(metrics.get("amount_ratio_5")),
            _to_float(metrics.get("amount_ratio_20")),
        ]
        usable = [value for value in values if np.isfinite(value) and value >= 0]
        if not usable:
            return 0.0
        strength = float(np.mean(usable))
        ret1 = _to_float(metrics.get("ret1"))
        ret5 = _to_float(metrics.get("ret5"))
        if mode == "low_buy":
            # 下跌中的温和缩量通常比放量杀跌更健康；若已经转强，则适度奖励量价共振。
            if np.isfinite(ret1) and ret1 > 0:
                score = (strength - 1.0) * 5.0
            else:
                score = (1.05 - strength) * 8.0
            return float(np.clip(score, -8.0, 8.0))
        score = (strength - 1.0) * (8.0 if mode == "trend" else 5.0)
        if np.isfinite(ret1) and ret1 < 0 and strength > 1.15:
            score -= 5.0
        elif np.isfinite(ret5) and ret5 > 0 and strength > 1.10:
            score += 2.0
        return float(np.clip(score, -8.0, 12.0))

    def _instrument_metrics(self, hist: pd.DataFrame) -> Optional[dict]:
        if not isinstance(getattr(self, "_instrument_metrics_cache", None), dict):
            self._instrument_metrics_cache = {}
        cache_key = id(hist)
        cached = self._instrument_metrics_cache.get(cache_key)
        if cached is not None and cached[0] is hist:
            return cached[1]
        feat = self._calc_features(hist)
        if feat.empty or len(feat) < 60:
            self._instrument_metrics_cache[cache_key] = (hist, None)
            return None
        last = feat.iloc[-1]
        close = _to_float(last.get("close"))
        if not np.isfinite(close) or close <= 0:
            self._instrument_metrics_cache[cache_key] = (hist, None)
            return None
        recent_high_20 = _to_float(feat["close"].tail(20).max())
        recent_low_20 = _to_float(feat["close"].tail(20).min())
        recent_high_60 = _to_float(feat["close"].tail(60).max())
        recent_low_60 = _to_float(feat["close"].tail(60).min())
        recent_high_120 = _to_float(feat["close"].tail(120).max()) if len(feat) >= 120 else recent_high_60
        amount_last = _to_float(last.get("amount"))
        volume_last = _to_float(last.get("volume"))
        volume_ma5 = _to_float(last.get("volume_ma5"))
        volume_ma20 = _to_float(last.get("volume_ma20"))
        amount_ma5 = _to_float(last.get("amount_ma5"))
        amount_ma20 = _to_float(last.get("amount_ma20"))
        volume_ratio_5 = volume_last / volume_ma5 if np.isfinite(volume_last) and np.isfinite(volume_ma5) and volume_ma5 else np.nan
        volume_ratio_20 = volume_last / volume_ma20 if np.isfinite(volume_last) and np.isfinite(volume_ma20) and volume_ma20 else np.nan
        amount_ratio_5 = amount_last / amount_ma5 if np.isfinite(amount_last) and np.isfinite(amount_ma5) and amount_ma5 else np.nan
        amount_ratio_20 = amount_last / amount_ma20 if np.isfinite(amount_last) and np.isfinite(amount_ma20) and amount_ma20 else np.nan
        result = {
            "last": last,
            "close": close,
            "ma5": _to_float(last.get("ma_5")),
            "ma20": _to_float(last.get("ma_20")),
            "ma60": _to_float(last.get("ma_60")),
            "ma120": _to_float(last.get("ma_120")),
            "ret1": _to_float(last.get("ret_1d")),
            "ret5": _to_float(last.get("ret_5d")),
            "ret20": _to_float(last.get("ret_20d")),
            "ret60": _to_float(last.get("ret_60d")),
            "rsi": _to_float(last.get("rsi_14")),
            "atr": _to_float(last.get("atr_14")),
            "volatility20": _to_float(last.get("volatility_20")),
            "drawdown60": _to_float(last.get("max_drawdown_60")),
            "trade_date": last.get("trade_date"),
            "daily_volume": volume_last,
            "daily_amount": amount_last,
            "turnover_rate": _to_float(last.get("turnover_rate")),
            "volume_change_1d": _to_float(last.get("volume_change_1d")),
            "amount_change_1d": _to_float(last.get("amount_change_1d")),
            "volume_ratio_5": volume_ratio_5,
            "volume_ratio_20": volume_ratio_20,
            "amount_ratio_5": amount_ratio_5,
            "amount_ratio_20": amount_ratio_20,
            "amount_ratio": amount_ratio_20,
            "high20": recent_high_20,
            "low20": recent_low_20,
            "high60": recent_high_60,
            "low60": recent_low_60,
            "high120": recent_high_120,
        }
        self._instrument_metrics_cache[cache_key] = (hist, result)
        return result

    def _market_regime_for_period(self, period: str) -> dict:
        rows = []
        for _, row in self._etf_universe().head(8).iterrows():
            hist = self._get_etf_hist(row["symbol"])
            metrics = self._instrument_metrics(hist) if not hist.empty else None
            if metrics:
                rows.append(metrics)
        if not rows:
            spot = self._get_etf_spot()
            if not spot.empty and "代码" in spot.columns and "涨跌幅" in spot.columns:
                codes = {str(x)[:6] for x in self._etf_universe()["symbol"].tolist()}
                sample_spot = spot[spot["代码"].astype(str).isin(codes)].copy()
                sample_spot["涨跌幅"] = sample_spot["涨跌幅"].map(_to_float)
                avg_change = sample_spot["涨跌幅"].mean()
                if period == "daily":
                    if pd.notna(avg_change) and avg_change > 1.2:
                        return {"regime": "日内偏强", "position": 0.45, "reason": "ETF实时样本当日涨幅较强，但缺少历史确认，只适合短线观察。"}
                    if pd.notna(avg_change) and avg_change < -0.8:
                        return {"regime": "日内偏弱", "position": 0.20, "reason": "ETF实时样本当日走弱，日报以防守和等待触发为主。"}
                if period == "weekly":
                    return {"regime": "周线待确认", "position": 0.30, "reason": "缺少历史行情，周报不按单日涨跌判断主线，只保留低仓位观察。"}
                return {"regime": "月度待确认", "position": 0.25, "reason": "缺少历史行情，月报不做进攻配置结论。"}
            return {"regime": "unknown", "position": 0.25, "reason": "缺少指数/ETF历史行情数据，采用防守仓位。"}
        frame = pd.DataFrame([{k: v for k, v in item.items() if k not in ["feat", "last"]} for item in rows])
        above20 = (frame["close"] > frame["ma20"]).mean()
        above60 = (frame["close"] > frame["ma60"]).mean()
        ret5 = frame["ret5"].mean()
        ret20 = frame["ret20"].mean()
        ret60 = frame["ret60"].mean()
        dd60 = frame["drawdown60"].mean()
        if period == "daily":
            if above20 >= 0.55 and ret5 > 0.01:
                return {"regime": "短线可交易", "position": 0.45, "reason": "多数ETF站上20日线且5日动量为正，日报关注回踩和突破触发。"}
            if above20 < 0.35 or ret5 < -0.015:
                return {"regime": "短线防守", "position": 0.20, "reason": "短线动量转弱或跌破20日线比例较高，日报减少追涨。"}
            return {"regime": "短线震荡", "position": 0.35, "reason": "短线强弱不明确，日报只做明确触发。"}
        if period == "weekly":
            if above60 >= 0.55 and ret20 > 0.03:
                return {"regime": "周线偏多", "position": 0.55, "reason": "多数ETF在60日线之上且20日动量扩散，周报倾向主线延续。"}
            if above60 < 0.40 or ret20 < -0.03:
                return {"regime": "周线偏弱", "position": 0.25, "reason": "周线动量不足或跌破60日线比例较高，下周以防守为主。"}
            return {"regime": "周线轮动", "position": 0.40, "reason": "20日维度分化，周报以相对强弱和行业轮动为主。"}
        if above60 >= 0.55 and ret60 > 0.05 and dd60 > -0.12:
            return {"regime": "月度进攻", "position": 0.65, "reason": "60日趋势和回撤结构尚可，月度可保留核心仓位。"}
        if above60 < 0.35 or ret60 < -0.05 or dd60 < -0.18:
            return {"regime": "月度防守", "position": 0.25, "reason": "月度趋势或回撤结构转弱，应降低股票与行业ETF权重。"}
        return {"regime": "月度均衡", "position": 0.45, "reason": "中期趋势没有给出强方向，月报采用核心+现金的均衡配置。"}

    def _market_regime(self) -> dict:
        return self._market_regime_for_period("daily")

    def _legacy_market_regime(self) -> dict:
        etf = self._etf_universe()
        samples = []
        for _, row in etf.head(4).iterrows():
            hist = self._get_etf_hist(row["symbol"])
            if not hist.empty:
                feat = self._calc_features(hist)
                if not feat.empty:
                    samples.append(feat.iloc[-1])
        if not samples:
            spot = self._get_etf_spot()
            if not spot.empty and "代码" in spot.columns and "涨跌幅" in spot.columns:
                codes = {str(x)[:6] for x in etf["symbol"].tolist()}
                sample_spot = spot[spot["代码"].astype(str).isin(codes)].copy()
                sample_spot["涨跌幅"] = sample_spot["涨跌幅"].map(_to_float)
                avg_change = sample_spot["涨跌幅"].mean()
                if pd.notna(avg_change) and avg_change > 1.0:
                    return {"regime": "range", "position": 0.5, "reason": "ETF实时样本当日表现偏强，但缺少历史行情，按震荡偏积极处理。"}
                if pd.notna(avg_change) and avg_change < -1.0:
                    return {"regime": "weak", "position": 0.25, "reason": "ETF实时样本当日表现偏弱，优先防守。"}
            return {"regime": "unknown", "position": 0.3, "reason": "缺少指数/ETF历史行情数据，采用防守仓位。"}
        frame = pd.DataFrame(samples)
        strength = np.nanmean([
            _to_float(frame.get("ret_20d", pd.Series(dtype=float)).mean()),
            _to_float(frame.get("ret_60d", pd.Series(dtype=float)).mean()),
        ])
        trend = _to_float(frame.get("ma_20", pd.Series(dtype=float)).mean())
        close = _to_float(frame.get("close", pd.Series(dtype=float)).mean())
        position = 0.6
        regime = "range"
        reason = "市场处于中性区间。"
        if np.isfinite(strength) and strength > 0.08 and np.isfinite(close) and np.isfinite(trend) and close > trend:
            regime = "strong"
            position = 0.75
            reason = "ETF样本动量偏强且价格在均线之上。"
        elif np.isfinite(strength) and strength < -0.05:
            regime = "weak"
            position = 0.25
            reason = "ETF样本动量偏弱，优先防守。"
        return {"regime": regime, "position": position, "reason": reason}

    def _score_trend(self, symbol: str, name: str, asset_type: str, hist: pd.DataFrame) -> Optional[SignalRow]:
        feat = self._calc_features(hist)
        if feat.empty:
            return None
        last = feat.iloc[-1]
        if len(feat) < 60:
            return None
        close = last["close"]
        ma20 = last["ma_20"]
        ma60 = last["ma_60"]
        ret20 = last["ret_20d"]
        ret60 = last["ret_60d"]
        if pd.isna(close) or pd.isna(ma20) or pd.isna(ma60):
            return None
        if not (close > ma20 > ma60):
            return None
        score = 0.0
        score += 30 if ret20 > 0 else 0
        score += 25 if ret60 > 0 else 0
        score += 20 if last.get("amount", np.nan) >= self.data_cfg.get("min_daily_amount", 100000000) else 0
        score += 15 if last.get("close", np.nan) >= feat["close"].rolling(60).max().iloc[-1] * 0.95 else 5
        score += 10 if last.get("rsi_14", np.nan) >= 45 else 0
        entry = float(close)
        invalid = float(ma20)
        stop = float(entry * (1 - self.strategy_cfg.get("trend", {}).get("stop_loss_pct", 0.08)))
        sell_target = _forecast_sell_price(
            entry,
            stop,
            asset_type,
            "daily",
            technical_target=feat["close"].tail(60).max(),
        )
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type=asset_type,
            strategy_name="trend_following",
            signal_type="buy_watch" if last["close"] >= last["ma_20"] else "hold",
            score=round(float(score), 2),
            entry_price=round(entry, 2),
            invalid_price=round(float(invalid), 2),
            stop_loss=round(stop, 2),
            take_profit_rule="跌破20日线或ATR移动止损卖出",
            max_position_pct=self.risk_cfg.get("max_stock_position_pct", 0.12) if asset_type == "stock" else self.risk_cfg.get("max_etf_position_pct", 0.30),
            reason="收盘价、20日线、60日线同向且动量为正。",
            risk_note="趋势策略需要防止假突破，建议分两笔确认。",
            predicted_sell_price=sell_target,
        )

    def _score_mean_reversion(self, symbol: str, name: str, asset_type: str, hist: pd.DataFrame) -> Optional[SignalRow]:
        feat = self._calc_features(hist)
        if feat.empty or len(feat) < 30:
            return None
        last = feat.iloc[-1]
        if pd.isna(last.get("rsi_14", np.nan)) or pd.isna(last.get("ma_60", np.nan)):
            return None
        close = last["close"]
        ma60 = last["ma_60"]
        rsi = last["rsi_14"]
        bb_mid = feat["close"].rolling(20).mean().iloc[-1]
        if not (close >= ma60 * 0.95):
            return None
        if rsi > self.strategy_cfg.get("mean_reversion", {}).get("rsi_low", 35):
            return None
        pullback = feat["close"].pct_change().tail(7).sum()
        if pullback > -0.02:
            return None
        score = 50 + max(0, 35 - rsi) + min(15, abs(pullback) * 100)
        sell_target = max(float(close) * 1.03, _to_float(bb_mid))
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type=asset_type,
            strategy_name="mean_reversion",
            signal_type="buy_watch",
            score=round(float(score), 2),
            entry_price=round(float(close), 2),
            invalid_price=round(float(ma60 * 0.98), 2),
            stop_loss=round(float(close * (1 - self.strategy_cfg.get("mean_reversion", {}).get("stop_loss_pct", 0.06))), 2),
            take_profit_rule="反弹到20日均线或布林中轨减仓",
            max_position_pct=min(self.risk_cfg.get("max_stock_position_pct", 0.12), 0.10),
            reason="短线回调后仍处于中期均线附近，具备低吸条件。",
            risk_note="弱势市场禁用，若成交放大且继续下跌则放弃。",
            predicted_sell_price=round(float(sell_target), _price_decimals(asset_type)),
        )

    def _score_etf_rotation(self, symbol: str, name: str, hist: pd.DataFrame) -> Optional[SignalRow]:
        feat = self._calc_features(hist)
        if feat.empty or len(feat) < 60:
            return None
        last = feat.iloc[-1]
        metrics = {
            "ret_20d": last.get("ret_20d", np.nan),
            "ret_60d": last.get("ret_60d", np.nan),
            "volatility_20": last.get("volatility_20", np.nan),
            "max_drawdown_60": last.get("max_drawdown_60", np.nan),
        }
        if pd.isna(metrics["ret_20d"]) or pd.isna(metrics["ret_60d"]):
            return None
        score = (
            metrics["ret_20d"] * 100
            + metrics["ret_60d"] * 70
            - (metrics["volatility_20"] if pd.notna(metrics["volatility_20"]) else 0) * 100
            + (last.get("amount", 0) / 1e8)
        )
        if last["close"] < last["ma_20"]:
            score -= 20
        sell_target = _forecast_sell_price(
            last["close"],
            last["close"] * 0.92,
            "etf",
            "daily",
            technical_target=feat["close"].tail(60).max(),
        )
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type="etf",
            strategy_name="etf_rotation",
            signal_type="buy_watch" if score >= 30 else "watch",
            score=round(float(score), 2),
            entry_price=round(float(last["close"]), 2),
            invalid_price=round(float(last["ma_20"]), 2),
            stop_loss=round(float(last["close"] * 0.92), 2),
            take_profit_rule="排名跌出前6或跌破20日线减仓",
            max_position_pct=self.risk_cfg.get("max_etf_position_pct", 0.30),
            reason="ETF动量和流动性满足轮动关注条件。",
            risk_note="如果溢价异常或排名快速下滑，应减少权重。",
            predicted_sell_price=sell_target,
        )

    def _score_grid(self, symbol: str, name: str, hist: pd.DataFrame) -> Optional[SignalRow]:
        feat = self._calc_features(hist)
        if feat.empty or len(feat) < 60:
            return None
        last = feat.iloc[-1]
        atr = last.get("atr_14", np.nan)
        close = last.get("close", np.nan)
        if pd.isna(atr) or pd.isna(close):
            return None
        if close <= 0:
            return None
        step = max(atr * 1.0, close * 0.015)
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type="etf",
            strategy_name="grid",
            signal_type="grid_watch",
            score=round(float(100 / (1 + step / close)), 2),
            entry_price=round(float(close), 2),
            invalid_price=round(float(close - step * 4), 2),
            stop_loss=round(float(close - step * 6), 2),
            take_profit_rule="每上一个网格卖一份，每下一个网格买一份",
            max_position_pct=0.30,
            reason="标的具备足够波动和流动性，可用作网格观察。",
            risk_note="仅适合ETF，不适合普通个股。",
            predicted_sell_price=round(float(close + step), 3),
        )

    def _score_etf_spot_fallback(self, row: pd.Series) -> Optional[SignalRow]:
        symbol = _normalize_code(str(row.get("代码", "")))
        if not symbol or symbol == ".SZ":
            return None
        name = str(row.get("名称", symbol[:6]))
        change = _to_float(row.get("涨跌幅"))
        amount = _to_float(row.get("成交额"))
        market_cap = _to_float(row.get("总市值"))
        price = _to_float(row.get("最新价"))
        if pd.isna(price) or price <= 0:
            return None
        if pd.notna(amount) and amount < self.data_cfg.get("min_etf_amount", 50000000):
            return None
        if pd.notna(market_cap) and market_cap < 1000000000:
            return None
        score = 50.0
        if pd.notna(change):
            score += change * 5
        if pd.notna(amount):
            score += min(20, amount / 1e8)
        if pd.notna(market_cap):
            score += min(10, market_cap / 1e10)
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type="etf",
            strategy_name="etf_rotation_spot_fallback",
            signal_type="watch",
            score=round(float(score), 2),
            entry_price=round(float(price), 3),
            invalid_price=round(float(price * 0.97), 3),
            stop_loss=round(float(price * 0.92), 3),
            take_profit_rule="历史日线恢复后再确认20日线和轮动排名",
            max_position_pct=min(self.risk_cfg.get("max_etf_position_pct", 0.30), 0.20),
            reason="历史日线接口不可用时，按ETF实时成交额、市值和当日强弱生成观察候选。",
            risk_note="这是降级信号，只用于观察，不等同于完整ETF轮动买点。",
            predicted_sell_price=_forecast_sell_price(price, price * 0.92, "etf", "daily"),
        )

    def _score_stock_watch(self, symbol: str, name: str, hist: pd.DataFrame) -> Optional[SignalRow]:
        feat = self._calc_features(hist)
        if feat.empty or len(feat) < 60:
            return None
        last = feat.iloc[-1]
        close = last.get("close", np.nan)
        ma20 = last.get("ma_20", np.nan)
        ma60 = last.get("ma_60", np.nan)
        ret20 = last.get("ret_20d", np.nan)
        ret60 = last.get("ret_60d", np.nan)
        if pd.isna(close) or pd.isna(ma20) or pd.isna(ma60):
            return None
        if close < ma60 or pd.isna(ret20):
            return None
        score = 45.0
        score += min(25, max(-10, ret20 * 100))
        if pd.notna(ret60):
            score += min(20, max(-10, ret60 * 80))
        if close > ma20:
            score += 10
        sell_target = _forecast_sell_price(
            close,
            close * 0.92,
            "stock",
            "daily",
            technical_target=feat["close"].tail(60).max(),
        )
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type="stock",
            strategy_name="stock_observation",
            signal_type="watch",
            score=round(float(score), 2),
            entry_price=round(float(close), 2),
            invalid_price=round(float(ma60), 2),
            stop_loss=round(float(close * 0.92), 2),
            take_profit_rule="只有放量站稳20日线或突破60日高点后才升级为买入观察",
            max_position_pct=min(self.risk_cfg.get("max_stock_position_pct", 0.12), 0.08),
            reason="本地历史行情已可用，标的仍在60日线上方，纳入大市值个股观察池。",
            risk_note="这是观察信号，不是正式买点；若跌破60日线则剔除。",
            predicted_sell_price=sell_target,
        )

    def _score_stock_for_period(self, symbol: str, name: str, hist: pd.DataFrame, period: str) -> list[SignalRow]:
        metrics = self._instrument_metrics(hist)
        if metrics is None:
            return []
        close = metrics["close"]
        ma5 = metrics["ma5"]
        ma20 = metrics["ma20"]
        ma60 = metrics["ma60"]
        ma120 = metrics["ma120"]
        atr = metrics["atr"] if np.isfinite(metrics["atr"]) else close * 0.03
        ret5 = metrics["ret5"]
        ret20 = metrics["ret20"]
        ret60 = metrics["ret60"]
        rsi = metrics["rsi"]
        out: list[SignalRow] = []

        if period == "daily":
            if close > ma20 and ma20 >= ma60 and ret5 > -0.015:
                trigger = max(close, metrics["high20"] * 1.002)
                max_entry_gap = self._period_rule_number("daily", "trigger_max_entry_gap_pct", 0.05)
                if trigger <= close * (1.0 + max_entry_gap):
                    volume_adjustment = self._volume_score_adjustment(metrics, "trend") * self._period_rule_number("daily", "volume_score_weight", 1.0)
                    score = 55 + min(20, max(-10, ret5 * 300)) + (10 if close > metrics["high20"] * 0.98 else 0) + volume_adjustment
                    max_stop_risk = self._period_rule_number("daily", "trigger_max_stop_risk_pct", 0.10)
                    stop_price = max(min(ma20, close - 1.8 * atr), trigger * (1.0 - max_stop_risk))
                    out.append(SignalRow(
                        symbol=symbol,
                        name=name,
                        asset_type="stock",
                        strategy_name="daily_trigger",
                        signal_type="短线触发观察",
                        score=round(float(score), 2),
                        entry_price=round(float(trigger), 2),
                        invalid_price=round(float(ma20), 2),
                        stop_loss=round(float(stop_price), 2),
                        take_profit_rule="1-3日不能站稳触发价则放弃；放量跌破5日线或20日线减仓",
                        max_position_pct=min(self.risk_cfg.get("max_stock_position_pct", 0.12), 0.08),
                        reason="日报只看短线触发：价格在20日线之上，短期动量未破坏，且触发价距离现价不超过配置上限。",
                        risk_note="日报信号不代表周线趋势成立，必须控制试仓；触发价过远的候选已自动排除。",
                        predicted_sell_price=_forecast_sell_price(
                            trigger,
                            stop_price,
                            "stock",
                            "daily",
                            technical_target=metrics["high20"] + 2 * atr,
                        ),
                        **self._volume_signal_values(metrics, volume_adjustment),
                    ))
            if close >= ma60 * 0.98 and ret5 < 0 and np.isfinite(rsi) and 30 <= rsi <= 48:
                max_invalid_gap = self._period_rule_number("daily", "low_buy_max_invalid_gap_pct", 0.10)
                invalid_price = max(metrics["low20"], ma60 * 0.98, close * (1.0 - max_invalid_gap))
                max_stop_risk = self._period_rule_number("daily", "low_buy_max_stop_risk_pct", 0.08)
                raw_stop = min(invalid_price - 0.5 * atr, close - 2 * atr)
                stop_price = max(raw_stop, close * (1.0 - max_stop_risk))
                rebound_target = max(ma5, ma20, close + 1.2 * atr)
                volume_adjustment = self._volume_score_adjustment(metrics, "low_buy") * self._period_rule_number("daily", "volume_score_weight", 1.0)
                out.append(SignalRow(
                    symbol=symbol,
                    name=name,
                    asset_type="stock",
                    strategy_name="daily_low_buy",
                    signal_type="低吸观察",
                    score=round(float(58 + max(0, 45 - rsi) + min(10, abs(ret5) * 200) + volume_adjustment), 2),
                    entry_price=round(float(close), 2),
                    invalid_price=round(float(invalid_price), 2),
                    stop_loss=round(float(stop_price), 2),
                    take_profit_rule="反弹到5日/20日线且量能不足时先减仓，不做恋战",
                    max_position_pct=min(self.risk_cfg.get("max_stock_position_pct", 0.12), 0.06),
                    reason="日报低吸只找中期趋势未破后的短线回落，不买单边下跌。",
                    risk_note="跌破回调低点或60日线即失效；日报失效距离和止损风险均受配置上限约束。",
                    predicted_sell_price=round(float(rebound_target), 2),
                    **self._volume_signal_values(metrics, volume_adjustment),
                ))
            return out

        if period == "weekly":
            if close > ma20 and close > ma60 and ret20 > 0 and (not np.isfinite(ret60) or ret60 > -0.03):
                volume_adjustment = self._volume_score_adjustment(metrics, "trend") * self._period_rule_number("weekly", "volume_score_weight", 0.7)
                score = 50 + min(25, max(-10, ret20 * 120)) + min(15, max(-10, ret60 * 70 if np.isfinite(ret60) else 0)) + volume_adjustment
                max_stop_risk = self._period_rule_number("weekly", "stock_max_stop_risk_pct", 0.12)
                stop_price = max(min(ma20 * 0.94, ma60 * 0.97), close * (1.0 - max_stop_risk))
                out.append(SignalRow(
                    symbol=symbol,
                    name=name,
                    asset_type="stock",
                    strategy_name="weekly_trend_continuation",
                    signal_type="下周主线观察",
                    score=round(float(score), 2),
                    entry_price=round(float(close), 2),
                    invalid_price=round(float(max(ma20 * 0.98, ma60 * 1.01)), 2),
                    stop_loss=round(float(stop_price), 2),
                    take_profit_rule="下周若跌破20日线且不能收回，趋势候选降级；排名转弱则换仓",
                    max_position_pct=min(self.risk_cfg.get("max_stock_position_pct", 0.12), 0.10),
                    reason="周报看20日主线延续，不按一天涨跌判断；要求价格在20/60日线上方且20日收益为正。",
                    risk_note="适合计划下周分批，而不是当天追涨。",
                    predicted_sell_price=_forecast_sell_price(
                        close,
                        stop_price,
                        "stock",
                        "weekly",
                        technical_target=metrics["high60"],
                    ),
                    **self._volume_signal_values(metrics, volume_adjustment),
                ))
            return out

        if close > ma60 and (not np.isfinite(ma120) or close > ma120) and ret60 > 0 and metrics["drawdown60"] > -0.16:
            volume_adjustment = self._volume_score_adjustment(metrics, "allocation") * self._period_rule_number("monthly", "volume_score_weight", 0.5)
            score = 50 + min(25, max(-10, ret60 * 100)) + (10 if np.isfinite(ma120) and ma60 > ma120 else 0) + min(10, max(-10, (metrics["drawdown60"] + 0.16) * 80)) + volume_adjustment
            max_stop_risk = self._period_rule_number("monthly", "stock_max_stop_risk_pct", 0.15)
            stop_price = max(
                (ma120 if np.isfinite(ma120) else ma60) * 0.96,
                close * (1.0 - max_stop_risk),
            )
            out.append(SignalRow(
                symbol=symbol,
                name=name,
                asset_type="stock",
                strategy_name="monthly_core_allocation",
                signal_type="月度核心配置观察",
                score=round(float(score), 2),
                entry_price=round(float(close), 2),
                invalid_price=round(float(ma60), 2),
                stop_loss=round(float(stop_price), 2),
                take_profit_rule="月末复核60日趋势、回撤和相对强弱；跌破60日线则退出核心池",
                max_position_pct=min(self.risk_cfg.get("max_stock_position_pct", 0.12), 0.08),
                reason="月报只看中期配置：60日趋势为正、未出现深回撤，适合纳入月度核心池。",
                risk_note="月报不是追当天点位，实际买入应等日报或周报触发。",
                predicted_sell_price=_forecast_sell_price(
                    close,
                    stop_price,
                    "stock",
                    "monthly",
                    technical_target=metrics["high120"],
                ),
                **self._volume_signal_values(metrics, volume_adjustment),
            ))
        return out

    def _score_etf_for_period(self, symbol: str, name: str, hist: pd.DataFrame, period: str) -> list[SignalRow]:
        metrics = self._instrument_metrics(hist)
        if metrics is None:
            return []
        close = metrics["close"]
        ma20 = metrics["ma20"]
        ma60 = metrics["ma60"]
        ma120 = metrics["ma120"]
        ret5 = metrics["ret5"]
        ret20 = metrics["ret20"]
        ret60 = metrics["ret60"]
        vol20 = metrics["volatility20"] if np.isfinite(metrics["volatility20"]) else 0
        dd60 = metrics["drawdown60"] if np.isfinite(metrics["drawdown60"]) else -0.08
        out: list[SignalRow] = []
        if period == "daily":
            if close > ma20 and ret5 > -0.01:
                volume_adjustment = self._volume_score_adjustment(metrics, "trend") * self._period_rule_number("daily", "volume_score_weight", 1.0)
                score = 50 + min(20, max(-10, ret5 * 250)) + min(15, max(-10, ret20 * 80)) + volume_adjustment
                max_stop_risk = self._period_rule_number("daily", "etf_max_stop_risk_pct", 0.06)
                stop_price = max(ma20 * 0.98, close * (1.0 - max_stop_risk))
                out.append(SignalRow(
                    symbol=symbol,
                    name=name,
                    asset_type="etf",
                    strategy_name="daily_etf_trigger",
                    signal_type="ETF短线触发",
                    score=round(float(score), 2),
                    entry_price=round(float(close), 3),
                    invalid_price=round(float(ma20), 3),
                    stop_loss=round(float(stop_price), 3),
                    take_profit_rule="跌破20日线或次日不能延续则降级观察",
                    max_position_pct=min(self.risk_cfg.get("max_etf_position_pct", 0.30), 0.18),
                    reason="日报ETF只看短线触发和20日线，不把它当周/月主线。",
                    risk_note="适合小仓试错，避免单日高开后追入。",
                    predicted_sell_price=_forecast_sell_price(
                        close,
                        stop_price,
                        "etf",
                        "daily",
                        technical_target=metrics["high20"],
                    ),
                    **self._volume_signal_values(metrics, volume_adjustment),
                ))
            return out
        if period == "weekly":
            if close > ma20 and close > ma60 and ret20 > 0:
                volume_adjustment = self._volume_score_adjustment(metrics, "trend") * self._period_rule_number("weekly", "volume_score_weight", 0.7)
                score = 55 + min(25, max(-10, ret20 * 120)) + min(15, max(-10, ret60 * 60)) - min(12, vol20 * 120) + volume_adjustment
                max_stop_risk = self._period_rule_number("weekly", "etf_max_stop_risk_pct", 0.10)
                stop_price = max(ma60 * 0.97, close * (1.0 - max_stop_risk))
                out.append(SignalRow(
                    symbol=symbol,
                    name=name,
                    asset_type="etf",
                    strategy_name="weekly_etf_rotation",
                    signal_type="下周ETF轮动候选",
                    score=round(float(score), 2),
                    entry_price=round(float(close), 3),
                    invalid_price=round(float(ma20 * 0.98), 3),
                    stop_loss=round(float(stop_price), 3),
                    take_profit_rule="排名跌出前6或收盘跌破20日线，下一周调出",
                    max_position_pct=min(self.risk_cfg.get("max_etf_position_pct", 0.30), 0.25),
                    reason="周报ETF看20日轮动和60日趋势过滤，目标是下周持有而非日内波动。",
                    risk_note="周报不使用单日涨跌幅做主判断。",
                    predicted_sell_price=_forecast_sell_price(
                        close,
                        stop_price,
                        "etf",
                        "weekly",
                        technical_target=metrics["high60"],
                    ),
                    **self._volume_signal_values(metrics, volume_adjustment),
                ))
            return out
        if close > ma60 and (not np.isfinite(ma120) or close > ma120) and ret60 > 0 and dd60 > -0.15:
            volume_adjustment = self._volume_score_adjustment(metrics, "allocation") * self._period_rule_number("monthly", "volume_score_weight", 0.5)
            score = 55 + min(25, max(-10, ret60 * 95)) + (10 if np.isfinite(ma120) and ma60 > ma120 else 0) - min(10, abs(dd60) * 50) + volume_adjustment
            max_stop_risk = self._period_rule_number("monthly", "etf_max_stop_risk_pct", 0.12)
            stop_price = max(
                (ma120 if np.isfinite(ma120) else ma60) * 0.96,
                close * (1.0 - max_stop_risk),
            )
            out.append(SignalRow(
                symbol=symbol,
                name=name,
                asset_type="etf",
                strategy_name="monthly_etf_allocation",
                signal_type="月度ETF配置候选",
                score=round(float(score), 2),
                entry_price=round(float(close), 3),
                invalid_price=round(float(ma60), 3),
                stop_loss=round(float(stop_price), 3),
                take_profit_rule="月末复核60/120日趋势，跌破60日线或回撤扩大则降权",
                max_position_pct=min(self.risk_cfg.get("max_etf_position_pct", 0.30), 0.30),
                reason="月报ETF看中期配置价值，要求60日趋势和回撤结构支持持有。",
                risk_note="月报给方向，具体买点仍等日报/周报确认。",
                predicted_sell_price=_forecast_sell_price(
                    close,
                    stop_price,
                    "etf",
                    "monthly",
                    technical_target=metrics["high120"],
                ),
                **self._volume_signal_values(metrics, volume_adjustment),
            ))
        return out

    def _multi_timeframe_cached_history(self, asset_type: str, symbol: str) -> pd.DataFrame:
        # 多周期报告和其他报告一样只读本地历史；缺失部分统一由
        # “检查并更新增量数据”并发补齐，报告按钮绝不自行访问行情接口。
        return self._load_local_history(asset_type, symbol)

    def _multi_timeframe_records(self, scope: str = "all") -> dict:
        scope_key = _normalize_scope(scope)
        cache_key = (self.today.isoformat(), scope_key)
        cached = getattr(self, "_multi_timeframe_record_cache", None)
        if isinstance(cached, dict) and cached.get("key") == cache_key:
            return cached

        config = multi_timeframe_config(self.strategy_cfg.get("multi_timeframe_rotation", {}))
        fundamental_rows = load_fundamentals(self.root, self.today)
        stock_spot = self._read_cache("spot", "stock_zh_a_spot_em", allow_stale=True)
        valuations = valuation_map(stock_spot)
        stock_records = []
        for _, row in self._stock_universe_for_scope(scope_key).iterrows():
            symbol = str(row["symbol"])
            history = self._multi_timeframe_cached_history("stock", symbol)
            if history.empty:
                continue
            code = normalize_multi_timeframe_code(symbol)
            live_valuation = valuations.get(code, {})
            pe_ttm = _to_float(live_valuation.get("pe_ttm"))
            pb = _to_float(live_valuation.get("pb"))
            fundamental = fundamental_rows.get(code, {})
            pool_industry = str(row.get("industry") or "").strip()
            fundamental_industry = str(fundamental.get("industry") or "").strip()
            stock_records.append({
                **fundamental,
                "symbol": symbol,
                "name": str(row.get("name") or symbol),
                "industry": pool_industry if pool_industry not in {"", "未分类"} else (fundamental_industry or "未分类"),
                "category": str(row.get("category") or ""),
                "history": history,
                "pe_ttm": pe_ttm if np.isfinite(pe_ttm) else _to_float(row.get("pe_ttm")),
                "pb": pb if np.isfinite(pb) else _to_float(row.get("pb")),
            })

        etf_config = config["etf"]
        requested_codes = [
            *etf_config.get("offensive_pool", []),
            *etf_config.get("defensive_pool", []),
        ]
        requested_codes = list(dict.fromkeys(normalize_multi_timeframe_code(code) for code in requested_codes))
        configured_names = {
            "510300": "沪深300ETF",
            "510500": "中证500ETF",
            "159915": "创业板ETF",
            "510880": "红利ETF",
            "513100": "纳指ETF",
            "513500": "标普500ETF",
            "159920": "恒生ETF",
            "518880": "黄金ETF",
            "511010": "国债ETF",
            "511880": "货币ETF",
        }
        local_etfs = {
            normalize_multi_timeframe_code(row["symbol"]): row
            for _, row in self._etf_universe().iterrows()
        }
        etf_spot = self._read_cache("spot", "fund_etf_spot_em", allow_stale=True)
        if etf_spot.empty:
            etf_spot = self._get_etf_spot()
        premiums = etf_premium_map(etf_spot)
        defensive_codes = {
            normalize_multi_timeframe_code(code) for code in etf_config.get("defensive_pool", [])
        }
        etf_records = []
        for code in requested_codes:
            local = local_etfs.get(code)
            symbol = str(local["symbol"]) if local is not None else _normalize_code(code)
            history = self._multi_timeframe_cached_history("etf", symbol)
            if history.empty:
                continue
            etf_records.append({
                "symbol": symbol,
                "name": str(local.get("name") if local is not None else configured_names.get(code, code)),
                "category": str(local.get("category") if local is not None else ("防守" if code in defensive_codes else "进攻")),
                "is_defensive": code in defensive_codes,
                "premium_pct": premiums.get(code, np.nan),
                "history": history,
            })

        result = {
            "key": cache_key,
            "config": config,
            "stocks": stock_records,
            "etfs": etf_records,
            "stock_ranked": rank_stock_records(stock_records, config),
            "etf_ranked": rank_etf_records(etf_records, config),
        }
        self._multi_timeframe_record_cache = result
        return result

    @staticmethod
    def _multi_timeframe_market_from_ranked(stocks: pd.DataFrame, etfs: pd.DataFrame) -> dict:
        benchmark = (
            etfs[etfs["symbol"].map(normalize_multi_timeframe_code) == "510300"]
            if not etfs.empty and "symbol" in etfs.columns
            else pd.DataFrame()
        )
        benchmark_above_ma120 = bool(
            not benchmark.empty
            and np.isfinite(_to_float(benchmark.iloc[0].get("ma120")))
            and _to_float(benchmark.iloc[0].get("close")) > _to_float(benchmark.iloc[0].get("ma120"))
        )
        benchmark_ma20_rising = bool(
            not benchmark.empty and _to_float(benchmark.iloc[0].get("slope25")) > 0
        )
        breadth_sample = stocks[stocks["ma60"].notna()] if not stocks.empty and "ma60" in stocks.columns else pd.DataFrame()
        breadth = float((breadth_sample["close"] > breadth_sample["ma60"]).mean()) if not breadth_sample.empty else 0.0
        breadth_positive = breadth > 0.50
        passed = int(benchmark_above_ma120) + int(benchmark_ma20_rising) + int(breadth_positive)
        conditions = (
            f"沪深300{'站上' if benchmark_above_ma120 else '未站上'}MA120；"
            f"短期斜率{'向上' if benchmark_ma20_rising else '未向上'}；"
            f"股票池站上MA60比例{breadth:.1%}"
        )
        if passed == 3:
            return {
                "regime": "多周期进攻",
                "position": 1.0,
                "stock_position": 1.0,
                "force_defensive_etf": False,
                "conditions_passed": passed,
                "reason": f"三项市场条件全部满足，个股与进攻ETF可以按目标组合运行。{conditions}。",
            }
        if passed == 2:
            return {
                "regime": "多周期均衡",
                "position": 0.60,
                "stock_position": 0.60,
                "force_defensive_etf": False,
                "conditions_passed": passed,
                "reason": f"三项市场条件满足两项，总风险仓位上限60%。{conditions}。",
            }
        return {
            "regime": "多周期防守",
            "position": 1.0,
            "stock_position": 0.0,
            "force_defensive_etf": True,
            "conditions_passed": passed,
            "reason": f"市场条件仅满足{passed}项，市场层个股总仓位判断为0；若全部信号裁决仍给出建仓标的，则由组合风控按原有约束分配仓位。ETF只选择黄金、国债或货币类防守资产。{conditions}。",
        }

    def _multi_timeframe_market_regime(self, period: str, scope: str = "all") -> dict:
        bundle = self._multi_timeframe_records(scope)
        market = self._multi_timeframe_market_from_ranked(
            bundle["stock_ranked"],
            bundle["etf_ranked"],
        )
        holding_states = self._multi_timeframe_holding_states("etf", bundle["etf_ranked"])
        etf_risk = self._multi_timeframe_etf_portfolio_risk(bundle, holding_states)
        market["etf_portfolio_risk"] = etf_risk
        if etf_risk.get("force_cash"):
            market["force_defensive_etf"] = True
            market["etf_force_cash"] = True
            market["reason"] = f"{market.get('reason', '')}{etf_risk.get('reason', '')}"
        elif float(etf_risk.get("weight_scale", 1.0)) < 1.0:
            market["reason"] = f"{market.get('reason', '')}{etf_risk.get('reason', '')}"
        return market

    @staticmethod
    def _ensure_multi_timeframe_state_schema(conn: sqlite3.Connection) -> None:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS multi_timeframe_strategy_state (
                strategy_key TEXT PRIMARY KEY,
                cooldown_remaining_days INTEGER NOT NULL DEFAULT 0,
                last_trade_date TEXT,
                trigger_reason TEXT,
                updated_at TEXT NOT NULL
            )
        """)

    def _portfolio_holding_rows(self, asset_type: str) -> list[dict]:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                ensure_portfolio_schema(conn)
                rows = conn.execute(
                    "SELECT * FROM portfolio_holdings WHERE asset_type = ? AND current_weight_pct > 0",
                    (asset_type,),
                ).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error:
            return []

    def _portfolio_symbols(self, asset_type: str) -> set[str]:
        return {str(row.get("symbol") or "") for row in self._portfolio_holding_rows(asset_type)}

    def _multi_timeframe_holding_states(self, asset_type: str, ranked: pd.DataFrame) -> dict[str, dict]:
        cache_key = (self.today.isoformat(), asset_type)
        cache = getattr(self, "_multi_timeframe_holding_state_cache", {})
        if cache_key in cache:
            return cache[cache_key]

        ranked_by_code = {
            normalize_multi_timeframe_code(row.get("symbol")): row
            for _, row in ranked.iterrows()
        } if not ranked.empty else {}
        states: dict[str, dict] = {}
        updates = []
        for holding in self._portfolio_holding_rows(asset_type):
            symbol = str(holding.get("symbol") or "")
            code = normalize_multi_timeframe_code(symbol)
            if not code:
                continue
            ranked_row = ranked_by_code.get(code)
            history = self._multi_timeframe_cached_history(asset_type, symbol)
            history = history.copy().sort_values("trade_date") if not history.empty else history
            entry_text = str(holding.get("entry_date") or holding.get("updated_at") or self.today.isoformat())[:10]
            try:
                entry_date = pd.Timestamp(entry_text).date()
            except Exception:
                entry_date = self.today

            close = _to_float(ranked_row.get("close")) if ranked_row is not None else np.nan
            latest_trade_date = str(ranked_row.get("trade_date") or "") if ranked_row is not None else ""
            high_since_entry = np.nan
            holding_trade_days = 0
            if not history.empty and "trade_date" in history.columns:
                history_dates = pd.to_datetime(history["trade_date"], errors="coerce").dt.date
                usable = history[history_dates.notna() & (history_dates >= entry_date)].copy()
                if not usable.empty:
                    latest_trade_date = str(pd.Timestamp(usable.iloc[-1]["trade_date"]).date())
                    if not np.isfinite(close):
                        close = _to_float(usable.iloc[-1].get("close"))
                    high_column = "high" if "high" in usable.columns else "close"
                    high_since_entry = _to_float(pd.to_numeric(usable[high_column], errors="coerce").max())
                    holding_trade_days = max(0, int(len(usable) - 1))

            high_candidates = [
                value for value in [
                    _to_float(holding.get("high_water_price")),
                    _to_float(holding.get("average_cost")),
                    high_since_entry,
                    close,
                ] if np.isfinite(value) and value > 0
            ]
            high_water = max(high_candidates) if high_candidates else np.nan
            row_values = ranked_row.to_dict() if ranked_row is not None else {}
            state = {
                **row_values,
                **holding,
                "symbol": symbol,
                "code": code,
                "entry_date": entry_date.isoformat(),
                "holding_trade_days": holding_trade_days,
                "high_water_price": high_water,
                "close": close,
                "latest_trade_date": latest_trade_date,
            }
            states[code] = state
            stored_high = _to_float(holding.get("high_water_price"))
            if (
                str(holding.get("entry_date") or "") != entry_date.isoformat()
                or (np.isfinite(high_water) and (not np.isfinite(stored_high) or high_water > stored_high + 1e-9))
            ):
                updates.append((entry_date.isoformat(), high_water if np.isfinite(high_water) else None, symbol))

        if updates:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    ensure_portfolio_schema(conn)
                    conn.executemany(
                        "UPDATE portfolio_holdings SET entry_date = ?, high_water_price = ? WHERE symbol = ?",
                        updates,
                    )
            except sqlite3.Error:
                pass
        cache[cache_key] = states
        self._multi_timeframe_holding_state_cache = cache
        return states

    def _multi_timeframe_trading_days_elapsed(self, start: str, end: str) -> int:
        try:
            start_date = pd.Timestamp(start).date()
            end_date = pd.Timestamp(end).date()
        except Exception:
            return 0
        if end_date <= start_date:
            return 0
        benchmark = self._multi_timeframe_cached_history("etf", "510300.SH")
        if benchmark.empty or "trade_date" not in benchmark.columns:
            return 1
        dates = pd.to_datetime(benchmark["trade_date"], errors="coerce").dt.date
        return int(((dates > start_date) & (dates <= end_date)).sum())

    def _multi_timeframe_etf_portfolio_risk(self, bundle: dict, holding_states: dict[str, dict]) -> dict:
        config = bundle["config"]["etf"]
        latest_dates = [
            str(state.get("latest_trade_date") or state.get("trade_date") or "")
            for state in holding_states.values()
            if str(state.get("latest_trade_date") or state.get("trade_date") or "")
        ]
        if not latest_dates and not bundle["etf_ranked"].empty:
            latest_dates = [str(value) for value in bundle["etf_ranked"].get("trade_date", pd.Series(dtype=str)).dropna()]
        latest_trade_date = max(latest_dates) if latest_dates else self.today.isoformat()

        weighted_rows = []
        for state in holding_states.values():
            weight = _to_float(state.get("current_weight_pct"))
            close = _to_float(state.get("close"))
            high_water = _to_float(state.get("high_water_price"))
            if np.isfinite(weight) and weight > 0 and np.isfinite(close) and close > 0 and np.isfinite(high_water) and high_water > 0:
                weighted_rows.append((weight, close / high_water - 1.0))
        total_weight = sum(weight for weight, _ in weighted_rows)
        drawdown = (
            sum(weight / total_weight * value for weight, value in weighted_rows)
            if total_weight > 0
            else np.nan
        )

        state_key = f"{MULTI_TIMEFRAME_ALGORITHM_KEY}:etf"
        remaining = 0
        last_trade_date = ""
        trigger_reason = ""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_multi_timeframe_state_schema(conn)
                stored = conn.execute(
                    "SELECT * FROM multi_timeframe_strategy_state WHERE strategy_key = ?",
                    (state_key,),
                ).fetchone()
                if stored:
                    stored = dict(stored)
                    remaining = int(stored.get("cooldown_remaining_days") or 0)
                    last_trade_date = str(stored.get("last_trade_date") or "")
                    trigger_reason = str(stored.get("trigger_reason") or "")
                if remaining > 0 and last_trade_date and latest_trade_date > last_trade_date:
                    remaining = max(
                        0,
                        remaining - self._multi_timeframe_trading_days_elapsed(last_trade_date, latest_trade_date),
                    )
                    if remaining == 0:
                        trigger_reason = ""

                cash_threshold = float(config.get("portfolio_cash_drawdown_pct", 0.10))
                if np.isfinite(drawdown) and drawdown <= -cash_threshold and remaining <= 0:
                    remaining = int(config.get("cooldown_days", 10))
                    trigger_reason = f"ETF真实持仓高水位加权回撤{drawdown:.1%}已达到{cash_threshold:.0%}阈值"

                conn.execute("""
                    INSERT INTO multi_timeframe_strategy_state (
                        strategy_key, cooldown_remaining_days, last_trade_date,
                        trigger_reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(strategy_key) DO UPDATE SET
                        cooldown_remaining_days=excluded.cooldown_remaining_days,
                        last_trade_date=excluded.last_trade_date,
                        trigger_reason=excluded.trigger_reason,
                        updated_at=excluded.updated_at
                """, (
                    state_key,
                    remaining,
                    latest_trade_date,
                    trigger_reason,
                    dt.datetime.now().isoformat(timespec="seconds"),
                ))
        except sqlite3.Error:
            pass

        force_cash = remaining > 0
        reduce_threshold = float(config.get("portfolio_reduce_drawdown_pct", 0.06))
        reduce = bool(np.isfinite(drawdown) and drawdown <= -reduce_threshold and not force_cash)
        if force_cash:
            reason = f"。{trigger_reason or 'ETF组合已触发风险关闭'}，转入货币ETF，冷静期剩余{remaining}个交易日。"
            mode = "cash_cooldown"
            weight_scale = 0.0
        elif reduce:
            reason = f"。ETF真实持仓高水位加权回撤{drawdown:.1%}，已达到{reduce_threshold:.0%}阈值，风险仓位减半。"
            mode = "reduce"
            weight_scale = 0.5
        elif weighted_rows:
            reason = f"ETF真实持仓高水位加权回撤{drawdown:.1%}，未触发组合止损。"
            mode = "normal"
            weight_scale = 1.0
        else:
            reason = "未录入可计算的ETF真实持仓，组合回撤规则暂不触发。"
            mode = "untracked"
            weight_scale = 1.0
        return {
            "mode": mode,
            "tracked_holding_count": len(weighted_rows),
            "drawdown": float(drawdown) if np.isfinite(drawdown) else None,
            "weight_scale": weight_scale,
            "force_cash": force_cash,
            "cooldown_remaining_days": remaining,
            "latest_trade_date": latest_trade_date,
            "reason": reason,
        }

    @staticmethod
    def _multi_timeframe_volume_kwargs(row: pd.Series) -> dict:
        volume_ratio = _to_float(row.get("volume_ratio20"))
        if np.isfinite(volume_ratio):
            if volume_ratio >= 1.2:
                volume_state = "温和放量"
            elif volume_ratio <= 0.75:
                volume_state = "缩量"
            else:
                volume_state = "量能正常"
        else:
            volume_state = "暂无量能"
        return {
            "data_trade_date": str(row.get("trade_date") or ""),
            "daily_volume": QuantApp._optional_number(row.get("daily_volume")),
            "daily_amount": QuantApp._optional_number(row.get("daily_amount")),
            "volume_ratio_5": None,
            "volume_ratio_20": QuantApp._optional_number(volume_ratio),
            "amount_ratio_5": None,
            "amount_ratio_20": None,
            "turnover_rate": QuantApp._optional_number(row.get("turnover_rate")),
            "volume_strength": QuantApp._optional_number(volume_ratio),
            "volume_score": round(float(np.clip((volume_ratio - 1.0) * 8.0, -8.0, 8.0)), 2) if np.isfinite(volume_ratio) else 0.0,
            "volume_state": volume_state,
        }

    @staticmethod
    def _ranked_stock_targets(frame: pd.DataFrame, period: str, config: dict, held: set[str]) -> pd.DataFrame:
        if frame.empty:
            return frame
        score_thresholds = dict(config.get("minimum_composite_score") or {})
        minimum_score = float(score_thresholds.get(period, 0.0))
        eligible = frame[
            frame["trend_qualified"]
            & (pd.to_numeric(frame["composite_score"], errors="coerce") >= minimum_score)
        ].copy()
        if eligible.empty:
            return eligible
        eligible = eligible.sort_values(["composite_score", "symbol"], ascending=[False, True]).reset_index(drop=True)
        eligible["strategy_rank"] = np.arange(1, len(eligible) + 1)
        held_normalized = {normalize_multi_timeframe_code(symbol) for symbol in held}

        def filter_new_entries(selected: pd.DataFrame) -> pd.DataFrame:
            if selected.empty:
                return selected
            held_mask = selected["symbol"].map(normalize_multi_timeframe_code).isin(held_normalized)
            return selected[held_mask | stock_entry_mask(selected, period, config)].copy()

        if period == "daily":
            # 日报先在完整候选池上执行周期资格过滤；日线买点过滤完成后再按
            # 综合分截取最多15只，避免排名靠前但不满足日报条件时阻断后续合格标的。
            return filter_new_entries(eligible)
        if period == "monthly":
            return filter_new_entries(eligible.head(int(config.get("monthly_pool_size", 50))))
        target_size = int(config.get("weekly_target_size", 15))
        keep_rank = int(config.get("weekly_keep_rank", 30))
        preserved = eligible[
            eligible["symbol"].map(normalize_multi_timeframe_code).isin(held_normalized)
            & (eligible["strategy_rank"] <= keep_rank)
        ]
        selected_indexes = preserved.index.tolist()
        for index in eligible.index:
            if len(selected_indexes) >= target_size:
                break
            if index not in selected_indexes:
                selected_indexes.append(index)
        selected = eligible.loc[selected_indexes].sort_values("strategy_rank").copy()
        return filter_new_entries(selected)

    @staticmethod
    def _stock_target_weights(frame: pd.DataFrame, config: dict, total_position: float = 1.0) -> dict[str, float]:
        target_total = float(np.clip(_to_float(total_position), 0.0, 1.0))
        if frame.empty or target_total <= 0:
            return {}
        maximum_position = float(config.get("maximum_position", 0.10))
        maximum_industry = float(config.get("maximum_industry_weight", 0.25))
        sleeve_maximum_position = min(1.0, maximum_position / target_total)
        sleeve_maximum_industry = min(1.0, maximum_industry / target_total)
        weights = inverse_volatility_weights(frame, sleeve_maximum_position)
        industry_used: dict[str, float] = {}
        adjusted = {}
        for _, row in frame.sort_values(["composite_score", "symbol"], ascending=[False, True]).iterrows():
            industry = str(row.get("industry") or "未分类")
            remaining = max(0.0, sleeve_maximum_industry - industry_used.get(industry, 0.0))
            sleeve_weight = min(
                sleeve_maximum_position,
                weights.get(str(row["symbol"]), sleeve_maximum_position),
                remaining,
            )
            adjusted[str(row["symbol"])] = sleeve_weight * target_total
            industry_used[industry] = industry_used.get(industry, 0.0) + sleeve_weight
        return adjusted

    def _multi_timeframe_exit_signal(
        self,
        asset_type: str,
        period: str,
        state: dict,
        reasons: list[str],
        trigger_price: float | None = None,
    ) -> SignalRow | None:
        close = _to_float(state.get("close"))
        if not np.isfinite(close) or close <= 0:
            return None
        decimals = 3 if asset_type == "etf" else 2
        strategy_name = (
            MULTI_TIMEFRAME_ETF_STRATEGIES[period]
            if asset_type == "etf"
            else MULTI_TIMEFRAME_STOCK_STRATEGIES[period]
        )
        asset_label = "ETF" if asset_type == "etf" else "个股"
        period_label = {"daily": "日报", "weekly": "周报", "monthly": "月报"}[period]
        trigger = _to_float(trigger_price)
        if not np.isfinite(trigger) or trigger <= 0:
            trigger = close
        score = max(100.0, _to_float(state.get("composite_score")) + 30.0)
        return SignalRow(
            symbol=str(state.get("symbol") or ""),
            name=str(state.get("name") or state.get("symbol") or ""),
            asset_type=asset_type,
            strategy_name=strategy_name,
            signal_type=f"{asset_label}{period_label}持仓退出",
            score=round(float(score), 2),
            base_score=round(float(score), 2),
            entry_price=round(close, decimals),
            invalid_price=round(trigger, decimals),
            stop_loss=round(trigger, decimals),
            take_profit_rule="下一可交易时段按流动性分批减至0仓；涨停、停牌或流动性异常时顺延处理。",
            max_position_pct=0.0,
            reason=f"真实持仓触发退出：{'；'.join(reasons)}。",
            risk_note="这是基于已录入真实持仓生成的风险动作，不是新建仓推荐。",
            trade_action="sell",
            holding_entry_date=str(state.get("entry_date") or ""),
            holding_trade_days=int(state.get("holding_trade_days") or 0),
            current_weight_pct=float(_to_float(state.get("current_weight_pct"))) if np.isfinite(_to_float(state.get("current_weight_pct"))) else 0.0,
            high_water_price=float(_to_float(state.get("high_water_price"))) if np.isfinite(_to_float(state.get("high_water_price"))) else 0.0,
            predicted_sell_price=round(close, decimals),
            **self._multi_timeframe_volume_kwargs(pd.Series(state)),
        )

    def _multi_timeframe_stock_signals(
        self,
        period: str,
        bundle: dict,
        market: dict,
        held_symbols: set[str] | None = None,
    ) -> list[SignalRow]:
        config = bundle["config"]["stock"]
        live_holding_states = (
            self._multi_timeframe_holding_states("stock", bundle["stock_ranked"])
            if held_symbols is None
            else {}
        )
        held = (
            {str(state.get("symbol") or "") for state in live_holding_states.values()}
            if held_symbols is None
            else held_symbols
        )
        exit_codes: set[str] = set()
        signals: list[SignalRow] = []
        exit_rank = int(config.get("weekly_exit_rank", 40))
        minimum_hold_days = int(config.get("minimum_hold_days", 8))
        atr_multiple = float(config.get("trailing_atr_multiple", 3.0))
        stop_loss_pct = float(
            (config.get("stop_loss_pct_by_period") or {}).get(period, config.get("stop_loss_pct", 0.07))
        )
        for code, state in live_holding_states.items():
            close = _to_float(state.get("close"))
            if not np.isfinite(close) or close <= 0 or not state.get("trade_date"):
                continue
            reasons = []
            trigger_levels = []
            rank = int(_to_float(state.get("rank"))) if np.isfinite(_to_float(state.get("rank"))) else 10**6
            if rank > exit_rank:
                reasons.append(f"综合排名第{rank}名，已跌出前{exit_rank}")
            ma60 = _to_float(state.get("ma60"))
            if bool(state.get("below_ma60_two_days")):
                reasons.append("连续两个交易日收盘低于MA60")
                if np.isfinite(ma60):
                    trigger_levels.append(ma60)
            average_cost = _to_float(state.get("average_cost"))
            if np.isfinite(average_cost) and average_cost > 0:
                cost_stop = average_cost * (1.0 - stop_loss_pct)
                if close <= cost_stop:
                    reasons.append(f"相对真实成本亏损达到{stop_loss_pct:.0%}保护线")
                    trigger_levels.append(cost_stop)
            atr = _to_float(state.get("atr14"))
            high_water = _to_float(state.get("high_water_price"))
            holding_days = int(state.get("holding_trade_days") or 0)
            if holding_days >= minimum_hold_days and np.isfinite(atr) and atr > 0 and np.isfinite(high_water):
                trailing_stop = high_water - atr_multiple * atr
                if close <= trailing_stop:
                    reasons.append(f"持仓{holding_days}日后跌破{atr_multiple:g}ATR跟踪止损")
                    trigger_levels.append(trailing_stop)
            if period == "monthly" and not bool(state.get("trend_qualified")):
                reasons.append("月度MA120与60日正动量资格失效")
            if reasons:
                exit_signal = self._multi_timeframe_exit_signal(
                    "stock",
                    period,
                    state,
                    reasons,
                    max(trigger_levels) if trigger_levels else close,
                )
                if exit_signal:
                    signals.append(exit_signal)
                    exit_codes.add(code)

        market_stock_position = _to_float(market.get("stock_position", 0.0))
        if not np.isfinite(market_stock_position):
            market_stock_position = 0.0
        market_weight_scale = float(np.clip(market_stock_position, 0.0, 1.0))
        targets = self._ranked_stock_targets(bundle["stock_ranked"], period, config, held)
        if exit_codes and not targets.empty:
            targets = targets[
                ~targets["symbol"].map(normalize_multi_timeframe_code).isin(exit_codes)
            ].copy()
        if targets.empty:
            return signals
        daily_setups: dict[str, str] = {}
        if period == "daily":
            executable_indexes = []
            for index, row in targets.iterrows():
                close = _to_float(row.get("close"))
                ma20 = _to_float(row.get("ma20"))
                pullback = bool(
                    float(config.get("daily_pullback_return_min", -0.05))
                    <= _to_float(row.get("ret5"))
                    <= float(config.get("daily_pullback_return_max", 0.03))
                    and bool(row.get("touch_ma20"))
                    and close > ma20
                )
                breakout = bool(
                    row.get("breakout20")
                    and float(config.get("breakout_volume_ratio_min", 1.2))
                    <= _to_float(row.get("volume_ratio20"))
                    <= float(config.get("breakout_volume_ratio_max", 2.5))
                )
                strong_pullback = bool(
                    row.get("strong_pullback_available")
                    and row.get("pullback_support_ok")
                    and row.get("restart_confirmed")
                )
                not_extended = _to_float(row.get("ma20_atr")) <= float(config.get("daily_max_ma20_atr", 2.0))
                if not row.get("limit_blocked") and not_extended and (pullback or breakout or strong_pullback):
                    executable_indexes.append(index)
                    daily_setups[str(row["symbol"])] = (
                        "强势首回再启动" if strong_pullback else "回调企稳" if pullback else "温和突破"
                    )
            if executable_indexes:
                daily_target_size = int(config.get("daily_target_size", config.get("weekly_target_size", 15)))
                targets = (
                    targets.loc[executable_indexes]
                    .sort_values(["composite_score", "symbol"], ascending=[False, True])
                    .head(max(0, daily_target_size))
                    .copy()
                )
            else:
                return signals
        weights = self._stock_target_weights(targets, config, market_weight_scale)
        for _, row in targets.iterrows():
            close = _to_float(row.get("close"))
            atr = _to_float(row.get("atr14"))
            ma20 = _to_float(row.get("ma20"))
            ma60 = _to_float(row.get("ma60"))
            if not np.isfinite(close) or close <= 0:
                continue
            setup = daily_setups.get(str(row["symbol"]), "")
            stop_floor = close * (1.0 - stop_loss_pct)
            technical_stop = min(ma60, close - 2.0 * atr) if np.isfinite(ma60) and np.isfinite(atr) else stop_floor
            stop = min(close * 0.995, max(stop_floor, technical_stop))
            code = normalize_multi_timeframe_code(row["symbol"])
            holding_state = live_holding_states.get(code, {})
            holding_days = int(holding_state.get("holding_trade_days") or 0)
            high_water = _to_float(holding_state.get("high_water_price"))
            if holding_days >= minimum_hold_days and np.isfinite(high_water) and np.isfinite(atr) and atr > 0:
                stop = min(close * 0.995, max(stop, high_water - atr_multiple * atr))
            factor_note = (
                f"质量{_to_float(row.get('quality_score')):.1f}、动量{_to_float(row.get('momentum_score')):.1f}、"
                f"低风险{_to_float(row.get('low_risk_score')):.1f}、价值{_to_float(row.get('value_score')):.1f}"
            )
            fundamental_note = (
                f"财务数据截至{row.get('fundamental_report_period')}，公告日{row.get('fundamental_announcement_date')}"
                if bool(row.get("fundamental_available"))
                else "财务快照缺失，质量与价值缺失项按中性分处理"
            )
            if period == "daily":
                strategy_name = MULTI_TIMEFRAME_STOCK_STRATEGIES["daily"]
                signal_type = f"个股今日可买·{setup}"
                take_profit = "目标收益3%；连续两日跌破MA60、亏损7%或排名跌出前40退出"
                risk_note = "执行下一交易日T+1约束；涨停、停牌或开盘显著高于计划价时取消买入。"
            elif period == "weekly":
                strategy_name = MULTI_TIMEFRAME_STOCK_STRATEGIES["weekly"]
                signal_type = "个股周度目标持仓"
                take_profit = "目标收益5%；旧持仓跌出前30才替换，跌出前40或触发8%保护线时退出"
                risk_note = "周报负责排名和目标仓位，实际买点必须等待日报触发。"
            else:
                strategy_name = MULTI_TIMEFRAME_STOCK_STRATEGIES["monthly"]
                signal_type = "个股月度核心池"
                take_profit = "持有满20个交易日后以3%为分段兑现目标；最宽10%保护线，趋势失效时提前移出"
                risk_note = "月报只确定战略股票池，不直接追价；财务数据严格按已公告日期使用。"
            target_return = float((config.get("profit_target_pct") or {}).get(period, 0.0))
            predicted_sell_price = (
                round(close * (1.0 + target_return), 2)
                if target_return > 0
                else _forecast_sell_price(
                    close,
                    stop,
                    "stock",
                    period,
                    technical_target=_to_float(row.get("prior_high20")) + 3 * atr if np.isfinite(atr) else None,
                )
            )
            target_weight = float(weights.get(str(row["symbol"]), min(market_weight_scale, config.get("maximum_position", 0.10))))
            current_weight = _to_float(holding_state.get("current_weight_pct"))
            if not np.isfinite(current_weight):
                current_weight = 0.0
            trade_action = "buy"
            if holding_state:
                trade_action = "reduce" if current_weight > target_weight + 0.005 else "hold"
                if trade_action == "reduce":
                    signal_type = f"{signal_type}·减至目标仓位"
            signals.append(SignalRow(
                symbol=str(row["symbol"]),
                name=str(row["name"]),
                asset_type="stock",
                strategy_name=strategy_name,
                signal_type=signal_type,
                score=round(float(row["composite_score"]), 2),
                base_score=round(float(row["composite_score"]), 2),
                entry_price=round(close, 2),
                invalid_price=round(ma60 if period != "monthly" else _to_float(row.get("ma120")), 2),
                stop_loss=round(stop, 2),
                take_profit_rule=take_profit,
                max_position_pct=round(target_weight, 4),
                reason=(
                    f"多周期综合排名第{int(row.get('strategy_rank', row.get('rank', 0)))}；{factor_note}；"
                    f"{fundamental_note}。" + (f"日报形态为{setup}。" if setup else "")
                ),
                risk_note=risk_note,
                trade_action=trade_action,
                holding_entry_date=str(holding_state.get("entry_date") or ""),
                holding_trade_days=holding_days,
                current_weight_pct=round(float(current_weight), 6),
                high_water_price=round(float(high_water), 4) if np.isfinite(high_water) else 0.0,
                predicted_sell_price=predicted_sell_price,
                **self._multi_timeframe_volume_kwargs(row),
            ))
        return signals

    def _multi_timeframe_etf_signals(
        self,
        period: str,
        bundle: dict,
        market: dict,
        held_symbols: set[str] | None = None,
    ) -> list[SignalRow]:
        frame = bundle["etf_ranked"]
        if frame.empty:
            return []
        config = bundle["config"]["etf"]
        live_holding_states = (
            self._multi_timeframe_holding_states("etf", frame)
            if held_symbols is None
            else {}
        )
        held = (
            {str(state.get("symbol") or "") for state in live_holding_states.values()}
            if held_symbols is None
            else held_symbols
        )
        risk_state = market.get("etf_portfolio_risk", {}) if isinstance(market.get("etf_portfolio_risk"), dict) else {}
        cash_code = normalize_multi_timeframe_code(config.get("cash_code", "511880"))
        premium_exit = float(config.get("premium_exit_limit_pct", 3.0))
        exit_rank = int(config.get("weekly_exit_rank", 5))
        trailing_stop_pct = float(config.get("trailing_stop_pct", 0.08))
        minimum_hold_days = int(config.get("minimum_hold_days", 10))
        cash_signal_periods = {str(value) for value in config.get("cash_signal_periods", ["monthly"])}
        daily_entry_filter = dict((config.get("entry_filters") or {}).get("daily") or {})
        signals: list[SignalRow] = []
        exit_codes: set[str] = set()
        for code, state in live_holding_states.items():
            close = _to_float(state.get("close"))
            if not np.isfinite(close) or close <= 0 or not state.get("trade_date") or code == cash_code:
                continue
            reasons = []
            trigger_levels = []
            is_defensive = bool(state.get("is_defensive"))
            if bool(market.get("etf_force_cash")):
                reasons.append("资产组合回撤已触发货币ETF冷静期")
            elif bool(market.get("force_defensive_etf")) and not is_defensive:
                reasons.append("市场开关进入防守模式，进攻ETF退出")
            premium = _to_float(state.get("premium_pct"))
            if np.isfinite(premium) and premium > premium_exit:
                reasons.append(f"IOPV溢价{premium:.2f}%超过{premium_exit:.1f}%退出线")
            rank = int(_to_float(state.get("rank"))) if np.isfinite(_to_float(state.get("rank"))) else 10**6
            if rank > exit_rank:
                reasons.append(f"周度综合排名第{rank}名，已跌出前{exit_rank}")
            if not bool(state.get("weekly_qualified")):
                reasons.append("MA100、60日收益或短期趋势资格失效")
            if period == "monthly" and not is_defensive and not bool(state.get("monthly_qualified")):
                reasons.append("月度MA200、120日收益或长期趋势资格失效")
            high_water = _to_float(state.get("high_water_price"))
            if np.isfinite(high_water) and high_water > 0:
                trailing_stop = high_water * (1.0 - trailing_stop_pct)
                if close <= trailing_stop:
                    reasons.append(f"相对持仓最高价回撤达到{trailing_stop_pct:.0%}")
                    trigger_levels.append(trailing_stop)
            if reasons:
                exit_signal = self._multi_timeframe_exit_signal(
                    "etf",
                    period,
                    state,
                    reasons,
                    max(trigger_levels) if trigger_levels else close,
                )
                if exit_signal:
                    signals.append(exit_signal)
                    exit_codes.add(code)

        active_held = {
            symbol for symbol in held
            if normalize_multi_timeframe_code(symbol) not in exit_codes
        }
        active_states = {
            code: state for code, state in live_holding_states.items()
            if code not in exit_codes
        }
        if bool(market.get("etf_force_cash")):
            selected = frame[
                frame["symbol"].map(normalize_multi_timeframe_code) == cash_code
            ].head(1).copy()
        else:
            selected = select_etfs(
                frame,
                period,
                bundle["config"],
                held_symbols=active_held,
                holding_states=active_states,
                force_defensive=bool(market.get("force_defensive_etf")),
            )
        if selected.empty:
            return signals
        weights = inverse_volatility_weights(selected, float(config.get("maximum_position", 0.60)))
        weight_scale = float(np.clip(_to_float(risk_state.get("weight_scale", 1.0)), 0.0, 1.0))
        if not np.isfinite(weight_scale):
            weight_scale = 1.0
        if bool(market.get("etf_force_cash")):
            weight_scale = 1.0
        selected_rows = list(selected.iterrows())
        correlations = {}
        if len(selected_rows) == 2:
            left = selected_rows[0][1]
            right = selected_rows[1][1]
            value = multi_timeframe_correlation(left["returns60"], right["returns60"])
            correlations[str(left["symbol"])] = value
            correlations[str(right["symbol"])] = value
        selected_codes = {
            normalize_multi_timeframe_code(symbol) for symbol in selected["symbol"].tolist()
        }
        if period == "weekly" and selected_codes:
            for code, state in active_states.items():
                if code in selected_codes or code == cash_code:
                    continue
                holding_days = int(state.get("holding_trade_days") or 0)
                if holding_days < minimum_hold_days:
                    continue
                exit_signal = self._multi_timeframe_exit_signal(
                    "etf",
                    period,
                    state,
                    [
                        f"新轮动目标在分数差、趋势和相关性约束后替代当前持仓，已持有{holding_days}个交易日"
                    ],
                    _to_float(state.get("close")),
                )
                if exit_signal:
                    signals.append(exit_signal)
                    exit_codes.add(code)

        for _, row in selected.iterrows():
            close = _to_float(row.get("close"))
            ma100 = _to_float(row.get("ma100"))
            atr = _to_float(row.get("atr14"))
            code = normalize_multi_timeframe_code(row["symbol"])
            is_cash = code == cash_code
            if is_cash and period not in cash_signal_periods and not bool(market.get("etf_force_cash")):
                continue
            holding_state = live_holding_states.get(code, {})
            is_held = bool(holding_state)
            if period == "daily" and not is_cash:
                if not (
                    close > _to_float(row.get("ma20"))
                    and _to_float(row.get("ret5")) > -0.05
                    and _to_float(row.get("ma20_atr")) <= 2.0
                    and _to_float(row.get("volatility60"))
                    <= float(daily_entry_filter.get("max_volatility60", float("inf")))
                    and _to_float(row.get("composite_score"))
                    >= float(daily_entry_filter.get("min_composite_score", 0.0))
                    and (bool(row.get("premium_buy_allowed")) or is_held)
                ):
                    continue
            if is_cash:
                stop = close * 0.995
            else:
                stop = close * (1.0 - float(config.get("trailing_stop_pct", 0.08)))
                holding_high = _to_float(holding_state.get("high_water_price"))
                if np.isfinite(holding_high) and holding_high > 0:
                    stop = max(stop, holding_high * (1.0 - trailing_stop_pct))
                if np.isfinite(ma100) and ma100 < close:
                    stop = max(stop, ma100 * 0.98)
                stop = min(stop, close * 0.995)
            premium = _to_float(row.get("premium_pct"))
            premium_note = (
                "现金管理资产不使用QDII溢价过滤"
                if is_cash
                else (f"当前IOPV溢价{premium:+.2f}%" if np.isfinite(premium) else "当前无可靠IOPV溢价数据")
            )
            correlation_value = correlations.get(str(row["symbol"]))
            correlation_note = f"；与另一目标60日相关系数{correlation_value:.2f}" if correlation_value is not None else ""
            defensive = bool(row.get("is_defensive"))
            if period == "daily":
                strategy_name = MULTI_TIMEFRAME_ETF_STRATEGIES["daily"]
                signal_type = "ETF今日防守配置" if defensive else "ETF今日可买"
                take_profit = "目标收益2%；跌破MA100、60日收益转负、持仓后回撤8%或QDII溢价超过3%时退出"
                risk_note = "60日波动率超过1.2%、综合分低于55分或距离MA20超过2ATR时不新买。"
            elif period == "weekly":
                strategy_name = MULTI_TIMEFRAME_ETF_STRATEGIES["weekly"]
                signal_type = "ETF周度防守持仓" if defensive else "ETF周度轮动目标"
                take_profit = "最短计划持有10日；旧持仓仍在前4不换，排名跌出前5或趋势失效退出"
                risk_note = "最多持有两只且60日相关系数不高于0.85；单只目标上限60%。"
            else:
                strategy_name = MULTI_TIMEFRAME_ETF_STRATEGIES["monthly"]
                signal_type = "ETF月度防守方向" if defensive else "ETF月度资产方向"
                take_profit = "月末复核MA200、120日收益和趋势斜率；长期资格失效时切换防守池"
                risk_note = "月度只定资产方向，周报完成轮动，日报检查溢价和追价风险。"
            if is_cash:
                signal_type = {
                    "daily": "ETF今日现金管理",
                    "weekly": "ETF周度现金管理",
                    "monthly": "ETF月度现金管理",
                }[period]
                take_profit = "作为风险关闭期的现金管理仓位；进攻或黄金/国债资产重新满足趋势资格后换出"
                risk_note = "货币ETF以流动性和申赎规则为主，不使用普通权益ETF的趋势止盈目标。"
                cash_return = {"daily": 0.0003, "weekly": 0.0015, "monthly": 0.0040}[period]
                predicted_sell_price = round(close * (1.0 + cash_return), 3)
            else:
                target_return = float((config.get("profit_target_pct") or {}).get(period, 0.0))
                predicted_sell_price = (
                    round(close * (1.0 + target_return), 3)
                    if target_return > 0
                    else _forecast_sell_price(
                        close,
                        stop,
                        "etf",
                        period,
                        technical_target=_to_float(row.get("prior_high20")) + 2 * atr if np.isfinite(atr) else None,
                    )
                )
            target_weight = float(weights.get(str(row["symbol"]), config.get("maximum_position", 0.60))) * weight_scale
            current_weight = _to_float(holding_state.get("current_weight_pct"))
            if not np.isfinite(current_weight):
                current_weight = 0.0
            trade_action = "buy"
            if is_held:
                if not bool(row.get("premium_buy_allowed")) and current_weight < target_weight:
                    target_weight = current_weight
                trade_action = "reduce" if current_weight > target_weight + 0.005 else "hold"
                if trade_action == "reduce":
                    signal_type = f"{signal_type}·减至目标仓位"
                    predicted_sell_price = round(close, 3)
            holding_days = int(holding_state.get("holding_trade_days") or 0)
            high_water = _to_float(holding_state.get("high_water_price"))
            signals.append(SignalRow(
                symbol=str(row["symbol"]),
                name=str(row["name"]),
                asset_type="etf",
                strategy_name=strategy_name,
                signal_type=signal_type,
                score=round(float(row["composite_score"]), 2),
                base_score=round(float(row["composite_score"]), 2),
                entry_price=round(close, 3),
                invalid_price=round(ma100 if np.isfinite(ma100) else stop, 3),
                stop_loss=round(stop, 3),
                take_profit_rule=take_profit,
                max_position_pct=round(target_weight, 4),
                reason=(
                    f"月度分{_to_float(row.get('monthly_score')):.1f}、周度分{_to_float(row.get('weekly_score')):.1f}、"
                    f"综合分{_to_float(row.get('composite_score')):.1f}；{premium_note}{correlation_note}。"
                ),
                risk_note=risk_note,
                trade_action=trade_action,
                holding_entry_date=str(holding_state.get("entry_date") or ""),
                holding_trade_days=holding_days,
                current_weight_pct=round(float(current_weight), 6),
                high_water_price=round(float(high_water), 4) if np.isfinite(high_water) else 0.0,
                predicted_sell_price=predicted_sell_price,
                **self._multi_timeframe_volume_kwargs(row),
            ))
        return signals

    def _collect_multi_timeframe_signals(
        self,
        period: str,
        scope: str,
        market: dict,
    ) -> tuple[list[SignalRow], list[SignalRow]]:
        bundle = self._multi_timeframe_records(scope)
        stock_signals = self._multi_timeframe_stock_signals(period, bundle, market)
        etf_signals = self._multi_timeframe_etf_signals(period, bundle, market)
        return stock_signals, etf_signals

    def _score_multi_timeframe_history_records(
        self,
        period: str,
        stock_records: list[dict],
        etf_records: list[dict],
    ) -> tuple[list[SignalRow], list[SignalRow], dict]:
        config = multi_timeframe_config(self.strategy_cfg.get("multi_timeframe_rotation", {}))
        requested_etfs = {
            normalize_multi_timeframe_code(code)
            for code in [*config["etf"].get("offensive_pool", []), *config["etf"].get("defensive_pool", [])]
        }
        defensive_etfs = {
            normalize_multi_timeframe_code(code) for code in config["etf"].get("defensive_pool", [])
        }
        historical_etfs = []
        for record in etf_records:
            code = normalize_multi_timeframe_code(record.get("symbol"))
            if code not in requested_etfs:
                continue
            historical_etfs.append({
                **record,
                "is_defensive": code in defensive_etfs,
                "premium_pct": np.nan,
            })
        bundle = {
            "config": config,
            "stock_ranked": rank_stock_records(stock_records, config),
            "etf_ranked": rank_etf_records(historical_etfs, config),
        }
        market = self._multi_timeframe_market_from_ranked(bundle["stock_ranked"], bundle["etf_ranked"])
        stocks = self._multi_timeframe_stock_signals(period, bundle, market, held_symbols=set())
        etfs = self._multi_timeframe_etf_signals(period, bundle, market, held_symbols=set())
        return stocks, etfs, market

    def _collect_legacy_daily_stock_signals(self, scope: str = "all") -> list[SignalRow]:
        """保留旧规则用于历史对照；正式日报主流程不再调用。"""
        universe = self._stock_universe_for_scope(scope)
        if universe.empty:
            return []
        signals: list[SignalRow] = []
        # 报告推荐必须覆盖范围内的全部合格标的。
        # 旧版这里使用 stock_scan_limit/head，导致排在后面的合格标的永远不会进入报告。
        for _, row in universe.iterrows():
            hist = self._get_stock_hist(row["symbol"])
            if hist.empty:
                continue
            trend = self._score_trend(row["symbol"], row["name"], "stock", hist)
            if trend:
                signals.append(trend)
            mean = self._score_mean_reversion(row["symbol"], row["name"], "stock", hist)
            if mean:
                signals.append(mean)
            if not trend and not mean:
                watch = self._score_stock_watch(row["symbol"], row["name"], hist)
                if watch:
                    signals.append(watch)
        return signals

    def _collect_legacy_daily_etf_signals(self) -> list[SignalRow]:
        """保留旧规则用于历史对照；正式日报主流程不再调用。"""
        signals: list[SignalRow] = []
        missing_hist_codes = set()
        for _, row in self._etf_universe().iterrows():
            hist = self._get_etf_hist(row["symbol"])
            if hist.empty:
                missing_hist_codes.add(row["symbol"][:6])
                continue
            rot = self._score_etf_rotation(row["symbol"], row["name"], hist)
            if rot:
                signals.append(rot)
            grid = self._score_grid(row["symbol"], row["name"], hist)
            if grid:
                signals.append(grid)
        if missing_hist_codes:
            spot = self._get_etf_spot()
            if not spot.empty and "代码" in spot.columns:
                fallback = spot[spot["代码"].astype(str).isin(missing_hist_codes)].copy()
                for _, row in fallback.iterrows():
                    sig = self._score_etf_spot_fallback(row)
                    if sig:
                        signals.append(sig)
        return signals

    def _collect_period_signals(self, period: str, scope: str = "all") -> tuple[list[SignalRow], list[SignalRow]]:
        """使用同一套周期规则生成日报、周报和月报的生产候选。"""
        period_key = str(period or "daily").strip().lower()
        if period_key not in {"daily", "weekly", "monthly"}:
            raise ValueError(f"unsupported report period: {period_key}")
        scope_key = _normalize_scope(scope)
        cache_key = (self.today.isoformat(), period_key, scope_key)
        if cache_key in self._period_signal_cache:
            stocks, etfs = self._period_signal_cache[cache_key]
            return [replace(signal) for signal in stocks], [replace(signal) for signal in etfs]

        stock_signals: list[SignalRow] = []
        for _, row in self._stock_universe_for_scope(scope_key).iterrows():
            hist = self._get_stock_hist(row["symbol"])
            if hist.empty:
                continue
            stock_signals.extend(
                self._score_stock_for_period(row["symbol"], row["name"], hist, period_key)
            )

        etf_signals: list[SignalRow] = []
        missing_hist_codes: set[str] = set()
        for _, row in self._etf_universe().iterrows():
            hist = self._get_etf_hist(row["symbol"])
            if hist.empty:
                if period_key == "daily":
                    missing_hist_codes.add(str(row["symbol"])[:6])
                continue
            etf_signals.extend(
                self._score_etf_for_period(row["symbol"], row["name"], hist, period_key)
            )

        # 缺少历史日线时不能伪造周期指标；日报只保留明确标注的实时观察降级信号。
        if period_key == "daily" and missing_hist_codes:
            spot = self._get_etf_spot()
            if not spot.empty and "代码" in spot.columns:
                fallback = spot[spot["代码"].astype(str).isin(missing_hist_codes)].copy()
                for _, row in fallback.iterrows():
                    signal = self._score_etf_spot_fallback(row)
                    if signal:
                        etf_signals.append(signal)
        cached_stocks = [replace(signal) for signal in stock_signals]
        cached_etfs = [replace(signal) for signal in etf_signals]
        self._period_signal_cache[cache_key] = (cached_stocks, cached_etfs)
        return [replace(signal) for signal in cached_stocks], [replace(signal) for signal in cached_etfs]

    def _collect_cycle_signals(self, period: str, scope: str = "all") -> tuple[list[SignalRow], list[SignalRow]]:
        """按报告窗口扫描短/中/长周期底部机会和顶部风险预警。"""
        raw_cfg = self.strategy_cfg.get("cycle_turning", {})
        cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
        bottom_threshold = float(np.clip(_to_float(cfg.get("signal_bottom_probability", 0.58)), 0.50, 0.95))
        top_threshold = float(np.clip(_to_float(cfg.get("signal_top_probability", 0.60)), 0.50, 0.95))
        probability_margin = float(np.clip(_to_float(cfg.get("signal_probability_margin", 0.04)), 0.0, 0.40))
        period_key = str(period or "daily").strip().lower()
        cycle_keys = {
            "daily": ["short"],
            "weekly": ["medium"],
            "monthly": ["long"],
        }.get(period_key, ["short", "medium", "long"])

        def signals_for_universe(universe: pd.DataFrame, asset_type: str) -> list[SignalRow]:
            output: list[SignalRow] = []
            prepared: list[tuple[str, str, pd.DataFrame, dict]] = []
            for _, universe_row in universe.iterrows():
                symbol = str(universe_row["symbol"])
                name = str(universe_row["name"])
                hist = self._get_etf_hist(symbol) if asset_type == "etf" else self._get_stock_hist(symbol)
                if hist.empty:
                    continue
                metrics = self._instrument_metrics(hist)
                if not metrics:
                    continue
                close = _to_float(metrics.get("close"))
                if not np.isfinite(close) or close <= 0:
                    continue
                prepared.append((symbol, name, hist, metrics))
            predictions_by_cycle = {
                cycle_key: self.cycle_predictor.predict_many(
                    [(hist, asset_type) for _, _, hist, _ in prepared],
                    cycle_key,
                )
                for cycle_key in cycle_keys
            }
            for item_index, (symbol, name, _hist, metrics) in enumerate(prepared):
                close = _to_float(metrics.get("close"))
                predictions = {
                    cycle_key: predictions_by_cycle[cycle_key][item_index]
                    for cycle_key in cycle_keys
                }
                for cycle_key, prediction in predictions.items():
                    if not prediction.get("available"):
                        continue
                    top_probability = float(np.clip(_to_float(prediction.get("top_probability", 0.0)), 0.0, 1.0))
                    bottom_probability = float(np.clip(_to_float(prediction.get("bottom_probability", 0.0)), 0.0, 1.0))
                    confidence = float(np.clip(_to_float(prediction.get("confidence", 0.0)), 0.0, 1.0))
                    quality = float(np.clip(_to_float(prediction.get("quality_score", 0.0)), 0.0, 1.0))
                    rule_top = float(np.clip(_to_float(prediction.get("rule_top_probability", top_probability)), 0.0, 1.0))
                    rule_bottom = float(np.clip(_to_float(prediction.get("rule_bottom_probability", bottom_probability)), 0.0, 1.0))
                    is_short = cycle_key == "short"
                    is_medium = cycle_key == "medium"
                    atr = _to_float(metrics.get("atr"))
                    if is_short:
                        fallback_risk = close * (0.035 if asset_type == "etf" else 0.055)
                        atr_multiplier = 1.5
                    elif is_medium:
                        fallback_risk = close * (0.050 if asset_type == "etf" else 0.075)
                        atr_multiplier = 1.8
                    else:
                        fallback_risk = close * (0.065 if asset_type == "etf" else 0.10)
                        atr_multiplier = 2.2
                    risk_distance = max(atr * atr_multiplier, fallback_risk) if np.isfinite(atr) else fallback_risk
                    stop_loss = max(0.001, close - risk_distance)
                    technical_target = (
                        metrics.get("high20") if is_short
                        else metrics.get("high60") if is_medium
                        else metrics.get("high120")
                    )
                    predicted_sell = _forecast_sell_price(close, stop_loss, asset_type, period_key, technical_target)
                    decimals = _price_decimals(asset_type)
                    volume_mode = "low_buy" if bottom_probability >= top_probability else "trend"
                    volume_score = self._volume_score_adjustment(metrics, volume_mode)
                    volume_values = self._volume_signal_values(metrics, volume_score)
                    common = {
                        **volume_values,
                        "cycle_used": True,
                        "cycle_key": cycle_key,
                        "cycle_label": str(prediction.get("cycle_label") or CYCLE_LABELS.get(cycle_key, cycle_key)),
                        "cycle_model_key": str(prediction.get("model_key") or "rule_fallback"),
                        "cycle_model_label": str(prediction.get("model_label") or "周期规则回退"),
                        "cycle_training_run_id": str(prediction.get("training_run_id") or ""),
                        "cycle_top_probability": top_probability,
                        "cycle_bottom_probability": bottom_probability,
                        "cycle_rule_top_probability": rule_top,
                        "cycle_rule_bottom_probability": rule_bottom,
                        "cycle_quality_score": quality,
                        "cycle_confidence": confidence,
                        "cycle_explanation": str(prediction.get("explanation") or ""),
                    }
                    if bottom_probability >= bottom_threshold and bottom_probability - top_probability >= probability_margin:
                        score = bottom_probability * 100.0 + confidence * 8.0 + quality * 5.0 + volume_score
                        max_position = (
                            (0.07 if asset_type == "stock" else 0.09) if is_short
                            else (0.08 if asset_type == "stock" else 0.10) if is_medium
                            else (0.09 if asset_type == "stock" else 0.11)
                        )
                        output.append(SignalRow(
                            symbol=symbol,
                            name=name,
                            asset_type=asset_type,
                            strategy_name=f"cycle_{cycle_key}_bottom",
                            signal_type="cycle_bottom_opportunity",
                            score=round(score, 2),
                            base_score=round(score, 2),
                            entry_price=round(close, decimals),
                            invalid_price=round(max(stop_loss, close - risk_distance * 0.75), decimals),
                            stop_loss=round(stop_loss, decimals),
                            take_profit_rule=(
                                f"{CYCLE_LABELS[cycle_key]}底部概率回落至50%以下、触及预测卖出位，或价格跌破止损位时退出。"
                            ),
                            max_position_pct=max_position,
                            reason=(
                                f"{prediction.get('explanation', '')} 当前底部概率高于顶部概率 "
                                f"{(bottom_probability - top_probability):.1%}，达到报告阈值。"
                            ),
                            risk_note=(
                                "周期底部是概率判断，仍可能继续寻底；分批建仓，失效或止损触发后不补仓摊低成本。"
                            ),
                            predicted_sell_price=predicted_sell,
                            cycle_signal="bottom",
                            **common,
                        ))
                    if top_probability >= top_threshold and top_probability - bottom_probability >= probability_margin:
                        score = top_probability * 100.0 + confidence * 8.0 + quality * 5.0 + max(0.0, volume_score)
                        warning_invalid = close * (1.04 if is_short else 1.06 if is_medium else 1.08)
                        output.append(SignalRow(
                            symbol=symbol,
                            name=name,
                            asset_type=asset_type,
                            strategy_name=f"cycle_{cycle_key}_top",
                            signal_type="cycle_top_risk",
                            score=round(score, 2),
                            base_score=round(score, 2),
                            entry_price=round(close, decimals),
                            predicted_sell_price=round(close, decimals),
                            invalid_price=round(warning_invalid, decimals),
                            stop_loss=round(close, decimals),
                            take_profit_rule=(
                                f"{CYCLE_LABELS[cycle_key]}顶部风险预警：已有仓位优先分批止盈或降仓；"
                                "若价格有效突破预警失效位且顶部概率回落，再重新评估。"
                            ),
                            max_position_pct=0.0,
                            reason=(
                                f"{prediction.get('explanation', '')} 当前顶部概率高于底部概率 "
                                f"{(top_probability - bottom_probability):.1%}，达到风险预警阈值。"
                            ),
                            risk_note=(
                                "顶部预警不等于当日最高点；强趋势中可能继续上涨，应采用分批减仓而不是单点反向重仓。"
                            ),
                            cycle_signal="top",
                            **common,
                        ))
            return output

        stock_signals = signals_for_universe(self._stock_universe_for_scope(scope), "stock")
        etf_signals = signals_for_universe(self._etf_universe(), "etf")
        return stock_signals, etf_signals

    def _concentrated_candidate_signals(self, period: str, ranked: pd.DataFrame) -> list[SignalRow]:
        """从完整横截面建立单吊候选，不继承其他算法的入场阈值。"""
        if ranked.empty:
            return []
        strategy_name = MULTI_TIMEFRAME_STOCK_STRATEGIES[period]
        # 候选池只做流动性和价格层面的粗筛；两类趋势买点由
        # concentrated_fusion 统一裁决，避免在入口处误删合法路线。
        rows = ranked[
            ranked.get("liquid", pd.Series(False, index=ranked.index)).fillna(False)
        ]
        signals: list[SignalRow] = []
        for _, row in rows.iterrows():
            close = _to_float(row.get("close"))
            if not np.isfinite(close) or close <= 0:
                continue
            atr = _to_float(row.get("atr14"))
            fallback_risk = max(close * 0.035, 1.5 * atr) if np.isfinite(atr) and atr > 0 else close * 0.035
            stop = max(0.01, close - fallback_risk)
            score = _to_float(row.get("composite_score"))
            if not np.isfinite(score):
                score = 50.0
            signals.append(SignalRow(
                symbol=str(row.get("symbol") or ""),
                name=str(row.get("name") or row.get("symbol") or ""),
                asset_type="stock",
                strategy_name=strategy_name,
                signal_type="单吊集中候选",
                score=round(float(score), 2),
                base_score=round(float(score), 2),
                entry_price=round(close, 2),
                invalid_price=round(stop, 2),
                stop_loss=round(stop, 2),
                predicted_sell_price=round(close + 2.0 * (close - stop), 2),
                take_profit_rule="由单吊趋势加速裁决器设置结构止损和2.0至2.2R目标。",
                max_position_pct=0.50,
                reason="完整质量强度横截面中的趋势加速或建设性回调候选。",
                risk_note="尚未通过单吊两条入场路线的硬门槛，不可直接执行。",
                **self._multi_timeframe_volume_kwargs(row),
            ))
        return signals

    def _apply_concentrated_fusion(
        self,
        signals: list[SignalRow],
        period: str,
        scope: str,
        market: dict,
        profile: dict,
    ) -> tuple[dict, list[SignalRow], dict]:
        """用质量强度横截面和两类趋势买点裁决0–2只集中持仓。"""
        ranked = self._multi_timeframe_records(scope).get("stock_ranked", pd.DataFrame())
        factor_rows = {
            str(row.get("symbol") or ""): row.to_dict()
            for _, row in ranked.iterrows()
        } if isinstance(ranked, pd.DataFrame) and not ranked.empty else {}
        candidates = self._concentrated_candidate_signals(period, ranked)
        raw_config = self.strategy_cfg.get("concentrated_fusion", {})
        selected, runtime = select_concentrated_signals(
            candidates,
            period,
            {},
            factor_rows,
            market,
            raw_config if isinstance(raw_config, dict) else {},
        )
        resolved_profile = dict(profile)
        resolved_profile["ml_runtime"] = {"enabled": False, "reason": "元标签需在新规则积累无泄漏样本后再启用"}
        resolved_profile["concentrated_runtime"] = runtime
        resolved_market = dict(market)
        resolved_market["position"] = float(runtime.get("target_total_position", 0.0))
        resolved_market["reason"] = (
            f"{market.get('reason', '')} 单吊趋势裁决：{runtime.get('position_mode', '空仓')}；"
            f"入口{runtime.get('input_count', 0)}条、硬门槛后{runtime.get('eligible_count', 0)}只、"
            f"最终{runtime.get('selected_count', 0)}只。"
        ).strip()
        return resolved_profile, selected, resolved_market

    def _aux_cache_specs(self) -> dict[str, dict]:
        return {
            "lhb": {
                "cache_key": "stock_lhb_detail_em",
                "date_columns": ("上榜日",),
                "unique_columns": ("代码", "上榜日", "上榜原因"),
            },
            "margin": {
                "cache_key": "stock_margin_detail_sse",
                "date_columns": ("信用交易日期",),
                "unique_columns": ("信用交易日期", "标的证券代码"),
            },
            "announcements": {
                "cache_key": "stock_notice_report",
                "date_columns": ("公告日期",),
                "unique_columns": ("网址", "公告日期", "代码", "公告标题"),
            },
            "northbound": {
                "cache_key": "stock_hsgt_hist_em",
                "date_columns": ("日期",),
                "unique_columns": ("日期",),
            },
        }

    def _aux_update_state_path(self) -> Path:
        return self.cache_dir / "update_meta" / "auxiliary.json"

    def _read_aux_caches(self) -> dict[str, pd.DataFrame]:
        return {
            key: self._read_cache(key, spec["cache_key"], allow_stale=True)
            for key, spec in self._aux_cache_specs().items()
        }

    def refresh_aux_data_incrementally(self, target_trade_date: dt.date | None = None) -> dict:
        """辅助数据按真实日期增量更新，禁止再调用带固定旧默认日期的接口。"""
        aux = self._read_aux_caches()
        target_trade = target_trade_date or self._data_target_day()
        state = read_json(self._aux_update_state_path())
        components = state.get("components") if isinstance(state.get("components"), dict) else {}
        summary = {
            "target_trade_date": target_trade.isoformat(),
            "planned": 0,
            "updated": 0,
            "skipped": 0,
            "retry_cooldown": 0,
            "failed": 0,
            "components": {},
        }
        if not self._remote_refresh_allowed() or not self.data_cfg.get("refresh_aux_data", True):
            summary["skipped"] = len(aux)
            summary["reason"] = "local_read_only"
            self.last_aux_update_summary = summary
            self._aux_data_memory_cache = aux
            return aux

        ak = self._load_akshare()
        current_now = self._data_update_clock()
        now_text = current_now.isoformat(timespec="seconds")
        recent_days = max(1, int(self.data_cfg.get("aux_recent_window_days", 20)))
        overlap_days = max(0, int(self.data_cfg.get("aux_update_overlap_days", 2)))
        retry_cooldown = max(0, int(self.data_cfg.get("aux_retry_cooldown_minutes", 30)))
        for key, spec in self._aux_cache_specs().items():
            cached = aux[key]
            component_state = components.get(key) if isinstance(components.get(key), dict) else {}
            target_day = self.today if key == "announcements" else target_trade
            latest = latest_frame_date(cached, spec["date_columns"])
            checked = parse_date_value(component_state.get("last_checked_through"))
            item = {
                "target_date": target_day.isoformat(),
                "latest_before": latest.isoformat() if latest else "",
                "status": "",
                "request_mode": "date_increment",
                "request_start": target_day.isoformat(),
                "request_end": target_day.isoformat(),
                "rows_received": 0,
                "error": "",
            }
            if (latest is not None and latest >= target_day) or (checked is not None and checked >= target_day):
                item["status"] = "skipped_current"
                summary["skipped"] += 1
                summary["components"][key] = item
                continue

            attempted_target = parse_date_value(component_state.get("last_attempted_target"))
            attempted_at = pd.to_datetime(component_state.get("last_attempted_at"), errors="coerce")
            if (
                component_state.get("last_error")
                and attempted_target == target_day
                and not pd.isna(attempted_at)
                and pd.Timestamp(current_now) - attempted_at < pd.Timedelta(minutes=retry_cooldown)
            ):
                item.update({
                    "status": "skipped_retry_cooldown",
                    "error": str(component_state.get("last_error") or ""),
                })
                summary["skipped"] += 1
                summary["retry_cooldown"] += 1
                summary["components"][key] = item
                continue

            summary["planned"] += 1
            request_start = target_day
            call = None
            if key == "lhb" and hasattr(ak, "stock_lhb_detail_em"):
                recent_floor = target_day - dt.timedelta(days=recent_days - 1)
                if latest is not None and latest >= recent_floor:
                    request_start = max(recent_floor, latest - dt.timedelta(days=overlap_days))
                else:
                    # 旧缓存可能来自接口默认日期。只修复最近窗口，不从多年以前整段重拉。
                    request_start = recent_floor
                    item["request_mode"] = "recent_window_repair"
                call = lambda: ak.stock_lhb_detail_em(
                    start_date=request_start.strftime("%Y%m%d"),
                    end_date=target_day.strftime("%Y%m%d"),
                )
            elif key == "margin" and hasattr(ak, "stock_margin_detail_sse"):
                call = lambda: ak.stock_margin_detail_sse(date=target_day.strftime("%Y%m%d"))
            elif key == "announcements" and hasattr(ak, "stock_notice_report"):
                call = lambda: ak.stock_notice_report(symbol="全部", date=target_day.strftime("%Y%m%d"))
            elif key == "northbound" and hasattr(ak, "stock_hsgt_hist_em"):
                # 该接口只提供完整时间序列，不支持日期参数；因此每天最多调用一次，落地时仍按日期去重。
                item["request_mode"] = "source_full_series_daily_once"
                call = lambda: ak.stock_hsgt_hist_em(symbol="北向资金")

            item["request_start"] = request_start.isoformat()
            component_state.update({
                "last_attempted_at": now_text,
                "last_attempted_target": target_day.isoformat(),
                "last_request_start": request_start.isoformat(),
                "last_request_end": target_day.isoformat(),
                "request_mode": item["request_mode"],
            })
            if call is None:
                error = "AkShare endpoint unavailable"
                item.update({"status": "failed", "error": error})
                component_state.update({"last_error": error, "last_result_rows": 0})
                summary["failed"] += 1
                components[key] = component_state
                summary["components"][key] = item
                continue

            try:
                incoming = call()
                if not isinstance(incoming, pd.DataFrame):
                    raise TypeError(f"invalid response type {type(incoming).__name__}")
                received = int(len(incoming))
                merged = merge_incremental_frames(
                    cached,
                    incoming,
                    date_columns=spec["date_columns"],
                    unique_columns=spec["unique_columns"],
                )
                if not incoming.empty:
                    self._write_cache(key, spec["cache_key"], merged)
                aux[key] = merged
                latest_after = latest_frame_date(merged, spec["date_columns"])
                item.update({
                    "status": "updated" if received else "checked_no_rows",
                    "rows_received": received,
                    "latest_after": latest_after.isoformat() if latest_after else "",
                })
                component_state.update({
                    "last_checked_at": now_text,
                    "last_checked_through": target_day.isoformat(),
                    "last_result_rows": received,
                    "latest_available": latest_after.isoformat() if latest_after else "",
                    "last_error": "",
                })
                summary["updated"] += 1
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                # AkShare 的上交所融资融券接口在目标日期暂无记录时，部分版本
                # 会在给空 DataFrame 设置固定表头时抛出 Length mismatch。这个
                # 情况代表“已检查但无数据”，不是网络或数据更新失败。
                empty_margin_response = (
                    key == "margin"
                    and isinstance(exc, ValueError)
                    and re.search(
                        r"Length mismatch:\s*Expected axis has 0 elements,\s*new values have \d+ elements",
                        str(exc),
                        flags=re.IGNORECASE,
                    )
                )
                if empty_margin_response:
                    item.update({
                        "status": "checked_no_rows",
                        "rows_received": 0,
                        "latest_after": latest.isoformat() if latest else "",
                        "error": "",
                    })
                    component_state.update({
                        "last_checked_at": now_text,
                        "last_checked_through": target_day.isoformat(),
                        "last_result_rows": 0,
                        "latest_available": latest.isoformat() if latest else "",
                        "last_error": "",
                    })
                    summary["updated"] += 1
                else:
                    item.update({"status": "failed", "error": error})
                    component_state.update({"last_error": error, "last_result_rows": 0})
                    summary["failed"] += 1
            components[key] = component_state
            summary["components"][key] = item

        state.update({
            "updated_at": now_text,
            "target_trade_date": target_trade.isoformat(),
            "components": components,
        })
        write_json(self._aux_update_state_path(), state)
        self.last_aux_update_summary = summary
        self._aux_data_memory_cache = aux
        return aux

    def _load_aux_data(self) -> dict:
        if isinstance(self._aux_data_memory_cache, dict):
            return self._aux_data_memory_cache
        if self._remote_refresh_allowed():
            return self.refresh_aux_data_incrementally(self._data_target_day())
        aux = self._read_aux_caches()
        self.last_aux_update_summary = {
            "target_trade_date": self._data_target_day().isoformat(),
            "planned": 0,
            "updated": 0,
            "skipped": len(aux),
            "retry_cooldown": 0,
            "failed": 0,
            "reason": "local_read_only",
        }
        self._aux_data_memory_cache = aux
        return aux

    def _build_summary(
        self,
        signals: list[SignalRow],
        market: dict,
        period: str,
        scope: str = "all",
        aux: Optional[dict] = None,
        algorithm_profile: Optional[dict] = None,
        run_id: str = "",
        base_candidate_count: Optional[int] = None,
    ) -> str:
        lines = []
        title = self.report_cfg.get("report_title", DEFAULT_REPORT_TITLE)
        profile = algorithm_profile or _deep_merge_dict(
            DEFAULT_RECOMMENDATION_ALGORITHMS[DEFAULT_RECOMMENDATION_ALGORITHM],
            {"key": DEFAULT_RECOMMENDATION_ALGORITHM},
        )
        algorithm_key = _normalize_algorithm_key(profile.get("key", DEFAULT_RECOMMENDATION_ALGORITHM))
        window_period = "daily" if algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY else period
        date_window = _report_date_window(self.report_cfg, self.today, window_period)
        algorithm_label = str(profile.get("label", algorithm_key))
        algorithm_version = str(profile.get("version", "1.0"))
        base_count = len(signals) if base_candidate_count is None else int(base_candidate_count)
        lines.append(f"# {title} - {self._period_label(period)} - {_scope_label(scope)} - {algorithm_label}")
        lines.append(f"推荐日期：{date_window['recommendation_date']}")
        lines.append("")
        lines.append("## 算法实验")
        lines.append(f"- 推荐算法：{algorithm_label}（{algorithm_key} v{algorithm_version}）")
        if algorithm_key == "cycle_turning":
            lines.append("- 基础信号引擎：cycle_turning_v2（短10日 / 中20日 / 长60日顶底规则基线 + 分方向机器学习概率）")
        elif algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY:
            lines.append(f"- 基础信号引擎：{CONCENTRATED_FUSION_ENGINE_VERSION}（质量趋势池 + 趋势加速/建设性回调）")
            lines.append("- 验证状态：65%胜率是完成300笔交易以后的样本外准入目标，不是实盘保证。")
        elif algorithm_key == MULTI_TIMEFRAME_ALGORITHM_KEY:
            lines.append(f"- 基础信号引擎：{MULTI_TIMEFRAME_ENGINE_VERSION}（月度定方向、周度选标的、日度定交易）")
            lines.append("- 验证状态：当前为新增规则策略，可生成研究与模拟报告；完成历史盲测和模拟盘前不应直接据此放大实盘资金。")
        else:
            lines.append(f"- 基础信号引擎：{profile.get('signal_engine_version', SIGNAL_ENGINE_VERSION)}（日报/周报/月报统一周期规则）")
        lines.append(f"- 算法说明：{profile.get('description', '')}")
        if run_id:
            lines.append(f"- 实验编号：{run_id}")
        lines.append(f"- 算法筛选前候选：{base_count} 条")
        lines.append(f"- 算法筛选后推荐：{len(signals)} 条")
        ml_runtime = profile.get("ml_runtime", {}) if isinstance(profile.get("ml_runtime"), dict) else {}
        if ml_runtime.get("enabled"):
            lines.append(f"- 机器学习融合：{ml_runtime.get('message', '')}")
            lines.append(f"- 机器学习模型：{ml_runtime.get('model_key', 'ensemble')}；训练版本：{ml_runtime.get('training_run_id') or '规则回退'}")
        elif algorithm_key == "cycle_turning":
            cycle_ml_count = sum(1 for signal in signals if signal.cycle_used and signal.cycle_training_run_id)
            cycle_versions = sorted({signal.cycle_training_run_id for signal in signals if signal.cycle_training_run_id})
            lines.append(
                f"- 周期顶底机器学习：{cycle_ml_count} 条信号融合了已通过样本外门槛的顶部或底部能力；"
                f"其余方向使用周期规则回退。"
            )
            lines.append(f"- 周期模型训练版本：{'、'.join(cycle_versions) if cycle_versions else '暂无可用模型，当前为规则回退'}")
        elif algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY:
            runtime = profile.get("concentrated_runtime", {}) if isinstance(profile.get("concentrated_runtime"), dict) else {}
            lines.append(
                f"- 集中裁决：{runtime.get('position_mode', '空仓')}；"
                f"筛选后 {runtime.get('eligible_count', 0)} 只，最终 {runtime.get('selected_count', 0)} 只，"
                f"目标总仓 {float(runtime.get('target_total_position', 0.0)):.0%}。"
            )
            lines.append("- 机器学习融合：只使用已通过时序验证的周期顶/底方向能力；不可用时回退到周期规则概率。")
        else:
            lines.append("- 机器学习融合：当前算法未启用，使用规则模型基线。")
        lines.append("- 记录说明：本次算法、参数快照、推荐点位和日期窗口已写入 SQLite，后续可按实验编号回测。")
        lines.append("")
        lines.append("## 市场状态")
        lines.append(f"- 选股范围：{_scope_label(scope)}")
        lines.append(f"- 结论：{market.get('regime', 'unknown')}")
        lines.append(f"- 建议总仓位：{int(market.get('position', 0.3) * 100)}%")
        lines.append(f"- 说明：{market.get('reason', '')}")
        if algorithm_key == MULTI_TIMEFRAME_ALGORITHM_KEY:
            etf_risk = market.get("etf_portfolio_risk", {}) if isinstance(market.get("etf_portfolio_risk"), dict) else {}
            drawdown = _to_float(etf_risk.get("drawdown"))
            drawdown_text = f"{drawdown:.2%}" if np.isfinite(drawdown) else "暂无"
            lines.append(
                f"- ETF持仓风险：{etf_risk.get('reason') or '未建立持仓风险状态'}"
                f"（当前高水位加权回撤 {drawdown_text}）"
            )
        lines.append(f"- 建议买入日期区间：{date_window['buy_start']} 至 {date_window['buy_end']}")
        lines.append(f"- 预计卖出日期区间：{date_window['sell_start']} 至 {date_window['sell_end']}")
        lines.append(f"- 信号时间有效期：{date_window['valid_from']} 至 {date_window['valid_until']}")
        lines.append(f"- 交易日说明：{date_window['calendar_note']}")
        lines.append("- 卖出点说明：预测卖出点位结合止损距离、持有周期和历史阻力估算，实盘仍以卖出规则和最新行情为准。")
        lines.append("")
        if signals:
            for signal in signals:
                if not np.isfinite(_to_float(signal.base_score)) or _to_float(signal.base_score) == 0:
                    signal.base_score = round(float(_to_float(signal.score)), 2)
                current_target = _to_float(signal.predicted_sell_price)
                if signal.cycle_signal != "top" and signal.trade_action not in {"reduce", "sell"} and (
                    not np.isfinite(current_target) or current_target <= _to_float(signal.entry_price)
                ):
                    signal.predicted_sell_price = _forecast_sell_price(
                        signal.entry_price,
                        signal.stop_loss,
                        signal.asset_type,
                        period,
                    )
            df = pd.DataFrame([s.__dict__ for s in signals])
            df = df.sort_values(["score", "strategy_name"], ascending=[False, True])
        else:
            df = pd.DataFrame(columns=["symbol", "name", "asset_type", "strategy_name", "signal_type", "score", "base_score", "entry_price", "invalid_price", "stop_loss", "take_profit_rule", "max_position_pct", "reason", "risk_note", "predicted_sell_price"])

        def display_metric(value, digits: int = 2, thousands: bool = False) -> str:
            number = _to_float(value)
            if not np.isfinite(number):
                return "-"
            if thousands:
                return f"{number:,.{digits}f}"
            return f"{number:.{digits}f}"

        def display_signed_metric(value) -> str:
            number = _to_float(value)
            return f"{number if np.isfinite(number) else 0.0:+.2f}"

        def display_pct_metric(value) -> str:
            number = _to_float(value)
            return f"{number:.2f}%" if np.isfinite(number) else "-"

        def render_block(title: str, subset: pd.DataFrame) -> list[str]:
            if not subset.empty:
                subset = subset.sort_values(["score", "symbol"], ascending=[False, True])
            block = [f"## {title}（{len(subset)}）"]
            if subset.empty:
                block.append("- 暂无满足条件的标的")
                return block
            for _, row in subset.iterrows():
                is_cycle_top = bool(row.get("cycle_used", False)) and row.get("cycle_signal") == "top"
                trade_action = str(row.get("trade_action") or "buy")
                is_exit = trade_action == "sell"
                is_reduce = trade_action == "reduce"
                if is_cycle_top:
                    block.append(
                        f"- {row['symbol']} {row['name']} | {row['strategy_name']} | 分数 {row['score']} | 原始分 {row['base_score']} | 参考价 {row['entry_price']} | 建议减仓/卖出 {row['predicted_sell_price']} | 预警失效 {row['invalid_price']} | 建议新增仓位 0%"
                    )
                    block.append(
                        f"  - 日期：预警 {date_window['recommendation_date']} | 减仓观察 {date_window['buy_start']} 至 {date_window['buy_end']} | 风险观察 {date_window['sell_start']} 至 {date_window['sell_end']} | 有效 {date_window['valid_from']} 至 {date_window['valid_until']}"
                    )
                elif is_exit:
                    block.append(
                        f"- {row['symbol']} {row['name']} | {row['strategy_name']} | 风险分 {row['score']} | 参考价 {row['entry_price']} | 建议卖出 {row['predicted_sell_price']} | 触发线 {row['stop_loss']} | 当前仓位 {float(row.get('current_weight_pct') or 0):.1%} | 目标仓位 0%"
                    )
                    block.append(
                        f"  - 日期：风险确认 {date_window['recommendation_date']} | 处理 {date_window['buy_start']} 至 {date_window['buy_end']} | 有效 {date_window['valid_from']} 至 {date_window['valid_until']}"
                    )
                elif is_reduce:
                    block.append(
                        f"- {row['symbol']} {row['name']} | {row['strategy_name']} | 分数 {row['score']} | 参考价 {row['entry_price']} | 当前仓位 {float(row.get('current_weight_pct') or 0):.1%} | 目标仓位 {float(row.get('max_position_pct') or 0):.1%} | 动作 减仓"
                    )
                    block.append(
                        f"  - 日期：推荐 {date_window['recommendation_date']} | 调整 {date_window['buy_start']} 至 {date_window['buy_end']} | 有效 {date_window['valid_from']} 至 {date_window['valid_until']}"
                    )
                else:
                    block.append(
                        f"- {row['symbol']} {row['name']} | {row['strategy_name']} | 分数 {row['score']} | 原始分 {row['base_score']} | 买入 {row['entry_price']} | 预测卖出 {row['predicted_sell_price']} | 失效 {row['invalid_price']} | 止损 {row['stop_loss']} | 仓位 {int(float(row['max_position_pct']) * 100)}%"
                    )
                    block.append(
                        f"  - 日期：推荐 {date_window['recommendation_date']} | 买入 {date_window['buy_start']} 至 {date_window['buy_end']} | 预计卖出 {date_window['sell_start']} 至 {date_window['sell_end']} | 有效 {date_window['valid_from']} 至 {date_window['valid_until']}"
                    )
                if trade_action in {"hold", "reduce", "sell"}:
                    block.append(
                        f"  - 真实持仓：买入日 {row.get('holding_entry_date') or '-'} | "
                        f"已持有 {int(row.get('holding_trade_days') or 0)} 个交易日 | "
                        f"持仓最高价 {display_metric(row.get('high_water_price'), 3)}"
                    )
                block.append(
                    "  - 量能："
                    f"数据日 {row.get('data_trade_date') or '-'} | "
                    f"成交量 {display_metric(row.get('daily_volume'), 0, True)} | "
                    f"成交额 {display_metric(row.get('daily_amount'), 0, True)} | "
                    f"量比5 {display_metric(row.get('volume_ratio_5'))} | "
                    f"量比20 {display_metric(row.get('volume_ratio_20'))} | "
                    f"成交额比5 {display_metric(row.get('amount_ratio_5'))} | "
                    f"成交额比20 {display_metric(row.get('amount_ratio_20'))} | "
                    f"换手率 {display_pct_metric(row.get('turnover_rate'))} | "
                    f"综合强度 {display_metric(row.get('volume_strength'))} | "
                    f"状态 {row.get('volume_state') or '暂无量能'} | "
                    f"量能分 {display_signed_metric(row.get('volume_score'))}"
                )
                block.append("  - 有效性：超过时间有效期需重新生成报告；若提前触及失效位或止损位，信号立即失效。")
                block.append(f"  - 卖出规则：{row['take_profit_rule']}")
                if bool(row.get("ml_used", False)):
                    block.append(
                        f"  - 机器学习：{row.get('ml_explanation', '')}；模型分调整 {float(row.get('ml_score_adjustment', 0)):+.2f}；"
                        f"{'已结合历史真实结果校准' if bool(row.get('ml_calibrated', False)) else '使用行情模型预测'}。"
                    )
                if bool(row.get("cycle_used", False)):
                    block.append(
                        f"  - 周期顶底：{row.get('cycle_label') or '-'} | "
                        f"标的类型 {'ETF' if row.get('asset_type') == 'etf' else '个股'} | "
                        f"顶部概率 {float(row.get('cycle_top_probability', 0)):.1%} | "
                        f"底部概率 {float(row.get('cycle_bottom_probability', 0)):.1%} | "
                        f"模型 {row.get('cycle_model_label') or '周期规则回退'} | "
                        f"质量 {float(row.get('cycle_quality_score', 0)):.1%} | "
                        f"置信度 {float(row.get('cycle_confidence', 0)):.1%}。"
                    )
                block.append(f"  - 理由：{row['reason']}")
                block.append(f"  - 风险：{row['risk_note']}")
            return block

        if algorithm_key == "cycle_turning":
            short_bottom = df[df["strategy_name"] == "cycle_short_bottom"]
            medium_bottom = df[df["strategy_name"] == "cycle_medium_bottom"]
            long_bottom = df[df["strategy_name"] == "cycle_long_bottom"]
            short_top = df[df["strategy_name"] == "cycle_short_top"]
            medium_top = df[df["strategy_name"] == "cycle_medium_top"]
            long_top = df[df["strategy_name"] == "cycle_long_top"]
            lines.extend(render_block("短线小周期底部机会", short_bottom))
            lines.append("")
            lines.extend(render_block("中线周周期底部机会", medium_bottom))
            lines.append("")
            lines.extend(render_block("长线大周期底部机会", long_bottom))
            lines.append("")
            lines.extend(render_block("短线小周期顶部风险", short_top))
            lines.append("")
            lines.extend(render_block("中线周周期顶部风险", medium_top))
            lines.append("")
            lines.extend(render_block("长线大周期顶部风险", long_top))
        elif algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY:
            lines.extend(render_block("单吊目标持仓", df))
            lines.append("")
            lines.append("## 单吊执行规则")
            lines.append("- 报告最多只给出2只股；无合格股或市场风险开关关闭时保持100%现金。")
            lines.append("- 半仓模式只持1只；满仓双股默认55%/45%，两股必须不同行业且最近60日相关系数不高于配置门槛。")
            lines.append("- 满仓单股只在强市、只有1只明显优势股且综合分达到例外门槛时出现；仍建议分两笔成交。")
            lines.append("- 趋势加速要求新高附近确认，建设性回调只在市场广度改善时启用；两条路线都执行结构止损，盈利后逐级保护，弱势单执行时间止损且不向下补仓。")
        elif algorithm_key == MULTI_TIMEFRAME_ALGORITHM_KEY:
            stock = df[df["asset_type"] == "stock"]
            etf = df[df["asset_type"] == "etf"]
            if period == "daily":
                lines.extend(render_block("个股今日执行清单", stock))
                lines.append("")
                lines.extend(render_block("ETF今日执行清单", etf))
            elif period == "weekly":
                lines.extend(render_block("个股下周目标持仓", stock))
                lines.append("")
                lines.extend(render_block("ETF下周轮动目标", etf))
            else:
                lines.extend(render_block("个股月度核心池", stock))
                lines.append("")
                lines.extend(render_block("ETF月度资产方向", etf))
            lines.append("")
            lines.append("## 多周期执行规则")
            lines.append("- 月报负责核心池和长期资产方向；周报负责排名、相关性和目标持仓；日报只在回调企稳或温和突破后给出执行信号。")
            lines.append("- 个股市场开关满足3项时可满额运行，满足2项时总风险仓位上限60%，不超过1项时市场层个股总仓位判断为0；若全部信号裁决仍给出建仓标的，组合层按原有风控约束分配仓位，同时切换ETF防守池。")
            lines.append("- ETF的QDII溢价不超过1.5%才允许新买，超过3%生成退出动作；排名跌出前5、趋势失效或持仓高水位回撤8%同样退出。")
            lines.append("- ETF换仓在无硬性退出时执行最短10个交易日和0.15个横截面标准差的分数差门槛；真实持仓高水位加权回撤6%减半，10%转货币ETF并冷静10个交易日。")
            lines.append("- 持仓退出和组合回撤需要先在首页录入真实持仓、买入日期和持仓最高价；未录入时系统不会虚构持仓动作。")
        elif period == "daily":
            trigger = df[df["strategy_name"].isin(["daily_trigger", "trend_following"])]
            low_buy = df[df["strategy_name"].isin(["daily_low_buy", "mean_reversion"])]
            stock_watch = df[df["strategy_name"] == "stock_observation"]
            etf_watch = df[df["strategy_name"].isin(["daily_etf_trigger", "etf_rotation", "grid", "etf_rotation_spot_fallback"])]
            lines.extend(render_block("今日触发点", trigger))
            lines.append("")
            lines.extend(render_block("今日低吸观察", low_buy))
            lines.append("")
            lines.extend(render_block("大市值个股观察", stock_watch))
            lines.append("")
            lines.extend(render_block("ETF实时观察", etf_watch))
        elif period == "weekly":
            trend = df[df["strategy_name"] == "weekly_trend_continuation"]
            etf = df[df["strategy_name"] == "weekly_etf_rotation"]
            stock_watch = df[df["strategy_name"] == "stock_observation"]
            lines.extend(render_block("下周主线个股", trend))
            lines.append("")
            lines.extend(render_block("下周ETF轮动", etf))
            lines.append("")
            lines.extend(render_block("周线观察池", stock_watch))
        else:
            stock_core = df[df["strategy_name"] == "monthly_core_allocation"]
            etf_core = df[df["strategy_name"] == "monthly_etf_allocation"]
            lines.extend(render_block("月度核心个股配置", stock_core))
            lines.append("")
            lines.extend(render_block("月度核心ETF配置", etf_core))

        if aux is None:
            aux = self._load_aux_data()
        lines.append("")
        lines.append("## 数据状态")
        for key, frame in aux.items():
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                lines.append(f"- {key}: 已获取 {len(frame)} 条")
            elif isinstance(frame, int) and frame > 0:
                lines.append(f"- {key}: 已获取 {frame} 条")
            else:
                lines.append(f"- {key}: 暂无可用数据")
        return "\n".join(lines)

    def _write_report(
        self,
        text: str,
        period: str,
        scope: str = "all",
        algorithm: str = DEFAULT_RECOMMENDATION_ALGORITHM,
    ) -> Path:
        scope_key = _normalize_scope(scope)
        algorithm_key = _normalize_algorithm_key(algorithm)
        algorithm_suffix = "" if algorithm_key == DEFAULT_RECOMMENDATION_ALGORITHM else f"_{algorithm_key}"
        if period == "daily":
            stem = f"daily_recommendation_{self.today.isoformat()}"
            target = self.report_dir / "daily" / f"{stem}_{scope_key}{algorithm_suffix}.md"
        elif period == "weekly":
            y, w, _ = self.today.isocalendar()
            stem = f"weekly_recommendation_{y}-W{w:02d}"
            target = self.report_dir / "weekly" / f"{stem}_{scope_key}{algorithm_suffix}.md"
        else:
            stem = f"monthly_recommendation_{self.today.strftime('%Y-%m')}"
            target = self.report_dir / "monthly" / f"{stem}_{scope_key}{algorithm_suffix}.md"
        _ensure_dir(target.parent)
        target.write_text(text, encoding="utf-8")
        return target

    def run(
        self,
        period: str,
        scope: str = "all",
        algorithm: str | None = None,
    ) -> Path:
        scope_key = _normalize_scope(scope)
        requested_algorithm_key, requested_algorithm_profile = self._algorithm_profile(algorithm)
        cycle_run = requested_algorithm_key == "cycle_turning"
        multi_timeframe_run = requested_algorithm_key == MULTI_TIMEFRAME_ALGORITHM_KEY
        concentrated_fusion_run = requested_algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY
        refresh_snapshot = period == "daily" and bool(self.data_cfg.get("force_refresh_daily", True))
        if cycle_run or multi_timeframe_run or concentrated_fusion_run:
            refresh_snapshot = True
        snapshot = {} if refresh_snapshot else self._load_snapshot(scope_key)
        if snapshot and period == "daily" and not cycle_run and not multi_timeframe_run and not concentrated_fusion_run:
            market = snapshot.get("market", {"regime": "unknown", "position": 0.3, "reason": "快照读取失败，采用防守仓位。"})
            signals = [SignalRow(**item) for item in snapshot.get("signals", [])]
            aux = snapshot.get("aux", {})
        else:
            market_engine = "multi_timeframe" if (multi_timeframe_run or concentrated_fusion_run) else "period_rules"
            market_cache_key = (market_engine, str(period), scope_key)
            if market_cache_key in self._report_market_cache:
                market = dict(self._report_market_cache[market_cache_key])
            else:
                market = (
                    self._multi_timeframe_market_regime(period, scope_key)
                    if (multi_timeframe_run or concentrated_fusion_run)
                    else self._market_regime_for_period(period)
                )
                self._report_market_cache[market_cache_key] = dict(market)
            if cycle_run:
                stock_signals, etf_signals = self._collect_cycle_signals(period, scope_key)
            elif multi_timeframe_run or concentrated_fusion_run:
                stock_signals, etf_signals = self._collect_multi_timeframe_signals(period, scope_key, market)
            else:
                # 三种报告统一使用周期化 V2 规则。历史盲测也调用同一评分器，确保生产、
                # 回测和真实结果学习使用一致的基础候选定义。
                stock_signals, etf_signals = self._collect_period_signals(period, scope_key)
            signals = etf_signals + stock_signals
            aux = self._load_aux_data()
            if period == "daily" and not cycle_run and not multi_timeframe_run and not concentrated_fusion_run:
                self._save_snapshot(market, signals, aux, scope_key)
        base_signals = sorted(signals, key=lambda x: x.score, reverse=True)
        if concentrated_fusion_run:
            algorithm_key = requested_algorithm_key
            algorithm_profile, selected_signals, market = self._apply_concentrated_fusion(
                base_signals,
                period,
                scope_key,
                market,
                requested_algorithm_profile,
            )
        else:
            apply_algorithm = self._apply_recommendation_algorithm
            if getattr(apply_algorithm, "__func__", None) is QuantApp._apply_recommendation_algorithm:
                # 批量报告会按算法并行，显式传入本次市场状态，避免共享实例上的上下文串线。
                algorithm_key, algorithm_profile, selected_signals = apply_algorithm(
                    base_signals,
                    period,
                    algorithm,
                    market=market,
                )
            else:
                # 保持旧脚本和测试替换三参数方法时的兼容性。
                self._recommendation_market_context = market
                algorithm_key, algorithm_profile, selected_signals = apply_algorithm(
                    base_signals,
                    period,
                    algorithm,
                )
        run_id = f"{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}-{algorithm_key}-{uuid.uuid4().hex[:8]}"
        text = self._build_summary(
            selected_signals,
            market,
            period,
            scope=scope_key,
            aux=aux,
            algorithm_profile=algorithm_profile,
            run_id=run_id,
            base_candidate_count=len(base_signals),
        )
        report_path = self._write_report(text, period, scope=scope_key, algorithm=algorithm_key)
        self._record_recommendation_run(
            run_id,
            period,
            scope_key,
            algorithm_key,
            algorithm_profile,
            market,
            base_signals,
            selected_signals,
            report_path,
        )
        self.last_run_id = run_id
        return report_path


def run_report(
    period: str,
    scope: str = "all",
    algorithm: str | None = None,
) -> Path:
    app = QuantApp()
    return app.run(period, scope=scope, algorithm=algorithm)


if __name__ == "__main__":
    print(run_report("daily"))
