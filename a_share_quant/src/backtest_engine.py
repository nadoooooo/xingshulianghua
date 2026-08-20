from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.ml_engine import sync_ml_prediction_outcomes


DEFAULT_BACKTEST_CONFIG = {
    "entry_rule": "limit_touch",
    "commission_pct": 0.0003,
    "slippage_pct": 0.0005,
    "stock_stamp_duty_pct": 0.0005,
    "etf_stamp_duty_pct": 0.0,
    "same_day_conflict": "stop_first",
    "use_invalid_price_as_stop": True,
    "ranking_min_samples": 5,
    "concentrated_dynamic_exit": True,
    "concentrated_time_stop_days": 3,
    "concentrated_time_stop_min_r": 0.5,
    "concentrated_max_hold_days": 8,
    "concentrated_breakeven_trigger_r": 1.0,
    "concentrated_profit_lock_trigger_r": 1.5,
    "concentrated_profit_lock_r": 0.5,
    "concentrated_trailing_trigger_r": 1.0,
    "concentrated_trailing_atr_multiple": 1.8,
}

OUTCOME_LABELS = {
    "pending": "等待买入窗口/未来行情",
    "open": "持仓中",
    "evaluated": "已完成",
    "not_filled": "买入未成交",
    "no_data": "缺少历史行情",
}

BACKTEST_PERIOD_LABELS = {"daily": "日报", "weekly": "周报", "monthly": "月报"}
BACKTEST_SCOPE_LABELS = {"all": "全部", "sh": "沪深股市", "cyb": "创业板", "kcb": "科创板"}
BACKTEST_ASSET_LABELS = {"stock": "个股", "etf": "ETF"}

EXIT_REASON_LABELS = {
    "predicted_sell": "触及预测卖出价",
    "predicted_sell_gap": "高开越过预测卖出价",
    "stop_loss": "触及止损位",
    "stop_loss_gap": "低开越过止损位",
    "invalidated": "触及信号失效位",
    "invalidated_gap": "低开越过信号失效位",
    "window_end": "卖出窗口到期",
    "time_stop": "弱势时间止损",
    "max_hold_exit": "达到最长持有期",
    "breakeven_stop": "盈利后成本保护",
    "profit_lock_stop": "盈利后锁定利润",
    "trailing_stop": "ATR跟踪止盈",
    "breakeven_stop_gap": "低开越过成本保护位",
    "profit_lock_stop_gap": "低开越过锁盈位",
    "trailing_stop_gap": "低开越过跟踪止盈位",
    "cycle_top_window_end": "周期顶部风险观察窗口到期",
}

RESULT_COLUMNS = [
    "outcome_status",
    "entry_date",
    "entry_fill_price",
    "exit_date",
    "exit_price",
    "exit_reason",
    "gross_return_pct",
    "transaction_cost_pct",
    "return_pct",
    "mark_date",
    "mark_price",
    "unrealized_return_pct",
    "max_gain_pct",
    "max_drawdown_pct",
    "holding_trade_days",
    "data_through",
]

RECOMMENDATION_ITEM_MIGRATIONS = {
    "entry_date": "TEXT",
    "exit_date": "TEXT",
    "exit_reason": "TEXT",
    "gross_return_pct": "REAL",
    "transaction_cost_pct": "REAL",
    "mark_date": "TEXT",
    "mark_price": "REAL",
    "unrealized_return_pct": "REAL",
    "holding_trade_days": "INTEGER",
    "data_through": "TEXT",
    "backtest_updated_at": "TEXT",
    "last_backtest_run_id": "TEXT",
    "last_backtest_changed": "INTEGER NOT NULL DEFAULT 0",
}


def _to_float(value, default: float = float("nan")) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except Exception:
        return default


def _to_date(value) -> dt.date | None:
    if value in (None, ""):
        return None
    try:
        return pd.Timestamp(value).date()
    except Exception:
        return None


def _round_or_none(value, digits: int = 4):
    number = _to_float(value)
    return round(number, digits) if np.isfinite(number) else None


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone() is not None


def ensure_backtest_schema(conn: sqlite3.Connection) -> None:
    if _table_exists(conn, "recommendation_items"):
        existing = {row[1] for row in conn.execute("PRAGMA table_info(recommendation_items)")}
        for column, sql_type in RECOMMENDATION_ITEM_MIGRATIONS.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE recommendation_items ADD COLUMN {column} {sql_type}")
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_recommendation_items_analysis
            ON recommendation_items(run_id, asset_type, outcome_status, symbol)
        """)
    if _table_exists(conn, "recommendation_runs"):
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_recommendation_runs_analysis
            ON recommendation_runs(status, period, algorithm_key, scope, created_at DESC)
        """)

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS backtest_runs (
            backtest_run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            as_of_date TEXT NOT NULL,
            data_through TEXT,
            config_hash TEXT NOT NULL,
            config_snapshot TEXT NOT NULL,
            processed_items INTEGER NOT NULL,
            changed_items INTEGER NOT NULL,
            newly_evaluated INTEGER NOT NULL,
            newly_open INTEGER NOT NULL,
            newly_not_filled INTEGER NOT NULL,
            evaluated_total INTEGER NOT NULL,
            open_total INTEGER NOT NULL,
            not_filled_total INTEGER NOT NULL,
            pending_total INTEGER NOT NULL,
            no_data_total INTEGER NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS backtest_algorithm_snapshots (
            backtest_run_id TEXT NOT NULL,
            snapshot_type TEXT NOT NULL,
            algorithm_key TEXT NOT NULL,
            algorithm_label TEXT NOT NULL,
            algorithm_version TEXT NOT NULL,
            rank INTEGER,
            sample_sufficient INTEGER NOT NULL,
            run_count INTEGER NOT NULL,
            recommendation_count INTEGER NOT NULL,
            filled_count INTEGER NOT NULL,
            evaluated_count INTEGER NOT NULL,
            open_count INTEGER NOT NULL,
            not_filled_count INTEGER NOT NULL,
            pending_count INTEGER NOT NULL,
            no_data_count INTEGER NOT NULL,
            fill_rate REAL,
            win_rate REAL,
            avg_return_pct REAL,
            median_return_pct REAL,
            profit_factor REAL,
            avg_max_gain_pct REAL,
            avg_max_drawdown_pct REAL,
            open_avg_return_pct REAL,
            best_return_pct REAL,
            worst_return_pct REAL,
            ranking_score REAL,
            PRIMARY KEY (backtest_run_id, snapshot_type, algorithm_key, algorithm_version),
            FOREIGN KEY (backtest_run_id) REFERENCES backtest_runs(backtest_run_id)
        );
        CREATE INDEX IF NOT EXISTS idx_backtest_runs_created
            ON backtest_runs(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_backtest_snapshots_lookup
            ON backtest_algorithm_snapshots(backtest_run_id, snapshot_type, rank);
    """)


def load_backtest_config(root: Path) -> dict:
    path = root / "configs" / "strategy.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        raw = {}
    supplied = raw.get("backtest", {}) if isinstance(raw, dict) else {}
    cfg = {**DEFAULT_BACKTEST_CONFIG, **(supplied if isinstance(supplied, dict) else {})}
    concentrated = raw.get("concentrated_fusion", {}) if isinstance(raw, dict) else {}
    if isinstance(concentrated, dict):
        mapping = {
            "dynamic_exit": "concentrated_dynamic_exit",
            "time_stop_days": "concentrated_time_stop_days",
            "time_stop_min_r": "concentrated_time_stop_min_r",
            "max_hold_days": "concentrated_max_hold_days",
            "breakeven_trigger_r": "concentrated_breakeven_trigger_r",
            "profit_lock_trigger_r": "concentrated_profit_lock_trigger_r",
            "profit_lock_r": "concentrated_profit_lock_r",
            "trailing_trigger_r": "concentrated_trailing_trigger_r",
            "trailing_atr_multiple": "concentrated_trailing_atr_multiple",
        }
        for source, target in mapping.items():
            if source in concentrated:
                cfg[target] = concentrated[source]
    cfg["commission_pct"] = max(0.0, _to_float(cfg.get("commission_pct"), 0.0003))
    cfg["slippage_pct"] = max(0.0, _to_float(cfg.get("slippage_pct"), 0.0005))
    cfg["stock_stamp_duty_pct"] = max(0.0, _to_float(cfg.get("stock_stamp_duty_pct"), 0.0005))
    cfg["etf_stamp_duty_pct"] = max(0.0, _to_float(cfg.get("etf_stamp_duty_pct"), 0.0))
    cfg["ranking_min_samples"] = max(1, int(_to_float(cfg.get("ranking_min_samples"), 5)))
    cfg["entry_rule"] = str(cfg.get("entry_rule", "limit_touch"))
    cfg["same_day_conflict"] = str(cfg.get("same_day_conflict", "stop_first"))
    cfg["use_invalid_price_as_stop"] = bool(cfg.get("use_invalid_price_as_stop", True))
    return cfg


def _history_cache_path(root: Path, asset_type: str, symbol: str) -> Path:
    category = "etf_hist" if str(asset_type).lower() == "etf" else "stock_hist"
    filename = str(symbol).replace(".", "_") + ".csv"
    return root / "data" / "cache" / category / filename


def _load_history(
    conn: sqlite3.Connection,
    root: Path,
    asset_type: str,
    symbol: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    table = "etf_hist" if str(asset_type).lower() == "etf" else "stock_hist"
    if _table_exists(conn, table):
        try:
            frames.append(pd.read_sql_query(
                f"SELECT trade_date, open, high, low, close FROM {table} WHERE symbol = ? ORDER BY trade_date",
                conn,
                params=(symbol,),
            ))
        except Exception:
            pass
    cache_path = _history_cache_path(root, asset_type, symbol)
    if cache_path.exists():
        try:
            frames.append(pd.read_csv(cache_path, usecols=lambda col: col in {"trade_date", "open", "high", "low", "close"}))
        except Exception:
            pass
    frames = [frame for frame in frames if isinstance(frame, pd.DataFrame) and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["trade_date", "open", "high", "low", "close"])
    out = pd.concat(frames, ignore_index=True)
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.date
    for column in ["open", "high", "low", "close"]:
        out[column] = pd.to_numeric(out.get(column), errors="coerce")
    out = out.dropna(subset=["trade_date", "close"])
    for column in ["open", "high", "low"]:
        out[column] = out[column].fillna(out["close"])
    return out.drop_duplicates("trade_date", keep="last").sort_values("trade_date").reset_index(drop=True)


def _net_return(entry_price: float, exit_price: float, asset_type: str, cfg: dict) -> tuple[float, float, float]:
    gross = exit_price / entry_price - 1.0
    buy_cost = cfg["commission_pct"] + cfg["slippage_pct"]
    stamp = cfg["etf_stamp_duty_pct"] if str(asset_type).lower() == "etf" else cfg["stock_stamp_duty_pct"]
    sell_cost = cfg["commission_pct"] + cfg["slippage_pct"] + stamp
    net = (exit_price * (1.0 - sell_cost)) / (entry_price * (1.0 + buy_cost)) - 1.0
    return gross * 100.0, (gross - net) * 100.0, net * 100.0


def _entry_fill(row: pd.Series, target: float, cfg: dict) -> float | None:
    open_price = _to_float(row.get("open"))
    high = _to_float(row.get("high"))
    low = _to_float(row.get("low"))
    if cfg.get("entry_rule") != "limit_touch" or not np.isfinite(target) or target <= 0:
        return open_price if np.isfinite(open_price) and open_price > 0 else None
    if np.isfinite(open_price) and 0 < open_price <= target:
        return open_price
    if np.isfinite(low) and np.isfinite(high) and low <= target <= high:
        return target
    return None


def _protective_level(item: dict, entry_fill: float, cfg: dict) -> tuple[float | None, str]:
    candidates: list[tuple[float, str]] = []
    stop = _to_float(item.get("stop_loss"))
    if np.isfinite(stop) and 0 < stop < entry_fill:
        candidates.append((stop, "stop_loss"))
    invalid = _to_float(item.get("invalid_price"))
    if cfg.get("use_invalid_price_as_stop") and np.isfinite(invalid) and 0 < invalid < entry_fill:
        candidates.append((invalid, "invalidated"))
    if not candidates:
        return None, ""
    return max(candidates, key=lambda pair: pair[0])


def _is_concentrated_trade(item: dict, cfg: dict) -> bool:
    if not bool(cfg.get("concentrated_dynamic_exit", True)):
        return False
    return (
        str(item.get("strategy_name") or "") == "concentrated_fusion"
        or str(item.get("algorithm_key") or "") == "concentrated_fusion"
        or str(item.get("signal_type") or "").startswith("单吊·")
    )


def _break_even_price(entry_price: float, asset_type: str, cfg: dict) -> float:
    buy_cost = cfg["commission_pct"] + cfg["slippage_pct"]
    stamp = cfg["etf_stamp_duty_pct"] if str(asset_type).lower() == "etf" else cfg["stock_stamp_duty_pct"]
    sell_cost = cfg["commission_pct"] + cfg["slippage_pct"] + stamp
    return entry_price * (1.0 + buy_cost) / max(1e-12, 1.0 - sell_cost)


def _atr14(history: pd.DataFrame) -> pd.Series:
    high = pd.to_numeric(history.get("high"), errors="coerce")
    low = pd.to_numeric(history.get("low"), errors="coerce")
    close = pd.to_numeric(history.get("close"), errors="coerce")
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    return true_range.rolling(14, min_periods=3).mean()


def _evaluate_cycle_top_warning(item: dict, history: pd.DataFrame, as_of_date: dt.date) -> dict:
    """顶部信号按“及时减仓相对继续持有的避损收益”评估，避免当成买入信号反向计分。"""
    buy_start = _to_date(item.get("buy_start"))
    buy_end = _to_date(item.get("buy_end"))
    sell_end = _to_date(item.get("sell_end"))
    result = {column: None for column in RESULT_COLUMNS}
    result["outcome_status"] = "pending"
    if buy_start is None or buy_end is None or sell_end is None:
        result["outcome_status"] = "no_data"
        return result
    if history.empty:
        result["outcome_status"] = "no_data" if as_of_date >= buy_end else "pending"
        return result
    usable = history[history["trade_date"] <= as_of_date].copy()
    if usable.empty:
        return result
    data_through = usable["trade_date"].max()
    result["data_through"] = data_through.isoformat()
    if data_through < buy_start:
        return result
    reference_rows = usable[(usable["trade_date"] >= buy_start) & (usable["trade_date"] <= buy_end)]
    if reference_rows.empty:
        if data_through >= buy_end and as_of_date >= buy_end:
            result["outcome_status"] = "no_data"
        return result
    reference_row = reference_rows.iloc[0]
    reference_price = _to_float(reference_row.get("open"))
    if not np.isfinite(reference_price) or reference_price <= 0:
        reference_price = _to_float(reference_row.get("close"))
    if not np.isfinite(reference_price) or reference_price <= 0:
        result["outcome_status"] = "no_data"
        return result
    reference_date = reference_row["trade_date"]
    completed = data_through >= sell_end and as_of_date >= sell_end
    endpoint_rows = usable[
        (usable["trade_date"] >= reference_date)
        & (usable["trade_date"] <= (sell_end if completed else data_through))
    ]
    if endpoint_rows.empty:
        endpoint_rows = reference_rows.iloc[:1]
    endpoint_row = endpoint_rows.iloc[-1]
    endpoint_date = endpoint_row["trade_date"]
    endpoint_price = _to_float(endpoint_row.get("close"), reference_price)
    avoided_return = (reference_price / endpoint_price - 1.0) * 100.0 if endpoint_price > 0 else 0.0
    min_low = _to_float(endpoint_rows.get("low", pd.Series([reference_price])).min(), reference_price)
    max_high = _to_float(endpoint_rows.get("high", pd.Series([reference_price])).max(), reference_price)
    max_avoided_loss = max(0.0, (reference_price / max(min_low, 1e-12) - 1.0) * 100.0)
    adverse_rise = min(0.0, (reference_price / max(max_high, 1e-12) - 1.0) * 100.0)
    result.update({
        "outcome_status": "evaluated" if completed else "open",
        "entry_date": reference_date.isoformat(),
        "entry_fill_price": round(float(reference_price), 4),
        "mark_date": endpoint_date.isoformat(),
        "mark_price": round(float(endpoint_price), 4),
        "max_gain_pct": round(float(max_avoided_loss), 4),
        "max_drawdown_pct": round(float(adverse_rise), 4),
        "holding_trade_days": max(0, int(len(endpoint_rows) - 1)),
    })
    if completed:
        result.update({
            "exit_date": endpoint_date.isoformat(),
            "exit_price": round(float(endpoint_price), 4),
            "exit_reason": "cycle_top_window_end",
            "gross_return_pct": round(float(avoided_return), 4),
            "transaction_cost_pct": 0.0,
            "return_pct": round(float(avoided_return), 4),
            "unrealized_return_pct": None,
        })
    else:
        result["unrealized_return_pct"] = round(float(avoided_return), 4)
    return result


def evaluate_recommendation(
    item: dict,
    history: pd.DataFrame,
    as_of_date: dt.date,
    cfg: dict,
    *,
    defer_window_end_date: dt.date | None = None,
) -> dict:
    if (
        str(item.get("cycle_signal") or "").lower() == "top"
        or str(item.get("trade_action") or "").lower() in {"reduce", "sell"}
    ):
        return _evaluate_cycle_top_warning(item, history, as_of_date)
    buy_start = _to_date(item.get("buy_start"))
    buy_end = _to_date(item.get("buy_end"))
    sell_start = _to_date(item.get("sell_start"))
    sell_end = _to_date(item.get("sell_end"))
    base_result = {column: None for column in RESULT_COLUMNS}
    base_result["outcome_status"] = "pending"

    if buy_start is None or buy_end is None or sell_end is None:
        base_result["outcome_status"] = "no_data"
        return base_result
    if history.empty:
        base_result["outcome_status"] = "no_data" if as_of_date >= buy_end else "pending"
        return base_result

    usable = history[history["trade_date"] <= as_of_date].copy()
    if usable.empty:
        return base_result
    data_through = usable["trade_date"].max()
    base_result["data_through"] = data_through.isoformat()
    if data_through < buy_start:
        return base_result

    buy_rows = usable[(usable["trade_date"] >= buy_start) & (usable["trade_date"] <= buy_end)]
    target_entry = _to_float(item.get("entry_price"))
    entry_row = None
    entry_fill = None
    for _, row in buy_rows.iterrows():
        fill = _entry_fill(row, target_entry, cfg)
        if fill is not None:
            entry_row = row
            entry_fill = fill
            break

    if entry_row is None or entry_fill is None:
        if data_through >= buy_end and as_of_date >= buy_end:
            base_result["outcome_status"] = "not_filled"
        return base_result

    entry_date = entry_row["trade_date"]
    base_result["entry_date"] = entry_date.isoformat()
    base_result["entry_fill_price"] = round(float(entry_fill), 4)
    protective_level, protective_reason = _protective_level(item, entry_fill, cfg)
    target_exit = _to_float(item.get("predicted_sell_price"))
    if not np.isfinite(target_exit) or target_exit <= entry_fill:
        target_exit = float("nan")

    exit_date = None
    exit_price = None
    exit_reason = ""
    after_entry = usable[usable["trade_date"] > entry_date].copy()
    dynamic_exit = _is_concentrated_trade(item, cfg)
    initial_risk = entry_fill - protective_level if protective_level is not None else float("nan")
    if not np.isfinite(initial_risk) or initial_risk <= 0:
        dynamic_exit = False
    # 今日开盘前只能使用上一交易日已经完成的ATR，避免用当日高低价设置当日止损。
    atr_values = _atr14(usable).shift(1) if dynamic_exit else pd.Series(index=usable.index, dtype=float)
    highest_high = entry_fill
    highest_close = entry_fill
    reached_r = 0.0
    for holding_day, (row_index, row) in enumerate(after_entry.iterrows(), start=1):
        trade_date = row["trade_date"]
        open_price = _to_float(row.get("open"))
        high = _to_float(row.get("high"))
        low = _to_float(row.get("low"))
        close = _to_float(row.get("close"))
        prior_reached_r = reached_r
        prior_highest_close = highest_close
        active_level = protective_level
        active_reason = protective_reason
        if dynamic_exit:
            asset_type = item.get("asset_type", "stock")
            if prior_reached_r >= _to_float(cfg.get("concentrated_breakeven_trigger_r"), 1.0):
                active_level = max(
                    active_level or 0.0,
                    _break_even_price(entry_fill, asset_type, cfg),
                )
                active_reason = "breakeven_stop"
            if prior_reached_r >= _to_float(cfg.get("concentrated_profit_lock_trigger_r"), 1.5):
                active_level = max(
                    active_level or 0.0,
                    entry_fill + _to_float(cfg.get("concentrated_profit_lock_r"), 0.5) * initial_risk,
                )
                active_reason = "profit_lock_stop"
            atr = _to_float(atr_values.get(row_index))
            if (
                prior_reached_r >= _to_float(cfg.get("concentrated_trailing_trigger_r"), 1.0)
                and np.isfinite(atr)
                and atr > 0
            ):
                trailing_level = prior_highest_close - _to_float(cfg.get("concentrated_trailing_atr_multiple"), 1.8) * atr
                if trailing_level > (active_level or 0.0):
                    active_level = trailing_level
                    active_reason = "trailing_stop"
        target_active = sell_start is None or trade_date >= sell_start
        current_reached_r = prior_reached_r
        if dynamic_exit and np.isfinite(high):
            current_reached_r = max(current_reached_r, (high - entry_fill) / initial_risk)
        stop_hit = active_level is not None and np.isfinite(low) and low <= active_level
        target_hit = target_active and np.isfinite(target_exit) and np.isfinite(high) and high >= target_exit

        if active_level is not None and np.isfinite(open_price) and open_price <= active_level:
            exit_date, exit_price = trade_date, open_price
            exit_reason = active_reason + "_gap"
        elif target_active and np.isfinite(target_exit) and np.isfinite(open_price) and open_price >= target_exit:
            exit_date, exit_price = trade_date, open_price
            exit_reason = "predicted_sell_gap"
        elif stop_hit and target_hit:
            if cfg.get("same_day_conflict") == "target_first":
                exit_date, exit_price, exit_reason = trade_date, target_exit, "predicted_sell"
            else:
                exit_date, exit_price, exit_reason = trade_date, active_level, active_reason
        elif stop_hit:
            exit_date, exit_price, exit_reason = trade_date, active_level, active_reason
        elif target_hit:
            exit_date, exit_price, exit_reason = trade_date, target_exit, "predicted_sell"
        elif (
            dynamic_exit
            and holding_day >= int(_to_float(cfg.get("concentrated_time_stop_days"), 3))
            and current_reached_r < _to_float(cfg.get("concentrated_time_stop_min_r"), 0.5)
            and np.isfinite(close)
            and close > 0
        ):
            exit_date, exit_price, exit_reason = trade_date, close, "time_stop"
        elif (
            dynamic_exit
            and holding_day >= int(_to_float(cfg.get("concentrated_max_hold_days"), 8))
            and np.isfinite(close)
            and close > 0
        ):
            exit_date, exit_price, exit_reason = trade_date, close, "max_hold_exit"
        elif (
            not dynamic_exit
            and
            trade_date >= sell_end
            and trade_date != defer_window_end_date
            and np.isfinite(close)
            and close > 0
        ):
            exit_date, exit_price, exit_reason = trade_date, close, "window_end"

        if exit_date is not None:
            break
        if dynamic_exit:
            if np.isfinite(high):
                highest_high = max(highest_high, high)
                reached_r = max(reached_r, current_reached_r)
            if np.isfinite(close):
                highest_close = max(highest_close, close)

    outcome_status = "evaluated" if exit_date is not None else "open"
    if exit_date is not None:
        mark_row = usable[usable["trade_date"] == exit_date].iloc[-1]
    else:
        mark_row = after_entry.iloc[-1] if not after_entry.empty else entry_row
    mark_date = mark_row["trade_date"]
    mark_price = _to_float(mark_row.get("close"), entry_fill)
    endpoint_date = exit_date or mark_date
    excursion_rows = usable[(usable["trade_date"] > entry_date) & (usable["trade_date"] <= endpoint_date)]
    if excursion_rows.empty:
        max_gain_pct = 0.0
        max_drawdown_pct = 0.0
        holding_days = 0
    else:
        max_gain_pct = max(0.0, (_to_float(excursion_rows["high"].max(), entry_fill) / entry_fill - 1.0) * 100.0)
        max_drawdown_pct = min(0.0, (_to_float(excursion_rows["low"].min(), entry_fill) / entry_fill - 1.0) * 100.0)
        holding_days = int(len(excursion_rows))

    base_result.update({
        "outcome_status": outcome_status,
        "mark_date": mark_date.isoformat(),
        "mark_price": round(float(mark_price), 4),
        "max_gain_pct": round(float(max_gain_pct), 4),
        "max_drawdown_pct": round(float(max_drawdown_pct), 4),
        "holding_trade_days": holding_days,
    })

    if outcome_status == "evaluated" and exit_price is not None:
        gross, cost, net = _net_return(entry_fill, exit_price, item.get("asset_type", "stock"), cfg)
        base_result.update({
            "exit_date": exit_date.isoformat(),
            "exit_price": round(float(exit_price), 4),
            "exit_reason": exit_reason,
            "gross_return_pct": round(float(gross), 4),
            "transaction_cost_pct": round(float(cost), 4),
            "return_pct": round(float(net), 4),
            "unrealized_return_pct": None,
        })
    else:
        _, _, unrealized = _net_return(entry_fill, mark_price, item.get("asset_type", "stock"), cfg)
        base_result["unrealized_return_pct"] = round(float(unrealized), 4)
    return base_result


def _same_value(left, right) -> bool:
    if left is None and right is None:
        return True
    left_number = _to_float(left)
    right_number = _to_float(right)
    if np.isfinite(left_number) and np.isfinite(right_number):
        return abs(left_number - right_number) <= 1e-7
    return str(left or "") == str(right or "")


def _canonical_item_rows(conn: sqlite3.Connection) -> list[dict]:
    if not (_table_exists(conn, "recommendation_runs") and _table_exists(conn, "recommendation_items")):
        return []
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        WITH canonical_runs AS (
            SELECT * FROM (
                SELECT r.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY report_date, period, scope, algorithm_key, algorithm_version, config_hash
                           ORDER BY created_at DESC, run_id DESC
                       ) AS duplicate_rank
                FROM recommendation_runs r
                WHERE status = 'complete'
            )
            WHERE duplicate_rank = 1
        )
        SELECT i.*, r.created_at AS recommendation_created_at, r.report_date,
               r.period, r.scope, r.algorithm_key, r.algorithm_label,
               r.algorithm_version, r.config_hash
        FROM canonical_runs r
        JOIN recommendation_items i ON i.run_id = r.run_id
    """).fetchall()
    return [dict(row) for row in rows]


def algorithm_metrics(conn: sqlite3.Connection, cfg: dict) -> list[dict]:
    grouped: dict[tuple[str, str], dict] = {}
    for row in _canonical_item_rows(conn):
        key = (str(row.get("algorithm_key", "")), str(row.get("algorithm_version", "")))
        group = grouped.setdefault(key, {
            "algorithm_key": key[0],
            "algorithm_label": str(row.get("algorithm_label", key[0])),
            "algorithm_version": key[1],
            "run_ids": set(),
            "items": [],
        })
        group["run_ids"].add(row.get("run_id"))
        group["items"].append(row)

    metrics: list[dict] = []
    min_samples = int(cfg.get("ranking_min_samples", 5))
    for group in grouped.values():
        items = group["items"]
        statuses = [str(item.get("outcome_status") or "pending") for item in items]
        evaluated = [item for item in items if item.get("outcome_status") == "evaluated" and np.isfinite(_to_float(item.get("return_pct")))]
        open_items = [item for item in items if item.get("outcome_status") == "open"]
        returns = [_to_float(item.get("return_pct")) for item in evaluated]
        positive = [value for value in returns if value > 0]
        negative = [value for value in returns if value < 0]
        filled_count = statuses.count("evaluated") + statuses.count("open")
        resolved_entry = filled_count + statuses.count("not_filled")
        fill_rate = 100.0 * filled_count / resolved_entry if resolved_entry else None
        win_rate = 100.0 * len(positive) / len(returns) if returns else None
        avg_return = float(np.mean(returns)) if returns else None
        median_return = float(np.median(returns)) if returns else None
        profit_factor = None
        if returns:
            if negative:
                profit_factor = sum(positive) / abs(sum(negative)) if positive else 0.0
            elif positive:
                profit_factor = 99.0
            else:
                profit_factor = 0.0
        drawdowns = [_to_float(item.get("max_drawdown_pct")) for item in evaluated]
        drawdowns = [value for value in drawdowns if np.isfinite(value)]
        gains = [_to_float(item.get("max_gain_pct")) for item in evaluated]
        gains = [value for value in gains if np.isfinite(value)]
        open_returns = [_to_float(item.get("unrealized_return_pct")) for item in open_items]
        open_returns = [value for value in open_returns if np.isfinite(value)]
        ranking_score = None
        if returns:
            confidence = min(1.0, math.sqrt(len(returns) / max(1, min_samples)))
            quality = (
                avg_return * 0.45
                + median_return * 0.20
                + (win_rate - 50.0) * 0.04
                + min(profit_factor or 0.0, 3.0) * 0.50
                - abs(float(np.mean(drawdowns)) if drawdowns else 0.0) * 0.20
            )
            ranking_score = quality * confidence
        metrics.append({
            "algorithm_key": group["algorithm_key"],
            "algorithm_label": group["algorithm_label"],
            "algorithm_version": group["algorithm_version"],
            "rank": None,
            "sample_sufficient": len(returns) >= min_samples,
            "run_count": len(group["run_ids"]),
            "recommendation_count": len(items),
            "filled_count": filled_count,
            "evaluated_count": len(returns),
            "open_count": statuses.count("open"),
            "not_filled_count": statuses.count("not_filled"),
            "pending_count": statuses.count("pending"),
            "no_data_count": statuses.count("no_data"),
            "fill_rate": _round_or_none(fill_rate, 2),
            "win_rate": _round_or_none(win_rate, 2),
            "avg_return_pct": _round_or_none(avg_return, 4),
            "median_return_pct": _round_or_none(median_return, 4),
            "profit_factor": _round_or_none(profit_factor, 4),
            "avg_max_gain_pct": _round_or_none(np.mean(gains) if gains else None, 4),
            "avg_max_drawdown_pct": _round_or_none(np.mean(drawdowns) if drawdowns else None, 4),
            "open_avg_return_pct": _round_or_none(np.mean(open_returns) if open_returns else None, 4),
            "best_return_pct": _round_or_none(max(returns) if returns else None, 4),
            "worst_return_pct": _round_or_none(min(returns) if returns else None, 4),
            "ranking_score": _round_or_none(ranking_score, 4),
        })

    ranked = [item for item in metrics if item["evaluated_count"] > 0]
    ranked.sort(key=lambda item: (
        bool(item["sample_sufficient"]),
        _to_float(item.get("ranking_score"), -1e12),
        _to_float(item.get("avg_return_pct"), -1e12),
        item["evaluated_count"],
    ), reverse=True)
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    metrics.sort(key=lambda item: (
        item["rank"] is None,
        item["rank"] or 10**9,
        item["algorithm_key"],
        item["algorithm_version"],
    ))
    return metrics


def _insert_snapshot(conn: sqlite3.Connection, run_id: str, snapshot_type: str, rows: list[dict]) -> None:
    columns = [
        "algorithm_key", "algorithm_label", "algorithm_version", "rank", "sample_sufficient",
        "run_count", "recommendation_count", "filled_count", "evaluated_count", "open_count",
        "not_filled_count", "pending_count", "no_data_count", "fill_rate", "win_rate",
        "avg_return_pct", "median_return_pct", "profit_factor", "avg_max_gain_pct",
        "avg_max_drawdown_pct", "open_avg_return_pct", "best_return_pct", "worst_return_pct",
        "ranking_score",
    ]
    conn.executemany(
        f"""INSERT INTO backtest_algorithm_snapshots (
            backtest_run_id, snapshot_type, {', '.join(columns)}
        ) VALUES ({', '.join(['?'] * (len(columns) + 2))})""",
        [
            (
                run_id,
                snapshot_type,
                *[
                    int(row[column]) if column == "sample_sufficient" else row.get(column)
                    for column in columns
                ],
            )
            for row in rows
        ],
    )


def update_backtest_results(root: Path, db_path: Path, as_of_date: dt.date | None = None) -> dict:
    cfg = load_backtest_config(root)
    as_of = as_of_date or dt.date.today()
    started_at = dt.datetime.now()
    now = started_at.isoformat(timespec="microseconds")
    run_id = f"bt-{started_at.strftime('%Y%m%dT%H%M%S%f')}-{uuid.uuid4().hex[:8]}"
    config_text = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    config_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_backtest_schema(conn)
        before_metrics = algorithm_metrics(conn, cfg)
        if not (_table_exists(conn, "recommendation_runs") and _table_exists(conn, "recommendation_items")):
            raise ValueError("还没有推荐实验记录，请先生成日报、周报或月报")
        item_rows = [dict(row) for row in conn.execute("""
            SELECT i.*, r.algorithm_key, r.algorithm_label, r.algorithm_version,
                   r.report_date, r.period, r.scope
            FROM recommendation_items i
            JOIN recommendation_runs r ON r.run_id = i.run_id
            WHERE r.status = 'complete'
            ORDER BY r.created_at, i.rank
        """).fetchall()]

        history_cache: dict[tuple[str, str], pd.DataFrame] = {}
        processed = changed = newly_evaluated = newly_open = newly_not_filled = 0
        data_dates: list[dt.date] = []
        update_sql = f"""UPDATE recommendation_items SET
            {', '.join(f'{column} = ?' for column in RESULT_COLUMNS)},
            evaluated_at = ?, backtest_updated_at = ?, last_backtest_run_id = ?,
            last_backtest_changed = ?
            WHERE run_id = ? AND rank = ?
        """
        for item in item_rows:
            history_key = (str(item.get("asset_type", "stock")), str(item.get("symbol", "")))
            if history_key not in history_cache:
                history_cache[history_key] = _load_history(conn, root, *history_key)
            result = evaluate_recommendation(item, history_cache[history_key], as_of, cfg)
            result_data_date = _to_date(result.get("data_through"))
            if result_data_date is not None:
                data_dates.append(result_data_date)
            substantive_changed = any(not _same_value(item.get(column), result.get(column)) for column in RESULT_COLUMNS)
            old_status = str(item.get("outcome_status") or "pending")
            new_status = str(result.get("outcome_status") or "pending")
            if substantive_changed:
                changed += 1
            if old_status != "evaluated" and new_status == "evaluated":
                newly_evaluated += 1
            if old_status != "open" and new_status == "open":
                newly_open += 1
            if old_status != "not_filled" and new_status == "not_filled":
                newly_not_filled += 1
            evaluated_at = item.get("evaluated_at")
            if new_status == "evaluated" and (substantive_changed or not evaluated_at):
                evaluated_at = now
            elif new_status != "evaluated":
                evaluated_at = None
            conn.execute(update_sql, (
                *[result.get(column) for column in RESULT_COLUMNS],
                evaluated_at,
                now,
                run_id,
                int(substantive_changed),
                item["run_id"],
                item["rank"],
            ))
            processed += 1

        after_metrics = algorithm_metrics(conn, cfg)
        totals = {status: 0 for status in OUTCOME_LABELS}
        for row in _canonical_item_rows(conn):
            status = str(row.get("outcome_status") or "pending")
            totals[status] = totals.get(status, 0) + 1
        data_through = max(data_dates).isoformat() if data_dates else None
        conn.execute("""
            INSERT INTO backtest_runs (
                backtest_run_id, created_at, as_of_date, data_through,
                config_hash, config_snapshot, processed_items, changed_items,
                newly_evaluated, newly_open, newly_not_filled,
                evaluated_total, open_total, not_filled_total, pending_total,
                no_data_total, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            now,
            as_of.isoformat(),
            data_through,
            config_hash,
            config_text,
            processed,
            changed,
            newly_evaluated,
            newly_open,
            newly_not_filled,
            totals.get("evaluated", 0),
            totals.get("open", 0),
            totals.get("not_filled", 0),
            totals.get("pending", 0),
            totals.get("no_data", 0),
            "complete",
        ))
        _insert_snapshot(conn, run_id, "before", before_metrics)
        _insert_snapshot(conn, run_id, "after", after_metrics)
        ml_predictions_synced = sync_ml_prediction_outcomes(conn)

    return {
        "backtest_run_id": run_id,
        "created_at": now,
        "as_of_date": as_of.isoformat(),
        "data_through": data_through,
        "processed_items": processed,
        "changed_items": changed,
        "newly_evaluated": newly_evaluated,
        "newly_open": newly_open,
        "newly_not_filled": newly_not_filled,
        "ml_predictions_synced": ml_predictions_synced,
        "totals": totals,
        "ranking": after_metrics,
    }


def _snapshot_rows(conn: sqlite3.Connection, run_id: str, snapshot_type: str) -> list[dict]:
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM backtest_algorithm_snapshots
        WHERE backtest_run_id = ? AND snapshot_type = ?
        ORDER BY CASE WHEN rank IS NULL THEN 1 ELSE 0 END, rank, algorithm_key, algorithm_version
    """, (run_id, snapshot_type)).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["sample_sufficient"] = bool(item.get("sample_sufficient"))
        result.append(item)
    return result


def _decorate_item(row: dict) -> dict:
    item = dict(row)
    item["ml_used"] = bool(item.get("ml_used"))
    item["ml_calibrated"] = bool(item.get("ml_calibrated"))
    item["cycle_used"] = bool(item.get("cycle_used"))
    if not item["ml_used"]:
        item["ml_model_label"] = "规则回退"
    status = str(item.get("outcome_status") or "pending")
    item["outcome_label"] = OUTCOME_LABELS.get(status, status)
    item["exit_reason_label"] = EXIT_REASON_LABELS.get(str(item.get("exit_reason") or ""), str(item.get("exit_reason") or ""))
    item["display_return_pct"] = item.get("return_pct") if status == "evaluated" else item.get("unrealized_return_pct") if status == "open" else None
    item["last_backtest_changed"] = bool(item.get("last_backtest_changed"))
    item["period_label"] = BACKTEST_PERIOD_LABELS.get(str(item.get("period") or ""), str(item.get("period") or ""))
    item["scope_label"] = BACKTEST_SCOPE_LABELS.get(str(item.get("scope") or ""), str(item.get("scope") or ""))
    item["asset_type_label"] = BACKTEST_ASSET_LABELS.get(str(item.get("asset_type") or ""), str(item.get("asset_type") or ""))
    return item


def _analysis_empty_payload(cfg: dict, page: int, page_size: int) -> dict:
    return {
        "ok": True,
        "latest_update": None,
        "update_history": [],
        "filters": {},
        "options": {
            "periods": [{"value": key, "label": label, "count": 0} for key, label in BACKTEST_PERIOD_LABELS.items()],
            "algorithms": [],
            "assets": [{"value": key, "label": label, "count": 0} for key, label in BACKTEST_ASSET_LABELS.items()],
            "scopes": [{"value": key, "label": label, "count": 0} for key, label in BACKTEST_SCOPE_LABELS.items()],
            "outcomes": [{"value": key, "label": label, "count": 0} for key, label in OUTCOME_LABELS.items()],
            "symbols": [],
            "symbol_count": 0,
            "symbol_options_truncated": False,
        },
        "summary": {
            "recommendation_count": 0,
            "evaluated_count": 0,
            "open_count": 0,
            "pending_count": 0,
            "not_filled_count": 0,
            "no_data_count": 0,
            "fill_rate": None,
            "win_rate": None,
            "avg_return_pct": None,
            "open_avg_return_pct": None,
            "avg_max_drawdown_pct": None,
            "best_return_pct": None,
            "worst_return_pct": None,
        },
        "algorithm_comparison": [],
        "period_comparison": [],
        "asset_comparison": [],
        "trend": [],
        "distribution": [],
        "items": {"rows": [], "page": page, "page_size": page_size, "total": 0, "total_pages": 1},
        "methodology": {
            **cfg,
            "entry_rule_label": "买入窗口内目标价首次可成交；若开盘低于目标价则按开盘价成交",
            "exit_rule_label": "止损/失效位优先，预测卖出价从卖出窗口起生效，到期按收盘价退出",
            "ranking_rule_label": "筛选后的对比按真实平均净收益、胜率、成交率、样本数与回撤共同展示",
        },
        "outcome_labels": OUTCOME_LABELS,
        "exit_reason_labels": EXIT_REASON_LABELS,
    }


def _analysis_metric_row(row: dict) -> dict:
    item = dict(row)
    recommendation_count = int(item.get("recommendation_count") or 0)
    evaluated_count = int(item.get("evaluated_count") or 0)
    open_count = int(item.get("open_count") or 0)
    not_filled_count = int(item.get("not_filled_count") or 0)
    resolved_entry_count = evaluated_count + open_count + not_filled_count
    item["recommendation_count"] = recommendation_count
    item["evaluated_count"] = evaluated_count
    item["open_count"] = open_count
    item["pending_count"] = int(item.get("pending_count") or 0)
    item["not_filled_count"] = not_filled_count
    item["no_data_count"] = int(item.get("no_data_count") or 0)
    item["fill_rate"] = _round_or_none(100.0 * (evaluated_count + open_count) / resolved_entry_count, 2) if resolved_entry_count else None
    item["win_rate"] = _round_or_none(item.get("win_rate"), 2)
    for key in [
        "avg_return_pct", "open_avg_return_pct", "avg_max_drawdown_pct",
        "best_return_pct", "worst_return_pct", "avg_holding_trade_days",
    ]:
        item[key] = _round_or_none(item.get(key), 4)
    return item


def backtest_analysis_payload(
    root: Path,
    db_path: Path,
    period: str = "",
    algorithm: str = "",
    asset_type: str = "",
    scope: str = "",
    outcome_status: str = "",
    symbol: str = "",
    page: int = 1,
    page_size: int = 20,
    sort: str = "report_date_desc",
    history_limit: int = 30,
) -> dict:
    """返回可筛选、可分页的回测分析及图表聚合数据。"""
    cfg = load_backtest_config(root)
    safe_page = max(1, int(page or 1))
    safe_page_size = max(10, min(int(page_size or 20), 100))
    safe_history_limit = max(1, min(int(history_limit or 30), 100))
    period = str(period or "").strip().lower()
    algorithm = str(algorithm or "").strip()[:80]
    asset_type = str(asset_type or "").strip().lower()
    scope = str(scope or "").strip().lower()
    outcome_status = str(outcome_status or "").strip().lower()
    symbol = str(symbol or "").strip()[:80]
    sort = str(sort or "report_date_desc").strip().lower()
    if period not in BACKTEST_PERIOD_LABELS:
        period = ""
    if asset_type not in BACKTEST_ASSET_LABELS:
        asset_type = ""
    if scope not in BACKTEST_SCOPE_LABELS:
        scope = ""
    if outcome_status not in OUTCOME_LABELS:
        outcome_status = ""

    empty = _analysis_empty_payload(cfg, safe_page, safe_page_size)
    empty["filters"] = {
        "period": period,
        "algorithm": algorithm,
        "asset_type": asset_type,
        "scope": scope,
        "outcome_status": outcome_status,
        "symbol": symbol,
        "sort": sort,
    }
    if not db_path.exists():
        return empty

    canonical_cte = """
        WITH canonical_runs AS (
            SELECT * FROM (
                SELECT r.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY report_date, period, scope, algorithm_key, algorithm_version, config_hash
                           ORDER BY created_at DESC, run_id DESC
                       ) AS duplicate_rank
                FROM recommendation_runs r
                WHERE status = 'complete'
            )
            WHERE duplicate_rank = 1
        )
    """
    conditions: list[str] = []
    params: list[object] = []
    if period:
        conditions.append("r.period = ?")
        params.append(period)
    if algorithm:
        conditions.append("r.algorithm_key = ?")
        params.append(algorithm)
    if asset_type:
        conditions.append("i.asset_type = ?")
        params.append(asset_type)
    if scope:
        conditions.append("r.scope = ?")
        params.append(scope)
    if outcome_status:
        conditions.append("COALESCE(i.outcome_status, 'pending') = ?")
        params.append(outcome_status)
    if symbol:
        keyword = f"%{symbol.lower()}%"
        conditions.append("(LOWER(COALESCE(i.symbol, '')) LIKE ? OR LOWER(COALESCE(i.name, '')) LIKE ?)")
        params.extend([keyword, keyword])
    where_sql = " AND " + " AND ".join(conditions) if conditions else ""
    filtered_cte = canonical_cte + f""",
        filtered_items AS (
            SELECT i.*, r.created_at AS recommendation_created_at, r.report_date,
                   r.period, r.scope, r.algorithm_key, r.algorithm_label,
                   r.algorithm_version, r.config_hash
            FROM canonical_runs r
            JOIN recommendation_items i ON i.run_id = r.run_id
            WHERE 1 = 1 {where_sql}
        )
    """
    metric_select = """
        COUNT(*) AS recommendation_count,
        SUM(CASE WHEN outcome_status = 'evaluated' THEN 1 ELSE 0 END) AS evaluated_count,
        SUM(CASE WHEN outcome_status = 'open' THEN 1 ELSE 0 END) AS open_count,
        SUM(CASE WHEN COALESCE(outcome_status, 'pending') = 'pending' THEN 1 ELSE 0 END) AS pending_count,
        SUM(CASE WHEN outcome_status = 'not_filled' THEN 1 ELSE 0 END) AS not_filled_count,
        SUM(CASE WHEN outcome_status = 'no_data' THEN 1 ELSE 0 END) AS no_data_count,
        100.0 * AVG(CASE WHEN outcome_status = 'evaluated' THEN CASE WHEN return_pct > 0 THEN 1.0 ELSE 0.0 END END) AS win_rate,
        AVG(CASE WHEN outcome_status = 'evaluated' THEN return_pct END) AS avg_return_pct,
        AVG(CASE WHEN outcome_status = 'open' THEN unrealized_return_pct END) AS open_avg_return_pct,
        AVG(CASE WHEN outcome_status = 'evaluated' THEN max_drawdown_pct END) AS avg_max_drawdown_pct,
        MAX(CASE WHEN outcome_status = 'evaluated' THEN return_pct END) AS best_return_pct,
        MIN(CASE WHEN outcome_status = 'evaluated' THEN return_pct END) AS worst_return_pct,
        AVG(CASE WHEN outcome_status = 'evaluated' THEN holding_trade_days END) AS avg_holding_trade_days
    """

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_backtest_schema(conn)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if not {"recommendation_runs", "recommendation_items"}.issubset(tables):
            return empty

        latest_row = conn.execute(
            "SELECT * FROM backtest_runs ORDER BY created_at DESC, backtest_run_id DESC LIMIT 1"
        ).fetchone()
        latest = dict(latest_row) if latest_row else None
        update_history = [dict(row) for row in conn.execute("""
            SELECT * FROM backtest_runs
            ORDER BY created_at DESC, backtest_run_id DESC
            LIMIT ?
        """, (safe_history_limit,)).fetchall()]

        algorithm_options = [dict(row) for row in conn.execute(canonical_cte + """
            SELECT r.algorithm_key AS value,
                   MAX(r.algorithm_label) AS label,
                   MAX(r.algorithm_version) AS version,
                   COUNT(i.rank) AS count
            FROM canonical_runs r
            LEFT JOIN recommendation_items i ON i.run_id = r.run_id
            GROUP BY r.algorithm_key
            ORDER BY label, value
        """).fetchall()]
        period_counts = {str(row["value"]): int(row["count"] or 0) for row in conn.execute(canonical_cte + """
            SELECT r.period AS value, COUNT(i.rank) AS count
            FROM canonical_runs r LEFT JOIN recommendation_items i ON i.run_id = r.run_id
            GROUP BY r.period
        """).fetchall()}
        asset_counts = {str(row["value"]): int(row["count"] or 0) for row in conn.execute(canonical_cte + """
            SELECT i.asset_type AS value, COUNT(*) AS count
            FROM canonical_runs r JOIN recommendation_items i ON i.run_id = r.run_id
            GROUP BY i.asset_type
        """).fetchall()}
        scope_counts = {str(row["value"]): int(row["count"] or 0) for row in conn.execute(canonical_cte + """
            SELECT r.scope AS value, COUNT(i.rank) AS count
            FROM canonical_runs r LEFT JOIN recommendation_items i ON i.run_id = r.run_id
            GROUP BY r.scope
        """).fetchall()}
        outcome_counts = {str(row["value"] or "pending"): int(row["count"] or 0) for row in conn.execute(canonical_cte + """
            SELECT COALESCE(i.outcome_status, 'pending') AS value, COUNT(*) AS count
            FROM canonical_runs r JOIN recommendation_items i ON i.run_id = r.run_id
            GROUP BY COALESCE(i.outcome_status, 'pending')
        """).fetchall()}
        symbol_count = int(conn.execute(canonical_cte + """
            SELECT COUNT(DISTINCT i.symbol)
            FROM canonical_runs r JOIN recommendation_items i ON i.run_id = r.run_id
        """).fetchone()[0])
        symbol_options = [dict(row) for row in conn.execute(canonical_cte + """
            SELECT i.symbol AS value, MAX(COALESCE(i.name, '')) AS name,
                   MAX(COALESCE(i.asset_type, '')) AS asset_type, COUNT(*) AS count
            FROM canonical_runs r JOIN recommendation_items i ON i.run_id = r.run_id
            WHERE COALESCE(i.symbol, '') <> ''
            GROUP BY i.symbol
            ORDER BY count DESC, value
            LIMIT 1000
        """).fetchall()]

        summary_row = conn.execute(filtered_cte + f" SELECT {metric_select} FROM filtered_items", params).fetchone()
        summary = _analysis_metric_row(dict(summary_row))

        algorithm_rows = [_analysis_metric_row(dict(row)) for row in conn.execute(filtered_cte + f"""
            SELECT algorithm_key, MAX(algorithm_label) AS algorithm_label,
                   MAX(algorithm_version) AS algorithm_version, {metric_select}
            FROM filtered_items
            GROUP BY algorithm_key, algorithm_version
        """, params).fetchall()]
        algorithm_rows.sort(key=lambda row: (
            row.get("avg_return_pct") is not None,
            _to_float(row.get("avg_return_pct"), -1e12),
            row.get("evaluated_count", 0),
            row.get("recommendation_count", 0),
        ), reverse=True)
        comparison_rank = 0
        for row in algorithm_rows:
            if int(row.get("evaluated_count") or 0) > 0:
                comparison_rank += 1
                row["comparison_rank"] = comparison_rank
            else:
                row["comparison_rank"] = None

        period_rows = [_analysis_metric_row(dict(row)) for row in conn.execute(filtered_cte + f"""
            SELECT period, {metric_select}
            FROM filtered_items
            GROUP BY period
        """, params).fetchall()]
        period_order = {key: index for index, key in enumerate(BACKTEST_PERIOD_LABELS)}
        for row in period_rows:
            row["period_label"] = BACKTEST_PERIOD_LABELS.get(str(row.get("period") or ""), str(row.get("period") or ""))
        period_rows.sort(key=lambda row: period_order.get(str(row.get("period")), 99))

        asset_rows = [_analysis_metric_row(dict(row)) for row in conn.execute(filtered_cte + f"""
            SELECT asset_type, {metric_select}
            FROM filtered_items
            GROUP BY asset_type
        """, params).fetchall()]
        for row in asset_rows:
            row["asset_type_label"] = BACKTEST_ASSET_LABELS.get(str(row.get("asset_type") or ""), str(row.get("asset_type") or ""))
        asset_rows.sort(key=lambda row: list(BACKTEST_ASSET_LABELS).index(row["asset_type"]) if row.get("asset_type") in BACKTEST_ASSET_LABELS else 99)

        trend_rows = [dict(row) for row in conn.execute(filtered_cte + """
            SELECT report_date AS date, algorithm_key,
                   MAX(algorithm_label) AS algorithm_label,
                   MAX(algorithm_version) AS algorithm_version,
                   COUNT(*) AS evaluated_count,
                   AVG(return_pct) AS avg_return_pct,
                   100.0 * AVG(CASE WHEN return_pct > 0 THEN 1.0 ELSE 0.0 END) AS win_rate
            FROM filtered_items
            WHERE outcome_status = 'evaluated' AND return_pct IS NOT NULL
            GROUP BY report_date, algorithm_key, algorithm_version
            ORDER BY report_date DESC, algorithm_key
            LIMIT 500
        """, params).fetchall()]
        for row in trend_rows:
            row["evaluated_count"] = int(row.get("evaluated_count") or 0)
            row["avg_return_pct"] = _round_or_none(row.get("avg_return_pct"), 4)
            row["win_rate"] = _round_or_none(row.get("win_rate"), 2)
        trend_rows.sort(key=lambda row: (str(row.get("date") or ""), str(row.get("algorithm_key") or "")))

        distribution_row = conn.execute(filtered_cte + """
            SELECT
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct < -20 THEN 1 ELSE 0 END) AS loss_20,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= -20 AND return_pct < -10 THEN 1 ELSE 0 END) AS loss_10,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= -10 AND return_pct < -5 THEN 1 ELSE 0 END) AS loss_5,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= -5 AND return_pct < 0 THEN 1 ELSE 0 END) AS loss_0,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= 0 AND return_pct < 5 THEN 1 ELSE 0 END) AS gain_5,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= 5 AND return_pct < 10 THEN 1 ELSE 0 END) AS gain_10,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= 10 AND return_pct < 20 THEN 1 ELSE 0 END) AS gain_20,
                SUM(CASE WHEN outcome_status = 'evaluated' AND return_pct >= 20 THEN 1 ELSE 0 END) AS gain_more
            FROM filtered_items
        """, params).fetchone()
        distribution_counts = dict(distribution_row)
        distribution = [
            {"key": "loss_20", "label": "低于 -20%", "count": int(distribution_counts.get("loss_20") or 0)},
            {"key": "loss_10", "label": "-20% ~ -10%", "count": int(distribution_counts.get("loss_10") or 0)},
            {"key": "loss_5", "label": "-10% ~ -5%", "count": int(distribution_counts.get("loss_5") or 0)},
            {"key": "loss_0", "label": "-5% ~ 0%", "count": int(distribution_counts.get("loss_0") or 0)},
            {"key": "gain_5", "label": "0% ~ 5%", "count": int(distribution_counts.get("gain_5") or 0)},
            {"key": "gain_10", "label": "5% ~ 10%", "count": int(distribution_counts.get("gain_10") or 0)},
            {"key": "gain_20", "label": "10% ~ 20%", "count": int(distribution_counts.get("gain_20") or 0)},
            {"key": "gain_more", "label": "高于 20%", "count": int(distribution_counts.get("gain_more") or 0)},
        ]

        total = int(conn.execute(filtered_cte + " SELECT COUNT(*) FROM filtered_items", params).fetchone()[0])
        total_pages = max(1, math.ceil(total / safe_page_size))
        safe_page = min(safe_page, total_pages)
        offset = (safe_page - 1) * safe_page_size
        order_sql = {
            "report_date_desc": "report_date DESC, recommendation_created_at DESC, rank ASC",
            "return_desc": "CASE WHEN outcome_status = 'evaluated' THEN return_pct WHEN outcome_status = 'open' THEN unrealized_return_pct END DESC, report_date DESC, rank ASC",
            "return_asc": "CASE WHEN outcome_status = 'evaluated' THEN return_pct WHEN outcome_status = 'open' THEN unrealized_return_pct END ASC, report_date DESC, rank ASC",
            "symbol_asc": "symbol ASC, report_date DESC, rank ASC",
            "exit_date_desc": "COALESCE(exit_date, mark_date, report_date) DESC, recommendation_created_at DESC, rank ASC",
        }.get(sort, "report_date DESC, recommendation_created_at DESC, rank ASC")
        item_rows = [_decorate_item(dict(row)) for row in conn.execute(filtered_cte + f"""
            SELECT * FROM filtered_items
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
        """, [*params, safe_page_size, offset]).fetchall()]

    return {
        "ok": True,
        "latest_update": latest,
        "update_history": update_history,
        "filters": {
            "period": period,
            "algorithm": algorithm,
            "asset_type": asset_type,
            "scope": scope,
            "outcome_status": outcome_status,
            "symbol": symbol,
            "sort": sort,
        },
        "options": {
            "periods": [{"value": key, "label": label, "count": period_counts.get(key, 0)} for key, label in BACKTEST_PERIOD_LABELS.items()],
            "algorithms": algorithm_options,
            "assets": [{"value": key, "label": label, "count": asset_counts.get(key, 0)} for key, label in BACKTEST_ASSET_LABELS.items()],
            "scopes": [{"value": key, "label": label, "count": scope_counts.get(key, 0)} for key, label in BACKTEST_SCOPE_LABELS.items()],
            "outcomes": [{"value": key, "label": label, "count": outcome_counts.get(key, 0)} for key, label in OUTCOME_LABELS.items()],
            "symbols": symbol_options,
            "symbol_count": symbol_count,
            "symbol_options_truncated": symbol_count > len(symbol_options),
        },
        "summary": summary,
        "algorithm_comparison": algorithm_rows,
        "period_comparison": period_rows,
        "asset_comparison": asset_rows,
        "trend": trend_rows,
        "distribution": distribution,
        "items": {
            "rows": item_rows,
            "page": safe_page,
            "page_size": safe_page_size,
            "total": total,
            "total_pages": total_pages,
        },
        "methodology": {
            **cfg,
            "entry_rule_label": "买入窗口内目标价首次可成交；若开盘低于目标价则按开盘价成交",
            "exit_rule_label": "止损/失效位优先，预测卖出价从卖出窗口起生效，到期按收盘价退出",
            "ranking_rule_label": "筛选后的对比按真实平均净收益、胜率、成交率、样本数与回撤共同展示",
        },
        "outcome_labels": OUTCOME_LABELS,
        "exit_reason_labels": EXIT_REASON_LABELS,
    }


def backtest_dashboard_payload(root: Path, db_path: Path, item_limit: int = 100, history_limit: int = 20) -> dict:
    cfg = load_backtest_config(root)
    safe_item_limit = max(1, min(int(item_limit), 500))
    safe_history_limit = max(1, min(int(history_limit), 100))
    if not db_path.exists():
        return {
            "ok": True,
            "latest_update": None,
            "ranking": [],
            "update_history": [],
            "current_items": [],
            "historical_items": [],
            "totals": {},
            "methodology": cfg,
        }
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_backtest_schema(conn)
        live_ranking = algorithm_metrics(conn, cfg)
        latest_row = conn.execute("SELECT * FROM backtest_runs ORDER BY created_at DESC, backtest_run_id DESC LIMIT 1").fetchone()
        latest = dict(latest_row) if latest_row else None
        previous_lookup = {}
        if latest:
            previous_lookup = {
                (row["algorithm_key"], row["algorithm_version"]): row
                for row in _snapshot_rows(conn, latest["backtest_run_id"], "before")
            }
        for row in live_ranking:
            previous = previous_lookup.get((row["algorithm_key"], row["algorithm_version"]))
            row["previous_rank"] = previous.get("rank") if previous else None
            row["rank_change"] = (
                int(previous["rank"]) - int(row["rank"])
                if previous and previous.get("rank") is not None and row.get("rank") is not None
                else None
            )
            row["evaluated_change"] = row["evaluated_count"] - int(previous.get("evaluated_count") or 0) if previous else row["evaluated_count"]
            row["avg_return_change_pct"] = _round_or_none(
                _to_float(row.get("avg_return_pct"), 0.0) - _to_float(previous.get("avg_return_pct"), 0.0),
                4,
            ) if previous and (row.get("avg_return_pct") is not None or previous.get("avg_return_pct") is not None) else None
            row["win_rate_change"] = _round_or_none(
                _to_float(row.get("win_rate"), 0.0) - _to_float(previous.get("win_rate"), 0.0),
                2,
            ) if previous and (row.get("win_rate") is not None or previous.get("win_rate") is not None) else None

        update_history = [dict(row) for row in conn.execute("""
            SELECT * FROM backtest_runs
            ORDER BY created_at DESC, backtest_run_id DESC
            LIMIT ?
        """, (safe_history_limit,)).fetchall()]
        totals = {status: 0 for status in OUTCOME_LABELS}
        for row in _canonical_item_rows(conn):
            status = str(row.get("outcome_status") or "pending")
            totals[status] = totals.get(status, 0) + 1

        current_items: list[dict] = []
        if latest and _table_exists(conn, "recommendation_items"):
            current_items = [_decorate_item(dict(row)) for row in conn.execute("""
                SELECT i.*, r.created_at AS recommendation_created_at, r.report_date,
                       r.period, r.scope, r.algorithm_key, r.algorithm_label, r.algorithm_version
                FROM recommendation_items i
                JOIN recommendation_runs r ON r.run_id = i.run_id
                WHERE i.last_backtest_run_id = ?
                ORDER BY i.last_backtest_changed DESC,
                         CASE i.outcome_status
                           WHEN 'evaluated' THEN 1 WHEN 'open' THEN 2
                           WHEN 'not_filled' THEN 3 WHEN 'no_data' THEN 4 ELSE 5 END,
                         r.created_at DESC, i.rank
                LIMIT ?
            """, (latest["backtest_run_id"], safe_item_limit)).fetchall()]

        historical_items: list[dict] = []
        if _table_exists(conn, "recommendation_items"):
            historical_items = [_decorate_item(dict(row)) for row in conn.execute("""
                WITH canonical_runs AS (
                    SELECT * FROM (
                        SELECT r.*,
                               ROW_NUMBER() OVER (
                                   PARTITION BY report_date, period, scope, algorithm_key, algorithm_version, config_hash
                                   ORDER BY created_at DESC, run_id DESC
                               ) AS duplicate_rank
                        FROM recommendation_runs r
                        WHERE status = 'complete'
                    )
                    WHERE duplicate_rank = 1
                )
                SELECT i.*, r.created_at AS recommendation_created_at, r.report_date,
                       r.period, r.scope, r.algorithm_key, r.algorithm_label, r.algorithm_version
                FROM canonical_runs r
                JOIN recommendation_items i ON i.run_id = r.run_id
                WHERE i.outcome_status = 'evaluated'
                ORDER BY i.exit_date DESC, i.evaluated_at DESC, r.created_at DESC, i.rank
                LIMIT ?
            """, (safe_item_limit,)).fetchall()]

    return {
        "ok": True,
        "latest_update": latest,
        "ranking": live_ranking,
        "update_history": update_history,
        "current_items": current_items,
        "historical_items": historical_items,
        "totals": totals,
        "methodology": {
            **cfg,
            "entry_rule_label": "买入窗口内目标价首次可成交；若开盘低于目标价则按开盘价成交",
            "exit_rule_label": "止损/失效位优先，预测卖出价从卖出窗口起生效，到期按收盘价退出",
            "ranking_rule_label": "综合平均净收益、中位收益、胜率、盈亏因子、最大回撤及有效样本数",
        },
        "outcome_labels": OUTCOME_LABELS,
        "exit_reason_labels": EXIT_REASON_LABELS,
        "item_limit": safe_item_limit,
        "history_limit": safe_history_limit,
    }
