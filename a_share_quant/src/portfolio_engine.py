"""将日报、周报和月报的单标的信号合并为可验证的执行组合。

本模块只使用已入库的真实报告和历史行情。没有日报执行点、止损位或
跨周期确认时，会输出“等待/不交易”，不会为了凑数生成仓位。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.concentrated_fusion import ALGORITHM_KEY as CONCENTRATED_FUSION_ALGORITHM_KEY
from src.concentrated_fusion import merged_config as concentrated_fusion_config
from src.portfolio_validation import register_portfolio_trades


PERIOD_LABELS = {"daily": "日报", "weekly": "周报", "monthly": "月报"}
PERIOD_ORDER = ("daily", "weekly", "monthly")
ASSET_LABELS = {"stock": "个股", "etf": "ETF"}

DEFAULT_PORTFOLIO_RISK = {
    "portfolio_risk_per_trade_pct": 0.006,
    "portfolio_max_industry_pct": 0.25,
    "portfolio_correlation_threshold": 0.75,
    "portfolio_max_correlated_group_pct": 0.25,
    "portfolio_min_confirming_periods": 2,
    "portfolio_position_tolerance_pct": 0.02,
    "portfolio_min_position_pct": 0.01,
    "portfolio_optimizer_risk_aversion": 0.15,
    "portfolio_optimizer_uncertainty_penalty": 0.15,
    "portfolio_optimizer_correlation_penalty": 1.50,
    "portfolio_estimated_round_trip_cost_pct": 0.15,
    "max_stock_position_pct": 0.12,
    "max_etf_position_pct": 0.30,
    "max_single_stock_position_pct": 0.15,
}


def _float(value: Any, default: float | None = None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _date(value: Any) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _normalize_symbol(value: Any) -> str:
    text = str(value or "").strip().upper().replace("_", ".")
    if "." in text:
        code, market = text.split(".", 1)
        if code.isdigit() and len(code) <= 6 and market in {"SH", "SZ", "BJ"}:
            return f"{code.zfill(6)}.{market}"
        return text
    digits = "".join(char for char in text if char.isdigit())
    if len(digits) != 6:
        return text
    if digits.startswith(("4", "8")):
        market = "BJ"
    elif digits.startswith(("5", "6", "9")):
        market = "SH"
    else:
        market = "SZ"
    return f"{digits}.{market}"


def ensure_portfolio_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS portfolio_holdings (
            symbol TEXT PRIMARY KEY,
            name TEXT,
            asset_type TEXT NOT NULL,
            current_weight_pct REAL NOT NULL,
            average_cost REAL,
            quantity REAL,
            industry TEXT,
            note TEXT,
            entry_date TEXT,
            high_water_price REAL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS executable_portfolio_runs (
            decision_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            as_of_date TEXT NOT NULL,
            scope TEXT NOT NULL,
            algorithm_key TEXT NOT NULL,
            algorithm_label TEXT,
            conclusion TEXT NOT NULL,
            target_total_weight_pct REAL NOT NULL,
            source_run_ids TEXT NOT NULL,
            risk_config TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS executable_portfolio_items (
            decision_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            name TEXT,
            asset_type TEXT,
            industry TEXT,
            decision_type TEXT NOT NULL,
            target_weight_pct REAL,
            current_weight_pct REAL,
            action TEXT,
            entry_price REAL,
            stop_loss REAL,
            predicted_sell_price REAL,
            consensus_count INTEGER,
            max_correlation REAL,
            reason TEXT,
            PRIMARY KEY (decision_id, symbol, decision_type),
            FOREIGN KEY (decision_id) REFERENCES executable_portfolio_runs(decision_id)
        );
        CREATE TABLE IF NOT EXISTS portfolio_manual_selections (
            as_of_date TEXT NOT NULL,
            scope TEXT NOT NULL,
            algorithm_key TEXT NOT NULL,
            symbol TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (as_of_date, scope, algorithm_key, symbol)
        );
        CREATE INDEX IF NOT EXISTS idx_executable_portfolio_date
            ON executable_portfolio_runs(as_of_date, scope, algorithm_key);
        CREATE INDEX IF NOT EXISTS idx_portfolio_manual_selection_lookup
            ON portfolio_manual_selections(as_of_date, scope, algorithm_key, enabled);
    """)
    holding_columns = {row[1] for row in conn.execute("PRAGMA table_info(portfolio_holdings)")}
    for column, sql_type in {
        "entry_date": "TEXT",
        "high_water_price": "REAL",
    }.items():
        if column not in holding_columns:
            conn.execute(f"ALTER TABLE portfolio_holdings ADD COLUMN {column} {sql_type}")
    history_tables = {
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('stock_hist', 'etf_hist')"
        )
    }
    for table in history_tables:
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{table}_symbol_trade_date "
            f"ON {table}(symbol, trade_date)"
        )


def list_portfolio_holdings(db_path: Path) -> list[dict]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_schema(conn)
        return [dict(row) for row in conn.execute(
            "SELECT * FROM portfolio_holdings ORDER BY current_weight_pct DESC, symbol"
        ).fetchall()]


def upsert_portfolio_holding(db_path: Path, payload: dict) -> dict:
    symbol = _normalize_symbol(payload.get("symbol"))
    if not symbol or len(symbol) > 20:
        raise ValueError("请输入有效的股票或 ETF 代码")
    asset_type = str(payload.get("asset_type") or "stock").strip().lower()
    if asset_type not in ASSET_LABELS:
        raise ValueError("标的类型只支持个股或 ETF")
    weight = _float(payload.get("current_weight_pct"))
    if weight is None or weight < 0 or weight > 1:
        raise ValueError("当前仓位必须在 0% 到 100% 之间")
    average_cost = _float(payload.get("average_cost"))
    quantity = _float(payload.get("quantity"))
    supplied_entry_date = str(payload.get("entry_date") or "").strip()
    entry_date = _date(supplied_entry_date) if supplied_entry_date else None
    if supplied_entry_date and entry_date is None:
        raise ValueError("买入日期格式应为 YYYY-MM-DD")
    supplied_high_water = _float(payload.get("high_water_price"))
    if supplied_high_water is not None and supplied_high_water <= 0:
        raise ValueError("持仓最高价必须大于 0")
    now = dt.datetime.now().isoformat(timespec="seconds")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_schema(conn)
        existing_row = conn.execute(
            "SELECT * FROM portfolio_holdings WHERE symbol = ?", (symbol,)
        ).fetchone()
        existing = dict(existing_row) if existing_row else {}

    resolved_entry_date = (
        entry_date.isoformat()
        if entry_date is not None
        else str(existing.get("entry_date") or existing.get("updated_at") or now)[:10]
    )
    high_water_candidates = [
        value for value in [
            _float(existing.get("high_water_price")),
            supplied_high_water,
            average_cost,
        ] if value is not None and value > 0
    ]
    record = {
        "symbol": symbol,
        "name": str(payload.get("name") or "").strip()[:80],
        "asset_type": asset_type,
        "current_weight_pct": weight,
        "average_cost": average_cost if average_cost and average_cost > 0 else None,
        "quantity": quantity if quantity and quantity > 0 else None,
        "industry": str(payload.get("industry") or "").strip()[:80],
        "note": str(payload.get("note") or "").strip()[:500],
        "entry_date": resolved_entry_date,
        "high_water_price": max(high_water_candidates) if high_water_candidates else None,
        "updated_at": now,
    }
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_schema(conn)
        conn.execute("""
            INSERT INTO portfolio_holdings (
                symbol, name, asset_type, current_weight_pct, average_cost,
                quantity, industry, note, entry_date, high_water_price, updated_at
            ) VALUES (:symbol, :name, :asset_type, :current_weight_pct, :average_cost,
                      :quantity, :industry, :note, :entry_date, :high_water_price, :updated_at)
            ON CONFLICT(symbol) DO UPDATE SET
                name=excluded.name, asset_type=excluded.asset_type,
                current_weight_pct=excluded.current_weight_pct,
                average_cost=excluded.average_cost, quantity=excluded.quantity,
                industry=excluded.industry, note=excluded.note,
                entry_date=excluded.entry_date,
                high_water_price=excluded.high_water_price,
                updated_at=excluded.updated_at
        """, record)
    return record


def delete_portfolio_holding(db_path: Path, symbol: str) -> bool:
    safe_symbol = _normalize_symbol(symbol)
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_schema(conn)
        cursor = conn.execute("DELETE FROM portfolio_holdings WHERE symbol = ?", (safe_symbol,))
        return cursor.rowcount > 0


def set_portfolio_manual_selection(db_path: Path, payload: dict) -> dict:
    as_of = _date(payload.get("as_of_date"))
    if as_of is None:
        raise ValueError("人工选择缺少有效的组合日期")
    scope = str(payload.get("scope") or "all").strip().lower()
    if scope not in {"all", "sh", "cyb", "kcb"}:
        raise ValueError("人工选择的市场范围无效")
    algorithm = str(payload.get("algorithm") or payload.get("algorithm_key") or "").strip()
    if algorithm != "multi_timeframe_rotation":
        raise ValueError("人工选择买入目前只用于多周期质量趋势轮动算法")
    symbol = _normalize_symbol(payload.get("symbol"))
    if not symbol or len(symbol) > 20:
        raise ValueError("人工选择缺少有效的股票代码")
    raw_enabled = payload.get("enabled", True)
    enabled = raw_enabled if isinstance(raw_enabled, bool) else str(raw_enabled).strip().lower() not in {
        "", "0", "false", "no", "off", "否",
    }
    now = dt.datetime.now().isoformat(timespec="seconds")
    record = {
        "as_of_date": as_of.isoformat(),
        "scope": scope,
        "algorithm_key": algorithm,
        "symbol": symbol,
        "enabled": int(enabled),
        "created_at": now,
        "updated_at": now,
    }
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_schema(conn)
        conn.execute("""
            INSERT INTO portfolio_manual_selections (
                as_of_date, scope, algorithm_key, symbol, enabled, created_at, updated_at
            ) VALUES (:as_of_date, :scope, :algorithm_key, :symbol, :enabled, :created_at, :updated_at)
            ON CONFLICT(as_of_date, scope, algorithm_key, symbol) DO UPDATE SET
                enabled=excluded.enabled,
                updated_at=excluded.updated_at
        """, record)
        saved = conn.execute("""
            SELECT * FROM portfolio_manual_selections
            WHERE as_of_date = ? AND scope = ? AND algorithm_key = ? AND symbol = ?
        """, (record["as_of_date"], scope, algorithm, symbol)).fetchone()
    return dict(saved)


def _manual_selection_symbols(
    conn: sqlite3.Connection,
    as_of_date: dt.date,
    scope: str,
    algorithm: str,
) -> set[str]:
    return {
        str(row[0]) for row in conn.execute("""
            SELECT symbol FROM portfolio_manual_selections
            WHERE as_of_date = ? AND scope = ? AND algorithm_key = ? AND enabled = 1
        """, (as_of_date.isoformat(), scope, algorithm)).fetchall()
    }


def _load_risk_config(root: Path) -> dict:
    try:
        supplied = yaml.safe_load((root / "configs" / "risk.yaml").read_text(encoding="utf-8")) or {}
    except Exception:
        supplied = {}
    cfg = {**DEFAULT_PORTFOLIO_RISK, **(supplied if isinstance(supplied, dict) else {})}
    for key, default in DEFAULT_PORTFOLIO_RISK.items():
        cfg[key] = _float(cfg.get(key), default)
    cfg["portfolio_min_confirming_periods"] = max(
        1, min(3, int(_float(cfg.get("portfolio_min_confirming_periods"), 2) or 2))
    )
    return cfg


def _instrument_meta(root: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    paths = [("stock", root / "lists" / "stocks.csv"), ("etf", root / "lists" / "etfs.csv")]
    for asset_type, path in paths:
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path, dtype={"code": str})
        except Exception:
            continue
        for row in frame.to_dict("records"):
            symbol = _normalize_symbol(str(row.get("code") or "").zfill(6))
            if not symbol:
                continue
            if asset_type == "stock":
                industry = str(row.get("industry") or row.get("category") or "").strip()
            else:
                industry = str(row.get("category") or row.get("type") or row.get("tracking") or "ETF").strip()
            result[symbol] = {
                "name": str(row.get("name") or "").strip(),
                "asset_type": asset_type,
                "industry": industry or ("ETF" if asset_type == "etf" else "未分类"),
            }
    return result


def _history_returns(conn: sqlite3.Connection, root: Path, asset_type: str, symbol: str) -> pd.Series:
    table = "etf_hist" if asset_type == "etf" else "stock_hist"
    frame = pd.DataFrame()
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    if exists:
        try:
            frame = pd.read_sql_query(
                f"SELECT trade_date, close FROM {table} WHERE symbol = ? ORDER BY trade_date DESC LIMIT 90",
                conn,
                params=(symbol,),
            )
        except Exception:
            frame = pd.DataFrame()
    if frame.empty:
        path = root / "data" / "cache" / table / f"{symbol.replace('.', '_')}.csv"
        if path.exists():
            try:
                frame = pd.read_csv(path, usecols=lambda col: col in {"trade_date", "close"}).tail(90)
            except Exception:
                frame = pd.DataFrame()
    if frame.empty:
        return pd.Series(dtype=float)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna().drop_duplicates("trade_date", keep="last").sort_values("trade_date").tail(61)
    return frame.set_index("trade_date")["close"].pct_change().dropna().rename(symbol)


def _latest_close(conn: sqlite3.Connection, root: Path, asset_type: str, symbol: str) -> float | None:
    table = "etf_hist" if asset_type == "etf" else "stock_hist"
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    if exists:
        try:
            row = conn.execute(
                f"SELECT close FROM {table} WHERE symbol = ? ORDER BY trade_date DESC LIMIT 1", (symbol,)
            ).fetchone()
            if row:
                return _float(row[0])
        except Exception:
            pass
    path = root / "data" / "cache" / table / f"{symbol.replace('.', '_')}.csv"
    if path.exists():
        try:
            frame = pd.read_csv(path, usecols=lambda col: col == "close")
            if not frame.empty:
                return _float(frame.iloc[-1]["close"])
        except Exception:
            pass
    return None


def _is_negative_signal(item: dict) -> bool:
    signal = str(item.get("signal_type") or "").lower()
    cycle_signal = str(item.get("cycle_signal") or "").lower()
    strategy = str(item.get("strategy_name") or "").lower()
    trade_action = str(item.get("trade_action") or "").lower()
    return (
        trade_action in {"reduce", "sell"}
        or cycle_signal == "top"
        or "top_risk" in signal
        or strategy.endswith("_top")
    )


def _protective_price(item: dict) -> float | None:
    entry = _float(item.get("entry_price"))
    if not entry or entry <= 0:
        return None
    levels = [
        level for level in (_float(item.get("stop_loss")), _float(item.get("invalid_price")))
        if level and 0 < level < entry
    ]
    return max(levels) if levels else None


def _latest_runs_and_items(conn: sqlite3.Connection, scope: str, algorithm: str) -> tuple[dict, dict]:
    runs: dict[str, dict] = {}
    items: dict[str, list[dict]] = {}
    for period in PERIOD_ORDER:
        row = conn.execute("""
            SELECT * FROM recommendation_runs
            WHERE period = ? AND scope = ? AND algorithm_key = ? AND status = 'complete'
            ORDER BY created_at DESC, run_id DESC LIMIT 1
        """, (period, scope, algorithm)).fetchone()
        if row is None:
            continue
        run = dict(row)
        runs[period] = run
        item_rows = conn.execute(
            "SELECT * FROM recommendation_items WHERE run_id = ? ORDER BY rank", (run["run_id"],)
        ).fetchall()
        session = _report_session(run.get("created_at"))
        items[period] = [
            {**dict(item), "report_session": session, "report_created_at": run.get("created_at")}
            for item in item_rows
        ]
    return runs, items


def _period_summary(runs: dict) -> list[dict]:
    result = []
    for period in PERIOD_ORDER:
        run = runs.get(period)
        result.append({
            "period": period,
            "period_label": PERIOD_LABELS[period],
            "available": bool(run),
            "run_id": str((run or {}).get("run_id") or ""),
            "report_date": str((run or {}).get("report_date") or ""),
            "market_regime": str((run or {}).get("market_regime") or ""),
            "market_position_pct": _float((run or {}).get("market_position")),
            "market_reason": str((run or {}).get("market_reason") or ""),
            "recommendation_count": int((run or {}).get("recommendation_count") or 0),
        })
    return result


def _report_session(value: Any) -> str:
    """标记历史报告来源；旧午报记录仅用于兼容既有数据。"""
    try:
        clock = dt.datetime.fromisoformat(str(value or "").replace("Z", "+00:00")).time()
    except (TypeError, ValueError):
        return "未知来源"
    minutes = clock.hour * 60 + clock.minute
    if 12 * 60 <= minutes < 15 * 60 + 40:
        return "午报"
    if minutes >= 15 * 60 + 40:
        return "晚报"
    return "未知来源"


def _aggregate_signals(items_by_period: dict, meta: dict, as_of: dt.date, min_confirmations: int) -> list[dict]:
    grouped: dict[str, dict[str, dict]] = {}
    for period, rows in items_by_period.items():
        for row in rows:
            symbol = _normalize_symbol(row.get("symbol"))
            if not symbol:
                continue
            existing = grouped.setdefault(symbol, {}).get(period)
            score = _float(row.get("algorithm_score"), _float(row.get("base_score"), 0.0)) or 0.0
            existing_score = _float((existing or {}).get("algorithm_score"), -1e9) or -1e9
            if existing is None or score > existing_score:
                grouped[symbol][period] = row

    results = []
    for symbol, period_items in grouped.items():
        sample = period_items.get("daily") or period_items.get("weekly") or period_items.get("monthly") or {}
        info = meta.get(symbol, {})
        directions = {}
        positive_periods = []
        negative_periods = []
        for period in PERIOD_ORDER:
            item = period_items.get(period)
            if not item:
                directions[period] = "none"
            elif _is_negative_signal(item):
                directions[period] = "negative"
                negative_periods.append(period)
            else:
                directions[period] = "positive"
                positive_periods.append(period)

        daily = period_items.get("daily")
        valid_until = _date((daily or {}).get("valid_until"))
        daily_expired = bool(valid_until and as_of > valid_until)
        status = "等待"
        reason = ""
        if directions["monthly"] == "negative":
            status, reason = "否决", "月报出现顶部/退出风险，中期方向否决新仓。"
        elif negative_periods and positive_periods:
            status, reason = "冲突等待", "日、周、月周期方向冲突，不执行新仓。"
        elif directions["daily"] == "negative":
            status, reason = "否决", "日报是顶部/退出信号，当日不买入。"
        elif directions["daily"] != "positive":
            status, reason = "等待", "没有日报买入触发；周报和月报只用于定方向。"
        elif daily_expired:
            status, reason = "失效等待", f"日报信号已于 {valid_until} 失效，等待新触发。"
        elif len(positive_periods) < min_confirmations:
            status, reason = "等待", f"只有 {len(positive_periods)} 个周期确认，未达到 {min_confirmations} 个周期的执行门槛。"
        else:
            status = "候选可执行"
            if len(positive_periods) == 3:
                reason = "月报定方向、周报确认主线、日报给出执行点，三周期一致。"
            else:
                labels = "、".join(PERIOD_LABELS[p] for p in positive_periods)
                reason = f"{labels}同向，已达到执行门槛。"

        score_values = [
            _float(item.get("algorithm_score"), _float(item.get("base_score"), 0.0)) or 0.0
            for item in period_items.values()
        ]
        ml_expected_values = [
            value for value in (_float(item.get("ml_expected_return_pct")) for item in period_items.values())
            if value is not None
        ]
        ml_uncertainty_values = [
            value for value in (_float(item.get("ml_uncertainty_pct")) for item in period_items.values())
            if value is not None
        ]
        ml_confidence_values = [
            value for value in (_float(item.get("ml_confidence")) for item in period_items.values())
            if value is not None
        ]
        cross_sectional_values = [
            value for value in (_float(item.get("ml_cross_sectional_percentile")) for item in period_items.values())
            if value is not None
        ]
        results.append({
            "symbol": symbol,
            "name": str(sample.get("name") or info.get("name") or ""),
            "asset_type": str(sample.get("asset_type") or info.get("asset_type") or "stock"),
            "asset_type_label": ASSET_LABELS.get(str(sample.get("asset_type") or info.get("asset_type") or "stock"), "未分类"),
            "industry": str(info.get("industry") or ("ETF" if sample.get("asset_type") == "etf" else "未分类")),
            "period_directions": directions,
            "positive_periods": positive_periods,
            "negative_periods": negative_periods,
            "consensus_count": len(positive_periods),
            "average_score": round(sum(score_values) / max(1, len(score_values)), 2),
            "recommendation_score": round(
                max(1.0, min(100.0, sum(score_values) / max(1, len(score_values))))
            ),
            "arbitration_status": status,
            "execution_threshold_met": status == "候选可执行",
            "arbitration_reason": reason,
            "entry_price": _float((daily or sample).get("entry_price")),
            "stop_loss": _protective_price(daily or sample),
            "invalid_price": _float((daily or sample).get("invalid_price")),
            "predicted_sell_price": _float((daily or sample).get("predicted_sell_price")),
            "max_position_pct": _float((daily or sample).get("max_position_pct")),
            "reward_risk_ratio": _float((daily or sample).get("reward_risk_ratio")),
            "ml_expected_return_pct": (
                sum(ml_expected_values) / len(ml_expected_values) if ml_expected_values else None
            ),
            "ml_uncertainty_pct": (
                sum(ml_uncertainty_values) / len(ml_uncertainty_values) if ml_uncertainty_values else None
            ),
            "ml_confidence": (
                sum(ml_confidence_values) / len(ml_confidence_values) if ml_confidence_values else None
            ),
            "ml_cross_sectional_percentile": (
                max(cross_sectional_values) if cross_sectional_values else None
            ),
            "ml_meta_label_available": any(bool(item.get("ml_meta_label_available")) for item in period_items.values()),
            "ml_meta_trade_probability": _float((daily or sample).get("ml_meta_trade_probability")),
            "buy_start": str((daily or sample).get("buy_start") or ""),
            "buy_end": str((daily or sample).get("buy_end") or ""),
            "sell_start": str((daily or sample).get("sell_start") or ""),
            "sell_end": str((daily or sample).get("sell_end") or ""),
            "valid_until": str((daily or sample).get("valid_until") or ""),
            "period_run_ids": {period: str(item.get("run_id") or "") for period, item in period_items.items()},
            "period_report_sessions": {
                period: str(item.get("report_session") or "未知来源")
                for period, item in period_items.items()
            },
        })
    return sorted(results, key=lambda row: (row["consensus_count"], row["average_score"], row["symbol"]), reverse=True)


def _correlation(left: pd.Series, right: pd.Series) -> float | None:
    joined = pd.concat([left, right], axis=1, join="inner").dropna().tail(60)
    if len(joined) < 20:
        return None
    value = _float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
    return round(value, 4) if value is not None else None


def _total_position_cap(runs: dict) -> tuple[float, str]:
    positions = []
    for period in PERIOD_ORDER:
        value = _float((runs.get(period) or {}).get("market_position"))
        if value is not None:
            positions.append((period, max(0.0, min(1.0, value))))
    if not positions:
        return 0.0, "报告没有建议总仓位，不新建组合。"
    cap = min(value for _, value in positions)
    limiting = [PERIOD_LABELS[period] for period, value in positions if abs(value - cap) < 1e-9]
    return cap, f"取日/周/月建议仓位中的保守上限，当前由{'、'.join(limiting)}限制。"


def _allocate_candidates(
    conn: sqlite3.Connection,
    root: Path,
    signals: list[dict],
    cfg: dict,
    total_cap: float,
    zero_cap_stock_override: bool = False,
    zero_total_cap_stock_only: bool = False,
    manual_symbols: set[str] | None = None,
) -> tuple[list[dict], list[str]]:
    candidates = [row for row in signals if row["arbitration_status"] == "候选可执行"]
    if zero_total_cap_stock_only:
        candidates = [row for row in candidates if row.get("asset_type") == "stock"]
    manual_symbols = manual_symbols or set()
    for row in candidates:
        row["manual_selection_enabled"] = row["symbol"] in manual_symbols
    returns = {
        row["symbol"]: _history_returns(conn, root, row["asset_type"], row["symbol"])
        for row in candidates
    }
    risk_aversion = float(cfg["portfolio_optimizer_risk_aversion"])
    uncertainty_penalty = float(cfg["portfolio_optimizer_uncertainty_penalty"])
    correlation_penalty = float(cfg["portfolio_optimizer_correlation_penalty"])
    estimated_cost = float(cfg["portfolio_estimated_round_trip_cost_pct"])
    for row in candidates:
        history = returns[row["symbol"]]
        volatility = float(history.std() * math.sqrt(20) * 100) if len(history) >= 20 else None
        expected = _float(row.get("ml_expected_return_pct"))
        if expected is None:
            entry = _float(row.get("entry_price"))
            sell = _float(row.get("predicted_sell_price"))
            expected = ((sell / entry) - 1) * 100 if entry and sell and entry > 0 else 0.0
        uncertainty = _float(row.get("ml_uncertainty_pct"), 0.0) or 0.0
        utility = expected - risk_aversion * (volatility or 0.0) - uncertainty_penalty * uncertainty - estimated_cost
        row["optimizer_expected_return_pct"] = round(expected, 4)
        row["optimizer_volatility_pct"] = round(volatility, 4) if volatility is not None else None
        row["optimizer_cost_pct"] = round(estimated_cost, 4)
        row["optimizer_base_utility_score"] = round(utility, 4)
    candidates.sort(
        key=lambda row: (
            bool(row.get("manual_selection_enabled")),
            row["optimizer_base_utility_score"],
            _float(row.get("ml_cross_sectional_percentile"), 0.0) or 0.0,
            row["average_score"],
        ),
        reverse=True,
    )
    selected: list[dict] = []
    rejected_reasons: list[str] = []
    industry_weight: dict[str, float] = {}
    total_weight = 0.0
    for row in candidates:
        entry = _float(row.get("entry_price"))
        stop = _float(row.get("stop_loss"))
        if not entry or not stop or not (0 < stop < entry):
            row["arbitration_status"] = "风险不可验证"
            prefix = " 人工选择仍需通过核心风控；" if row.get("manual_selection_enabled") else " "
            row["arbitration_reason"] += f"{prefix}缺少有效买入价或保护止损位。"
            rejected_reasons.append(f"{row['symbol']}：缺少可验证止损")
            continue
        stop_risk = (entry - stop) / entry
        if stop_risk <= 0:
            continue
        risk_weight = float(cfg["portfolio_risk_per_trade_pct"]) / stop_risk
        asset_cap = float(cfg["max_etf_position_pct"] if row["asset_type"] == "etf" else cfg["max_stock_position_pct"])
        if row["asset_type"] == "stock":
            asset_cap = min(asset_cap, float(cfg["max_single_stock_position_pct"]))
        reported_cap = _float(row.get("max_position_pct"), asset_cap)
        # 多周期市场仓位为 0 时，信号层会把单票目标缩放为 0；这里仅对
        # 已通过全部信号裁决的个股解除这个市场缩放，恢复原有风控上限。
        if reported_cap is None or (
            row.get("asset_type") == "stock"
            and reported_cap <= 0
            and (zero_cap_stock_override or row.get("manual_selection_enabled"))
        ):
            reported_cap = asset_cap
        target = min(risk_weight, asset_cap, reported_cap)
        industry_key = row["industry"] if row["industry"] not in {"", "未分类"} else f"未分类:{row['symbol']}"
        industry_remaining = float(cfg["portfolio_max_industry_pct"]) - industry_weight.get(industry_key, 0.0)
        total_remaining = total_cap - total_weight
        target = min(target, industry_remaining, total_remaining)

        correlations = []
        for existing in selected:
            corr = _correlation(returns[row["symbol"]], returns[existing["symbol"]])
            if corr is not None:
                correlations.append((existing, corr))
        max_corr = max((corr for _, corr in correlations), default=None)
        positive_correlation = max(0.0, max_corr or 0.0)
        optimizer_utility = float(row["optimizer_base_utility_score"]) - correlation_penalty * positive_correlation
        correlated_weight = sum(
            existing["target_weight_pct"]
            for existing, corr in correlations
            if corr >= float(cfg["portfolio_correlation_threshold"])
        )
        if max_corr is not None and max_corr >= float(cfg["portfolio_correlation_threshold"]):
            target = min(target, float(cfg["portfolio_max_correlated_group_pct"]) - correlated_weight)

        if target + 1e-9 < float(cfg["portfolio_min_position_pct"]):
            reasons = []
            if total_remaining < float(cfg["portfolio_min_position_pct"]):
                reasons.append("总仓位已满")
            if industry_remaining < float(cfg["portfolio_min_position_pct"]):
                reasons.append("行业集中度已满")
            if max_corr is not None and max_corr >= float(cfg["portfolio_correlation_threshold"]):
                reasons.append("与已选标的高相关")
            reason = "、".join(reasons) or "风险预算不足"
            row["arbitration_status"] = "风控剔除"
            manual_note = "人工选择仍受组合风控约束；" if row.get("manual_selection_enabled") else ""
            row["arbitration_reason"] += f" {manual_note}组合风控剔除：{reason}。"
            rejected_reasons.append(f"{row['symbol']}：{reason}")
            continue

        selected_row = {
            **row,
            "stop_risk_pct": round(stop_risk, 6),
            "risk_budget_pct": round(target * stop_risk, 6),
            "target_weight_pct": round(max(0.0, target), 6),
            "max_correlation": max_corr,
            "optimizer_expected_return_pct": row["optimizer_expected_return_pct"],
            "optimizer_volatility_pct": row["optimizer_volatility_pct"],
            "optimizer_cost_pct": row["optimizer_cost_pct"],
            "optimizer_utility_score": round(optimizer_utility, 4),
            "correlation_data_available": bool(correlations),
            "selection_reason": (
                ("人工确认买入；" if row.get("manual_selection_enabled") else "")
                + f"{row['arbitration_reason']} 按单笔亏损预算 {float(cfg['portfolio_risk_per_trade_pct']):.2%} "
                f"与止损距离 {stop_risk:.2%} 计算目标仓位；组合效用 {optimizer_utility:.2f}，"
                f"已计入预期收益、波动、不确定性、相关性和约 {estimated_cost:.2f}% 往返成本。"
            ),
            "selection_source": (
                row.get("period_report_sessions", {}).get("daily")
                or next(iter(row.get("period_report_sessions", {}).values()), "未知来源")
            ),
            "recommendation_score": round(
                max(1.0, min(100.0, _float(row.get("recommendation_score"), row.get("average_score", 0.0)) or 1.0)),
                2,
            ),
            "recommendation_rating": min(
                5,
                max(1, int((max(1.0, min(100.0, _float(row.get("recommendation_score"), row.get("average_score", 0.0)) or 1.0)) - 50.0) // 10.0) + 1),
            ),
        }
        selected.append(selected_row)
        total_weight += target
        industry_weight[industry_key] = industry_weight.get(industry_key, 0.0) + target
        row["arbitration_status"] = "纳入组合"
        row["target_weight_pct"] = selected_row["target_weight_pct"]
        row["max_correlation"] = max_corr
    return selected, rejected_reasons


def _allocate_concentrated_candidates(
    conn: sqlite3.Connection,
    root: Path,
    signals: list[dict],
    total_cap: float,
) -> tuple[list[dict], list[str]]:
    """尊重单吊报告已完成的仓位裁决，但重新验证止损、行业和相关性。"""
    try:
        strategy = yaml.safe_load((root / "configs" / "strategy.yaml").read_text(encoding="utf-8")) or {}
    except Exception:
        strategy = {}
    config = concentrated_fusion_config(strategy.get("concentrated_fusion", {}))
    candidates = [
        row for row in signals
        if row.get("arbitration_status") == "候选可执行" and row.get("asset_type") == "stock"
    ]
    candidates.sort(key=lambda row: (row.get("consensus_count", 0), row.get("average_score", 0.0)), reverse=True)
    maximum_holdings = min(2, max(1, int(config.get("maximum_holdings", 2))))
    returns = {
        row["symbol"]: _history_returns(conn, root, "stock", row["symbol"])
        for row in candidates
    }
    selected: list[dict] = []
    rejected: list[str] = []
    remaining = max(0.0, min(1.0, float(total_cap)))
    for row in candidates:
        if len(selected) >= maximum_holdings:
            break
        entry = _float(row.get("entry_price"))
        stop = _float(row.get("stop_loss"))
        if not entry or not stop or not 0 < stop < entry:
            row["arbitration_status"] = "风险不可验证"
            row["arbitration_reason"] += " 单吊不允许没有保护止损的持仓。"
            rejected.append(f"{row['symbol']}：缺少可验证止损")
            continue
        industry = str(row.get("industry") or "未分类")
        if any(str(item.get("industry") or "未分类") == industry for item in selected):
            row["arbitration_status"] = "风控剔除"
            row["arbitration_reason"] += " 已有同行业单吊持仓。"
            rejected.append(f"{row['symbol']}：与第一只股同行业")
            continue
        correlations = [
            _correlation(returns[row["symbol"]], returns[item["symbol"]])
            for item in selected
        ]
        correlations = [value for value in correlations if value is not None]
        max_corr = max(correlations, default=None)
        if selected and (max_corr is None or max_corr > float(config.get("maximum_pair_correlation", 0.70))):
            row["arbitration_status"] = "风控剔除"
            row["arbitration_reason"] += " 双股相关性数据不足或超过上限。"
            rejected.append(f"{row['symbol']}：双股相关性未通过")
            continue
        reported = _float(row.get("max_position_pct"), 0.0) or 0.0
        target = min(max(0.0, reported), remaining)
        if target < 0.01:
            rejected.append(f"{row['symbol']}：当前总仓上限不足")
            continue
        stop_risk = (entry - stop) / entry
        selected_row = {
            **row,
            "stop_risk_pct": round(stop_risk, 6),
            "risk_budget_pct": round(target * stop_risk, 6),
            "target_weight_pct": round(target, 6),
            "max_correlation": max_corr,
            "optimizer_expected_return_pct": None,
            "optimizer_volatility_pct": None,
            "optimizer_cost_pct": None,
            "optimizer_utility_score": row.get("average_score"),
            "correlation_data_available": bool(correlations),
            "selection_reason": (
                f"{row.get('arbitration_reason', '')} 按单吊报告的集中仓位 {target:.0%} 执行；"
                f"止损距离 {stop_risk:.2%}，对总资金的计划损失约 {target * stop_risk:.2%}。"
            ),
            "selection_source": (
                row.get("period_report_sessions", {}).get("daily")
                or next(iter(row.get("period_report_sessions", {}).values()), "未知来源")
            ),
            "recommendation_score": round(max(1.0, min(100.0, float(row.get("average_score", 0.0)))), 2),
            "recommendation_rating": min(5, max(1, int((float(row.get("average_score", 0.0)) - 50.0) // 10.0) + 1)),
        }
        selected.append(selected_row)
        row["arbitration_status"] = "纳入组合"
        row["target_weight_pct"] = selected_row["target_weight_pct"]
        row["max_correlation"] = max_corr
        remaining -= target
        if remaining < 0.01:
            break
    return selected, rejected


def _holding_actions(
    conn: sqlite3.Connection,
    root: Path,
    holdings: list[dict],
    signals: list[dict],
    selected: list[dict],
    cfg: dict,
) -> list[dict]:
    signal_map = {row["symbol"]: row for row in signals}
    selected_map = {row["symbol"]: row for row in selected}
    tolerance = float(cfg["portfolio_position_tolerance_pct"])
    actions = []
    for holding in holdings:
        symbol = _normalize_symbol(holding.get("symbol"))
        current = _float(holding.get("current_weight_pct"), 0.0) or 0.0
        signal = signal_map.get(symbol)
        target_item = selected_map.get(symbol)
        latest = _latest_close(conn, root, str(holding.get("asset_type") or "stock"), symbol)
        stop = _float((signal or {}).get("stop_loss"))
        explicit_negative = bool((signal or {}).get("negative_periods"))
        if explicit_negative or (latest and stop and latest <= stop):
            target, action = 0.0, "卖出"
            reason = "出现顶部/退出信号。" if explicit_negative else "最新价已跌破保护止损位。"
        elif target_item:
            target = float(target_item["target_weight_pct"])
            if target > current + tolerance:
                action, reason = "加仓", "标的已纳入今日组合，目标仓位高于当前仓位。"
            elif current > target + tolerance:
                action, reason = "减仓", "当前仓位高于组合风控后的目标仓位。"
            else:
                action, reason = "持有", "当前仓位与风控目标的差异在容差内。"
        elif signal and signal["arbitration_status"] in {"冲突等待", "失效等待", "风控剔除"}:
            target, action = max(0.0, current * 0.5), "减仓"
            reason = f"{signal['arbitration_reason']} 当前持仓降低一半风险暴露。"
        else:
            target, action = current, "持有"
            reason = "暂无明确的卖出证据，不追加新仓；等待下一次三周期裁决。"
        actions.append({
            **holding,
            "symbol": symbol,
            "current_weight_pct": current,
            "target_weight_pct": round(target, 6),
            "action": action,
            "action_reason": reason,
            "latest_price": latest,
            "stop_loss": stop,
        })
    return actions


def _persist_decision(conn: sqlite3.Connection, payload: dict, cfg: dict) -> str:
    identity = {
        "as_of_date": payload["as_of_date"],
        "scope": payload["scope"],
        "algorithm_key": payload["algorithm_key"],
        "source_run_ids": payload["source_run_ids"],
        "holdings": [
            (row["symbol"], row.get("updated_at"), row.get("current_weight_pct"))
            for row in payload["holdings"]
        ],
        "manual_selection_symbols": payload.get("manual_selection_symbols", []),
        "risk": cfg,
    }
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    decision_id = f"portfolio_{payload['as_of_date'].replace('-', '')}_{digest}"
    conn.execute("""
        INSERT OR REPLACE INTO executable_portfolio_runs (
            decision_id, created_at, as_of_date, scope, algorithm_key, algorithm_label,
            conclusion, target_total_weight_pct, source_run_ids, risk_config
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        decision_id, dt.datetime.now().isoformat(timespec="seconds"), payload["as_of_date"],
        payload["scope"], payload["algorithm_key"], payload["algorithm_label"],
        payload["conclusion"], payload["target_total_weight_pct"],
        json.dumps(payload["source_run_ids"], ensure_ascii=False, sort_keys=True),
        json.dumps(cfg, ensure_ascii=False, sort_keys=True),
    ))
    conn.execute("DELETE FROM executable_portfolio_items WHERE decision_id = ?", (decision_id,))
    rows = []
    for item in payload["selected_items"]:
        rows.append((
            decision_id, item["symbol"], item.get("name"), item.get("asset_type"), item.get("industry"),
            "selected", item.get("target_weight_pct"), 0.0, "买入/配置", item.get("entry_price"),
            item.get("stop_loss"), item.get("predicted_sell_price"), item.get("consensus_count"),
            item.get("max_correlation"), item.get("selection_reason"),
        ))
    for item in payload["holding_actions"]:
        rows.append((
            decision_id, item["symbol"], item.get("name"), item.get("asset_type"), item.get("industry"),
            "holding", item.get("target_weight_pct"), item.get("current_weight_pct"), item.get("action"),
            item.get("average_cost"), item.get("stop_loss"), None, None, None, item.get("action_reason"),
        ))
    conn.executemany("""
        INSERT INTO executable_portfolio_items (
            decision_id, symbol, name, asset_type, industry, decision_type,
            target_weight_pct, current_weight_pct, action, entry_price, stop_loss,
            predicted_sell_price, consensus_count, max_correlation, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    register_portfolio_trades(conn, payload, decision_id)
    return decision_id


def build_executable_portfolio(
    root: Path,
    db_path: Path,
    scope: str,
    algorithm: str,
    as_of_date: dt.date | None = None,
) -> dict:
    as_of = as_of_date or dt.date.today()
    cfg = _load_risk_config(root)
    meta = _instrument_meta(root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_schema(conn)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        holdings = [dict(row) for row in conn.execute(
            "SELECT * FROM portfolio_holdings ORDER BY current_weight_pct DESC, symbol"
        ).fetchall()]
        if not {"recommendation_runs", "recommendation_items"}.issubset(tables):
            return {
                "ok": True, "as_of_date": as_of.isoformat(), "scope": scope,
                "algorithm_key": algorithm, "algorithm_label": algorithm,
                "conclusion": "不交易", "conclusion_reason": "还没有可用的日/周/月报推荐记录。",
                "target_total_weight_pct": 0.0, "total_position_cap_pct": 0.0,
                "selected_items": [], "all_signals": [], "holdings": holdings,
                "holding_actions": [], "source_reports": [], "source_run_ids": {},
                "risk_controls": cfg, "decision_id": "", "zero_cap_stock_override": False,
                "zero_total_cap_stock_override": False, "manual_selection_symbols": [],
            }
        runs, items_by_period = _latest_runs_and_items(conn, scope, algorithm)
        algorithm_label = next((str(run.get("algorithm_label") or "") for run in runs.values()), algorithm)
        signals = _aggregate_signals(
            items_by_period, meta, as_of, int(cfg["portfolio_min_confirming_periods"])
        )
        requested_manual_symbols = _manual_selection_symbols(conn, as_of, scope, algorithm)
        eligible_manual_symbols = {
            row["symbol"] for row in signals
            if row.get("execution_threshold_met")
            and row.get("asset_type") == "stock"
            and row["symbol"] in requested_manual_symbols
        }
        for row in signals:
            row["manual_selection_eligible"] = bool(
                algorithm == "multi_timeframe_rotation"
                and row.get("asset_type") == "stock"
                and row.get("execution_threshold_met")
            )
            row["manual_selection_enabled"] = row["symbol"] in eligible_manual_symbols
        total_cap, cap_reason = _total_position_cap(runs)
        zero_total_cap_stock_override = algorithm == "multi_timeframe_rotation" and total_cap <= 0 and any(
            row.get("execution_threshold_met") and row.get("asset_type") == "stock"
            for row in signals
        )
        zero_signal_cap_stock_override = algorithm == "multi_timeframe_rotation" and any(
            row.get("execution_threshold_met")
            and row.get("asset_type") == "stock"
            and (_float(row.get("max_position_pct"), 0.0) or 0.0) <= 0
            for row in signals
        )
        zero_cap_stock_override = zero_total_cap_stock_override or zero_signal_cap_stock_override
        # 多周期策略的防守仓位可能让组合总仓位仍大于 0，但把个股信号仓位缩放为 0。
        # 只要全部信号裁决已经达到执行门槛，就恢复原有单票、风险预算、行业和相关性约束。
        # 仅当组合总仓位本身也为 0 时，才只处理股票候选并把组合分配上限临时恢复到 100%。
        allocation_cap = 1.0 if zero_total_cap_stock_override else total_cap
        if algorithm == CONCENTRATED_FUSION_ALGORITHM_KEY:
            selected, rejected = _allocate_concentrated_candidates(
                conn, root, signals, allocation_cap,
            )
        else:
            selected, rejected = _allocate_candidates(
                conn, root, signals, cfg, allocation_cap,
                zero_cap_stock_override=zero_cap_stock_override,
                zero_total_cap_stock_only=zero_total_cap_stock_override,
                manual_symbols=eligible_manual_symbols,
            )
        holding_actions = _holding_actions(conn, root, holdings, signals, selected, cfg)
        target_total = round(sum(float(row["target_weight_pct"]) for row in selected), 6)
        if selected:
            conclusion = "执行组合"
            conclusion_reason = f"有 {len(selected)} 只标的通过三周期裁决和组合风控。{cap_reason}"
        elif any(row["action"] in {"减仓", "卖出"} for row in holding_actions):
            conclusion = "仅处理持仓"
            conclusion_reason = "没有新的合格买入组合，但现有持仓触发了减仓或卖出裁决。"
        else:
            conclusion = "不交易"
            wait_count = sum(row["arbitration_status"] != "纳入组合" for row in signals)
            conclusion_reason = f"当前没有同时通过日/周/月裁决与风控约束的新仓（{wait_count} 条信号等待或被否决）。"
        source_run_ids = {period: str(run.get("run_id") or "") for period, run in runs.items()}
        payload = {
            "ok": True,
            "as_of_date": as_of.isoformat(),
            "scope": scope,
            "algorithm_key": algorithm,
            "algorithm_label": algorithm_label,
            "conclusion": conclusion,
            "conclusion_reason": conclusion_reason,
            "total_position_cap_pct": round(total_cap, 6),
            "total_position_cap_reason": cap_reason,
            "zero_cap_stock_override": zero_cap_stock_override,
            "zero_total_cap_stock_override": zero_total_cap_stock_override,
            "target_total_weight_pct": target_total,
            "cash_weight_pct": round(max(0.0, 1.0 - target_total), 6),
            "selected_items": selected,
            "all_signals": signals,
            "holdings": holdings,
            "holding_actions": holding_actions,
            "holdings_recorded": bool(holdings),
            "source_reports": _period_summary(runs),
            "source_run_ids": source_run_ids,
            "risk_controls": cfg,
            "rejected_reasons": rejected,
            "manual_selection_symbols": sorted(eligible_manual_symbols),
        }
        payload["decision_id"] = _persist_decision(conn, payload, cfg)
        return payload
