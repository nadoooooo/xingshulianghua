"""“今日可执行组合”的模拟成交与真实行情验证闭环。

每个被组合风控选中的标的只生成一笔模拟委托；后续使用本地真实
日线判断成交、止盈、止损和到期退出。统计层只在完成交易达到 100 笔后
给出初步评估，达到 300 笔后才标记为正式评估。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.business_dates import latest_common_market_date
from src.backtest_engine import (
    EXIT_REASON_LABELS,
    _load_history,
    _net_return,
    evaluate_recommendation,
    load_backtest_config,
)


BENCHMARKS = {
    "hs300": {"label": "沪深300", "symbol": "510300.SH", "asset_type": "etf", "note": "510300ETF代理"},
    "csi500": {"label": "中证500", "symbol": "510500.SH", "asset_type": "etf", "note": "510500ETF代理"},
    "csi1000": {"label": "中证1000", "symbol": "512100.SH", "asset_type": "etf", "note": "512100ETF代理"},
}

STATUS_LABELS = {
    "pending": "计划买入",
    "open": "持仓中",
    "evaluated": "已卖出",
    "not_filled": "未买入",
    "no_data": "缺少行情",
}

STATUS_PRIORITY = {
    "evaluated": 5,
    "open": 4,
    "pending": 3,
    "not_filled": 2,
    "no_data": 1,
}


def _float(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _date(value: Any) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}")')}
    except sqlite3.Error:
        return set()


def _column_expr(columns: set[str], names: tuple[str, ...], alias: str) -> str:
    available = [f'"{name}"' for name in names if name in columns]
    if not available:
        return f'NULL AS "{alias}"'
    expression = available[0] if len(available) == 1 else f"COALESCE({', '.join(available)})"
    return f'{expression} AS "{alias}"'


def _trade_cycle_key(values: dict) -> str:
    identity = "|".join(str(values.get(key) or "") for key in (
        "algorithm_key", "scope", "symbol", "buy_start", "buy_end", "sell_start", "sell_end",
    ))
    return "cycle_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def _archive_duplicate_trade_cycles(conn: sqlite3.Connection) -> None:
    """保留历史行，但每个算法、标的和目标交易周期只暴露一笔交易。"""
    cursor = conn.execute(
        "SELECT * FROM portfolio_simulated_trades WHERE COALESCE(is_superseded, 0) = 0"
    )
    columns = [str(item[0]) for item in cursor.description]
    rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    for row in rows:
        calculated = str(row.get("cycle_key") or _trade_cycle_key(row))
        row["_cycle_key_changed"] = row.get("cycle_key") != calculated
        row["cycle_key"] = calculated

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row["cycle_key"]), []).append(row)
    archived_ids: set[str] = set()
    for group in groups.values():
        if len(group) < 2:
            continue
        keep = max(group, key=lambda row: (
            STATUS_PRIORITY.get(str(row.get("status") or ""), 0),
            sum(row.get(key) is not None for key in (
                "actual_entry_date", "actual_entry_price", "actual_exit_date", "actual_exit_price",
                "mark_date", "mark_price", "net_return_pct",
            )),
            str(row.get("updated_at") or row.get("created_at") or ""),
            str(row.get("trade_id") or ""),
        ))
        for row in group:
            if row["trade_id"] == keep["trade_id"]:
                continue
            conn.execute("""
                UPDATE portfolio_simulated_trades
                SET is_superseded = 1, superseded_by_trade_id = ?
                WHERE trade_id = ?
            """, (keep["trade_id"], row["trade_id"]))
            archived_ids.add(str(row["trade_id"]))

    active_groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        if str(row["trade_id"]) in archived_ids or row.get("status") not in {"pending", "open"}:
            continue
        key = (str(row.get("algorithm_key") or ""), str(row.get("scope") or ""), str(row.get("symbol") or ""))
        active_groups.setdefault(key, []).append(row)
    for group in active_groups.values():
        ordered = sorted(group, key=lambda row: (
            str(row.get("buy_start") or row.get("recommendation_date") or ""),
            str(row.get("sell_end") or row.get("valid_until") or row.get("buy_end") or ""),
        ))
        clusters: list[list[dict]] = []
        cluster_end = ""
        for row in ordered:
            start = str(row.get("buy_start") or row.get("recommendation_date") or "")
            end = str(row.get("sell_end") or row.get("valid_until") or row.get("buy_end") or start)
            if not clusters or (cluster_end and start > cluster_end):
                clusters.append([row])
                cluster_end = end
            else:
                clusters[-1].append(row)
                cluster_end = max(cluster_end, end)
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            keep = min(cluster, key=lambda row: (
                0 if row.get("status") == "open" else 1,
                0 if row.get("actual_entry_date") else 1,
                str(row.get("actual_entry_date") or row.get("buy_start") or "9999-12-31"),
                str(row.get("created_at") or ""),
                str(row.get("trade_id") or ""),
            ))
            for row in cluster:
                if row["trade_id"] == keep["trade_id"]:
                    continue
                conn.execute("""
                    UPDATE portfolio_simulated_trades
                    SET is_superseded = 1, superseded_by_trade_id = ?
                    WHERE trade_id = ?
                """, (keep["trade_id"], row["trade_id"]))
                archived_ids.add(str(row["trade_id"]))

    completed_groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        if str(row["trade_id"]) in archived_ids or row.get("status") != "evaluated":
            continue
        if not row.get("actual_entry_date") or not row.get("actual_exit_date"):
            continue
        key = (str(row.get("algorithm_key") or ""), str(row.get("scope") or ""), str(row.get("symbol") or ""))
        completed_groups.setdefault(key, []).append(row)
    for group in completed_groups.values():
        ordered = sorted(group, key=lambda row: (
            str(row.get("actual_entry_date") or ""), str(row.get("actual_exit_date") or ""),
        ))
        clusters: list[list[dict]] = []
        cluster_end = ""
        for row in ordered:
            start = str(row["actual_entry_date"])
            end = str(row["actual_exit_date"])
            if not clusters or (cluster_end and start > cluster_end):
                clusters.append([row])
                cluster_end = end
            else:
                clusters[-1].append(row)
                cluster_end = max(cluster_end, end)
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            keep = min(cluster, key=lambda row: (
                str(row.get("actual_entry_date") or ""), str(row.get("created_at") or ""),
            ))
            for row in cluster:
                if row["trade_id"] == keep["trade_id"]:
                    continue
                conn.execute("""
                    UPDATE portfolio_simulated_trades
                    SET is_superseded = 1, superseded_by_trade_id = ?
                    WHERE trade_id = ?
                """, (keep["trade_id"], row["trade_id"]))
                archived_ids.add(str(row["trade_id"]))
    for row in rows:
        if not row.get("_cycle_key_changed"):
            continue
        conn.execute(
            "UPDATE portfolio_simulated_trades SET cycle_key = ? WHERE trade_id = ?",
            (row["cycle_key"], row["trade_id"]),
        )


def ensure_portfolio_validation_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS portfolio_simulated_trades (
            trade_id TEXT PRIMARY KEY,
            decision_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            recommendation_date TEXT NOT NULL,
            scope TEXT NOT NULL,
            algorithm_key TEXT NOT NULL,
            algorithm_label TEXT,
            symbol TEXT NOT NULL,
            name TEXT,
            asset_type TEXT NOT NULL,
            industry TEXT,
            target_weight_pct REAL NOT NULL,
            recommended_entry_price REAL,
            stop_loss REAL,
            invalid_price REAL,
            predicted_sell_price REAL,
            buy_start TEXT,
            buy_end TEXT,
            sell_start TEXT,
            sell_end TEXT,
            valid_until TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            actual_entry_date TEXT,
            actual_entry_price REAL,
            unfilled_reason TEXT,
            actual_exit_date TEXT,
            actual_exit_price REAL,
            exit_reason TEXT,
            gross_return_pct REAL,
            transaction_cost_pct REAL,
            net_return_pct REAL,
            mark_date TEXT,
            mark_price REAL,
            unrealized_return_pct REAL,
            max_gain_pct REAL,
            max_drawdown_pct REAL,
            holding_trade_days INTEGER,
            data_through TEXT,
            recommendation_score REAL,
            recommendation_rating INTEGER,
            benchmark_hs300_pct REAL,
            benchmark_csi500_pct REAL,
            benchmark_csi1000_pct REAL,
            updated_at TEXT,
            cycle_key TEXT,
            selection_source TEXT,
            is_superseded INTEGER NOT NULL DEFAULT 0,
            superseded_by_trade_id TEXT,
            FOREIGN KEY (decision_id) REFERENCES executable_portfolio_runs(decision_id)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_portfolio_trade_decision_symbol
            ON portfolio_simulated_trades(decision_id, symbol);
        CREATE INDEX IF NOT EXISTS idx_portfolio_trade_analysis
            ON portfolio_simulated_trades(algorithm_key, scope, status, actual_exit_date);
        CREATE TABLE IF NOT EXISTS portfolio_validation_updates (
            update_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            as_of_date TEXT NOT NULL,
            processed_trades INTEGER NOT NULL,
            changed_trades INTEGER NOT NULL,
            newly_completed INTEGER NOT NULL,
            data_through TEXT,
            status TEXT NOT NULL
        );
    """)
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(portfolio_simulated_trades)")}
    migrations = {
        "cycle_key": "TEXT",
        "selection_source": "TEXT",
        "recommendation_score": "REAL",
        "recommendation_rating": "INTEGER",
        "is_superseded": "INTEGER NOT NULL DEFAULT 0",
        "superseded_by_trade_id": "TEXT",
    }
    for column, declaration in migrations.items():
        if column not in columns:
            conn.execute(f"ALTER TABLE portfolio_simulated_trades ADD COLUMN {column} {declaration}")
    # 老模拟交易沿用其生成组合时的裁决分数；旧组合明细未固化分数时，
    # 再回溯当期推荐记录，避免页面长期显示为空。
    tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if {"executable_portfolio_runs", "recommendation_items"}.issubset(tables):
        conn.execute("""
            UPDATE portfolio_simulated_trades
            SET recommendation_score = COALESCE(
                recommendation_score,
                (
                    SELECT MAX(COALESCE(ri.algorithm_score, ri.base_score))
                    FROM executable_portfolio_runs epr
                    JOIN recommendation_items ri
                      ON ri.run_id IN (
                          json_extract(epr.source_run_ids, '$.daily'),
                          json_extract(epr.source_run_ids, '$.weekly'),
                          json_extract(epr.source_run_ids, '$.monthly')
                      )
                    WHERE epr.decision_id = portfolio_simulated_trades.decision_id
                      AND ri.symbol = portfolio_simulated_trades.symbol
                )
            )
            WHERE recommendation_score IS NULL
        """)
    if {"executable_portfolio_runs", "recommendation_runs"}.issubset(tables):
        conn.execute("""
            UPDATE portfolio_simulated_trades
            SET selection_source = COALESCE(
                (
                    SELECT CASE
                        WHEN time(rr.created_at) >= '12:00:00' AND time(rr.created_at) < '15:40:00' THEN '午报'
                        WHEN time(rr.created_at) >= '15:40:00' THEN '晚报'
                        ELSE '未知来源'
                    END
                    FROM executable_portfolio_runs epr
                    JOIN recommendation_runs rr
                      ON rr.run_id = json_extract(epr.source_run_ids, '$.daily')
                    WHERE epr.decision_id = portfolio_simulated_trades.decision_id
                    LIMIT 1
                ),
                '未知来源'
            )
            WHERE selection_source IS NULL OR selection_source = '' OR selection_source = '未知来源'
        """)
    if "system_task_runs" in tables:
        conn.execute("""
            UPDATE portfolio_simulated_trades
            SET selection_source = COALESCE(
                (
                    SELECT CASE
                        WHEN time(str.started_at) >= '12:00:00' AND time(str.started_at) < '15:40:00' THEN '午报'
                        WHEN time(str.started_at) >= '15:40:00' THEN '晚报'
                        ELSE '未知来源'
                    END
                    FROM system_task_runs str
                    WHERE str.label IN ('一键生成所有报告', '生成日报')
                      AND str.status = 'complete'
                      AND date(str.started_at) = portfolio_simulated_trades.recommendation_date
                    ORDER BY str.started_at DESC
                    LIMIT 1
                ),
                '未知来源'
            )
            WHERE selection_source IS NULL OR selection_source = '' OR selection_source = '未知来源'
        """)
    conn.execute("""
        UPDATE portfolio_simulated_trades
        SET recommendation_score = MIN(100.0, MAX(1.0, recommendation_score))
        WHERE recommendation_score IS NOT NULL
    """)
    conn.execute("""
        UPDATE portfolio_simulated_trades
        SET recommendation_rating = MIN(5, MAX(1, CAST((recommendation_score - 50.0) / 10.0 AS INTEGER) + 1))
        WHERE recommendation_score IS NOT NULL
    """)
    _archive_duplicate_trade_cycles(conn)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_portfolio_trade_active_cycle
        ON portfolio_simulated_trades(cycle_key)
        WHERE is_superseded = 0 AND cycle_key IS NOT NULL
    """)


def register_portfolio_trades(conn: sqlite3.Connection, payload: dict, decision_id: str) -> int:
    """把当日组合入选标的固化为模拟委托；重复刷新不会重复建仓。"""
    ensure_portfolio_validation_schema(conn)
    now = dt.datetime.now().isoformat(timespec="seconds")
    inserted = 0
    for item in payload.get("selected_items", []):
        cycle_values = {
            "algorithm_key": payload.get("algorithm_key"),
            "scope": payload.get("scope"),
            "symbol": item.get("symbol"),
            "buy_start": item.get("buy_start"),
            "buy_end": item.get("buy_end"),
            "sell_start": item.get("sell_start"),
            "sell_end": item.get("sell_end"),
        }
        cycle_key = _trade_cycle_key(cycle_values)
        existing = conn.execute("""
            SELECT trade_id FROM portfolio_simulated_trades
            WHERE cycle_key = ? AND COALESCE(is_superseded, 0) = 0
            LIMIT 1
        """, (cycle_key,)).fetchone()
        if existing:
            continue

        cycle_start = str(item.get("buy_start") or payload.get("as_of_date") or "")
        cycle_end = str(item.get("sell_end") or item.get("valid_until") or item.get("buy_end") or cycle_start)
        overlapping = conn.execute("""
            SELECT trade_id FROM portfolio_simulated_trades
            WHERE algorithm_key = ? AND scope = ? AND symbol = ?
              AND status IN ('pending', 'open') AND COALESCE(is_superseded, 0) = 0
              AND COALESCE(buy_start, recommendation_date) <= ?
              AND COALESCE(sell_end, valid_until, buy_end, recommendation_date) >= ?
            ORDER BY created_at DESC LIMIT 1
        """, (
            payload.get("algorithm_key"), payload.get("scope"), item.get("symbol"),
            cycle_end, cycle_start,
        )).fetchone()
        if overlapping:
            continue

        trade_id = "sim_" + hashlib.sha256(cycle_key.encode("utf-8")).hexdigest()[:20]
        cursor = conn.execute("""
            INSERT OR IGNORE INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type, industry,
                target_weight_pct, recommended_entry_price, stop_loss, invalid_price,
                predicted_sell_price, buy_start, buy_end, sell_start, sell_end,
                valid_until, status, updated_at, cycle_key, selection_source,
                recommendation_score, recommendation_rating
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
        """, (
            trade_id, decision_id, now, payload.get("as_of_date"), payload.get("scope"),
            payload.get("algorithm_key"), payload.get("algorithm_label"), item.get("symbol"),
            item.get("name"), item.get("asset_type") or "stock", item.get("industry"),
            item.get("target_weight_pct") or 0.0, item.get("entry_price"), item.get("stop_loss"),
            item.get("invalid_price"), item.get("predicted_sell_price"), item.get("buy_start"),
            item.get("buy_end"), item.get("sell_start"), item.get("sell_end"),
            item.get("valid_until"), now, cycle_key, item.get("selection_source") or "未知来源",
            item.get("recommendation_score"), item.get("recommendation_rating"),
        ))
        inserted += max(0, cursor.rowcount)
    return inserted


def _benchmark_return(
    history: pd.DataFrame,
    entry_date: dt.date | None,
    exit_date: dt.date | None,
    cfg: dict,
) -> float | None:
    if history.empty or entry_date is None or exit_date is None:
        return None
    usable = history[(history["trade_date"] >= entry_date) & (history["trade_date"] <= exit_date)]
    if usable.empty:
        return None
    first = usable.iloc[0]
    last = usable.iloc[-1]
    entry = _float(first.get("close"))
    exit_price = _float(last.get("close"))
    if not entry or not exit_price or entry <= 0 or exit_price <= 0:
        return None
    return round(float(_net_return(entry, exit_price, "etf", cfg)[2]), 4)


def _trade_evaluation_row(trade: dict) -> dict:
    return {
        "asset_type": trade.get("asset_type"),
        "entry_price": trade.get("recommended_entry_price"),
        "stop_loss": trade.get("stop_loss"),
        "invalid_price": trade.get("invalid_price"),
        "predicted_sell_price": trade.get("predicted_sell_price"),
        "buy_start": trade.get("buy_start"),
        "buy_end": trade.get("buy_end"),
        "sell_start": trade.get("sell_start"),
        "sell_end": trade.get("sell_end"),
    }


def _spot_bar(
    conn: sqlite3.Connection,
    root: Path,
    asset_type: str,
    symbol: str,
    as_of_date: dt.date,
) -> pd.DataFrame:
    """把当日实时行情转换为临时日K，仅在本地日线尚未落地当天数据时使用。"""
    asset = str(asset_type or "stock").lower()
    code = str(symbol or "").split(".")[0].zfill(6)
    table = "etf_spot" if asset == "etf" else "stock_spot"
    columns = _table_columns(conn, table)
    try:
        if asset == "etf":
            row = conn.execute(
                """
                SELECT "数据日期" AS quote_date, "更新时间" AS updated_at,
                       "开盘价" AS open_price, "最高价" AS high_price,
                       "最低价" AS low_price, "最新价" AS close_price,
                       "昨收" AS previous_close, "涨跌幅" AS change_pct
                FROM etf_spot
                WHERE printf('%06d', CAST("代码" AS INTEGER)) = ?
                LIMIT 1
                """,
                (code,),
            ).fetchone()
        else:
            select_fields = ", ".join((
                _column_expr(columns, ("最新价", "zxj"), "close_price"),
                _column_expr(columns, ("涨跌幅", "zdf"), "change_pct"),
                _column_expr(columns, ("开盘价",), "open_price"),
                _column_expr(columns, ("最高价",), "high_price"),
                _column_expr(columns, ("最低价",), "low_price"),
                _column_expr(columns, ("昨收",), "previous_close"),
                _column_expr(columns, ("数据日期",), "quote_date"),
                _column_expr(columns, ("更新时间",), "updated_at"),
            ))
            row = conn.execute(
                f"""
                SELECT {select_fields}
                FROM stock_spot
                WHERE substr(code, -6) = ?
                   OR printf('%06d', CAST("代码" AS INTEGER)) = ?
                LIMIT 1
                """,
                (code, code),
            ).fetchone()
    except sqlite3.Error:
        row = None
    if row is None:
        return pd.DataFrame()

    values = dict(row)
    close = _float(values.get("close_price"))
    if close is None or close <= 0:
        return pd.DataFrame()
    if asset == "etf":
        quote_date = _date(values.get("quote_date"))
        open_price = _float(values.get("open_price"), close)
        high_price = _float(values.get("high_price"), max(open_price or close, close))
        low_price = _float(values.get("low_price"), min(open_price or close, close))
        previous_close = _float(values.get("previous_close"))
        if quote_date is None:
            updated = pd.to_datetime(values.get("updated_at"), errors="coerce")
            quote_date = updated.date() if not pd.isna(updated) else None
    else:
        # 腾讯简表没有开高低，不能用昨收/现价伪造蜡烛；只有实时表确实包含
        # 当日 OHLC 时才补临时日 K。现价仍可独立用于持仓盯市和页面报价。
        quote_date = _date(values.get("quote_date"))
        spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
        if quote_date is None and spot_path.exists():
            quote_date = dt.datetime.fromtimestamp(spot_path.stat().st_mtime).date()
        if quote_date is None:
            quote_date = as_of_date
        open_price = _float(values.get("open_price"))
        high_price = _float(values.get("high_price"))
        low_price = _float(values.get("low_price"))
        previous_close = _float(values.get("previous_close"))
        if any(value is None or value <= 0 for value in (open_price, high_price, low_price)):
            return pd.DataFrame()

    # A-share/ETF 不在周末开市。部分实时文件会在周末被刷新，但那只是
    # 上一个收盘价，不能伪造一根周末 K 线或把持仓标记到周末。
    if quote_date is None or quote_date > as_of_date or quote_date.weekday() >= 5:
        return pd.DataFrame()
    return pd.DataFrame([{
        "trade_date": quote_date,
        "open": open_price if open_price and open_price > 0 else close,
        "high": max(high_price or close, close),
        "low": min(low_price or close, close),
        "close": close,
    }])


def _load_validation_history(
    conn: sqlite3.Connection,
    root: Path,
    asset_type: str,
    symbol: str,
    as_of_date: dt.date,
) -> pd.DataFrame:
    history = _load_history(conn, root, asset_type, symbol)
    intraday = _spot_bar(conn, root, asset_type, symbol, as_of_date)
    if intraday.empty:
        return history
    # 正式收盘日线优先；只有历史数据仍停在前一交易日时，才临时补入今天这一根。
    latest_history_date = history["trade_date"].max() if not history.empty else None
    if latest_history_date is not None and latest_history_date >= intraday.iloc[0]["trade_date"]:
        return history
    return pd.concat([history, intraday], ignore_index=True).drop_duplicates(
        "trade_date", keep="last"
    ).sort_values("trade_date").reset_index(drop=True)


def update_portfolio_validation(
    root: Path,
    db_path: Path,
    as_of_date: dt.date | None = None,
    *,
    defer_window_end_date: dt.date | None = None,
) -> dict:
    """用真实日线更新模拟委托；可推迟指定日期的卖出窗口到期退出。"""
    cfg = load_backtest_config(root)
    as_of = as_of_date or latest_common_market_date(
        db_path,
        root,
        fallback=dt.date.today(),
    )
    now = dt.datetime.now().isoformat(timespec="microseconds")
    update_id = f"pv_{dt.datetime.now().strftime('%Y%m%dT%H%M%S%f')}"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_validation_schema(conn)
        trades = [dict(row) for row in conn.execute(
            "SELECT * FROM portfolio_simulated_trades WHERE COALESCE(is_superseded, 0) = 0 "
            "ORDER BY recommendation_date, trade_id"
        ).fetchall()]
        history_cache: dict[tuple[str, str], pd.DataFrame] = {}
        benchmark_cache = {
            key: _load_validation_history(conn, root, meta["asset_type"], meta["symbol"], as_of)
            for key, meta in BENCHMARKS.items()
        }
        processed = changed = newly_completed = 0
        data_dates: list[dt.date] = []
        for trade in trades:
            key = (str(trade.get("asset_type") or "stock"), str(trade.get("symbol") or ""))
            if key not in history_cache:
                history_cache[key] = _load_validation_history(conn, root, *key, as_of)
            result = evaluate_recommendation(
                _trade_evaluation_row(trade),
                history_cache[key],
                as_of,
                cfg,
                defer_window_end_date=defer_window_end_date,
            )
            status = str(result.get("outcome_status") or "pending")
            unfilled_reason = ""
            if status == "not_filled":
                unfilled_reason = "买入窗口内未触及推荐价，模拟委托未成交。"
            elif status == "no_data":
                unfilled_reason = "本地缺少该标的对应真实日线，无法验证成交。"
            elif status == "pending":
                unfilled_reason = "买入窗口尚未结束，等待后续真实行情。"
            entry_date = _date(result.get("entry_date"))
            exit_date = _date(result.get("exit_date"))
            benchmark_values = {
                key: _benchmark_return(history, entry_date, exit_date, cfg)
                if status == "evaluated" else None
                for key, history in benchmark_cache.items()
            }
            values = {
                "status": status,
                "actual_entry_date": result.get("entry_date"),
                "actual_entry_price": result.get("entry_fill_price"),
                "unfilled_reason": unfilled_reason or None,
                "actual_exit_date": result.get("exit_date"),
                "actual_exit_price": result.get("exit_price"),
                "exit_reason": result.get("exit_reason"),
                "gross_return_pct": result.get("gross_return_pct"),
                "transaction_cost_pct": result.get("transaction_cost_pct"),
                "net_return_pct": result.get("return_pct"),
                "mark_date": result.get("mark_date"),
                "mark_price": result.get("mark_price"),
                "unrealized_return_pct": result.get("unrealized_return_pct"),
                "max_gain_pct": result.get("max_gain_pct"),
                "max_drawdown_pct": result.get("max_drawdown_pct"),
                "holding_trade_days": result.get("holding_trade_days"),
                "data_through": result.get("data_through"),
                "benchmark_hs300_pct": benchmark_values["hs300"],
                "benchmark_csi500_pct": benchmark_values["csi500"],
                "benchmark_csi1000_pct": benchmark_values["csi1000"],
            }
            substantive = any(
                str(trade.get(column) if trade.get(column) is not None else "")
                != str(value if value is not None else "")
                for column, value in values.items()
            )
            if substantive:
                changed += 1
            if trade.get("status") != "evaluated" and status == "evaluated":
                newly_completed += 1
            conn.execute(f"""
                UPDATE portfolio_simulated_trades SET
                    {', '.join(f'{column} = ?' for column in values)}, updated_at = ?
                WHERE trade_id = ?
            """, (*values.values(), now, trade["trade_id"]))
            data_date = _date(result.get("data_through"))
            if data_date:
                data_dates.append(data_date)
            processed += 1
        data_through = max(data_dates).isoformat() if data_dates else None
        conn.execute("""
            INSERT INTO portfolio_validation_updates (
                update_id, created_at, as_of_date, processed_trades, changed_trades,
                newly_completed, data_through, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'complete')
        """, (update_id, now, as_of.isoformat(), processed, changed, newly_completed, data_through))
    return {
        "update_id": update_id,
        "created_at": now,
        "as_of_date": as_of.isoformat(),
        "processed_trades": processed,
        "changed_trades": changed,
        "newly_completed": newly_completed,
        "data_through": data_through,
        "deferred_window_end_date": (
            defer_window_end_date.isoformat() if defer_window_end_date else None
        ),
    }


def _confidence_interval(values: list[float], seed_key: str) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    samples = rng.choice(array, size=(2000, len(array)), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def _max_losing_streak(values: list[float]) -> int:
    longest = current = 0
    for value in values:
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _max_consecutive_loss_days(rows: list[dict]) -> int:
    """按退出日汇总组合已实现收益，计算连续出现净亏损的天数。"""
    by_day: dict[dt.date, float] = {}
    for row in rows:
        exit_date = _date(row.get("actual_exit_date"))
        value = _float(row.get("net_return_pct"))
        if not exit_date or value is None:
            continue
        by_day[exit_date] = by_day.get(exit_date, 0.0) + value * (_float(row.get("target_weight_pct"), 0.0) or 0.0)
    return _max_losing_streak([by_day[day] for day in sorted(by_day)])


def _daily_portfolio_returns(rows: list[dict]) -> list[float]:
    by_day: dict[dt.date, float] = {}
    for row in rows:
        exit_date = _date(row.get("actual_exit_date"))
        value = _float(row.get("net_return_pct"))
        if not exit_date or value is None:
            continue
        by_day[exit_date] = by_day.get(exit_date, 0.0) + value * (_float(row.get("target_weight_pct"), 0.0) or 0.0)
    return [by_day[day] for day in sorted(by_day)]


def _metrics(values: list[float], seed_key: str) -> dict:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    count = len(clean)
    if not clean:
        return {
            "completed_count": 0, "average_return_pct": None, "ci95_low_pct": None,
            "ci95_high_pct": None, "median_return_pct": None, "worst_10pct_return_pct": None,
            "max_consecutive_losses": 0, "win_rate": None, "compounded_return_pct": None,
            "profit_loss_ratio": None, "sharpe_ratio": None,
        }
    low, high = _confidence_interval(clean, seed_key)
    tail_size = max(1, int(math.ceil(count * 0.10)))
    compounded = (float(np.prod(1.0 + np.asarray(clean) / 100.0)) - 1.0) * 100.0
    profits = [value for value in clean if value > 0]
    losses = [-value for value in clean if value < 0]
    profit_loss_ratio = (float(np.mean(profits)) / float(np.mean(losses))) if profits and losses else None
    sharpe_ratio = (float(np.mean(clean)) / float(np.std(clean, ddof=1)) * math.sqrt(count)) if count > 1 and np.std(clean, ddof=1) > 0 else None
    return {
        "completed_count": count,
        "average_return_pct": round(float(np.mean(clean)), 4),
        "ci95_low_pct": low,
        "ci95_high_pct": high,
        "median_return_pct": round(float(np.median(clean)), 4),
        "worst_10pct_return_pct": round(float(np.mean(sorted(clean)[:tail_size])), 4),
        "max_consecutive_losses": _max_losing_streak(clean),
        "win_rate": round(100.0 * sum(value > 0 for value in clean) / count, 2),
        "compounded_return_pct": round(compounded, 4),
        "profit_loss_ratio": round(profit_loss_ratio, 4) if profit_loss_ratio is not None else None,
        "sharpe_ratio": round(sharpe_ratio, 4) if sharpe_ratio is not None else None,
    }


def _sample_assessment(count: int) -> dict:
    if count >= 300:
        return {"stage": "formal", "label": "正式评估", "eligible": True, "needed": 0,
                "reason": "已达到 300 笔完成交易，可进入正式稳定性评估。"}
    if count >= 100:
        return {"stage": "preliminary", "label": "初步评估", "eligible": True, "needed": 300 - count,
                "reason": f"已达到 100 笔门槛，属初步评估；再完成 {300-count} 笔进入正式评估。"}
    return {"stage": "collecting", "label": "积累样本", "eligible": False, "needed": 100 - count,
            "reason": f"当前 {count} 笔完成交易，距初步评估还差 {100-count} 笔；暂不评判算法好坏。"}


def _equity_period_returns(trades: list[dict]) -> list[dict]:
    completed = [row for row in trades if row.get("status") == "evaluated" and row.get("actual_exit_date")]
    if not completed:
        return []
    by_date: dict[str, list[dict]] = {}
    for row in completed:
        by_date.setdefault(str(row["actual_exit_date"]), []).append(row)
    result = []
    for date in sorted(by_date):
        rows = by_date[date]
        weights = np.asarray([max(0.0, _float(row.get("target_weight_pct"), 0.0) or 0.0) for row in rows])
        strategy_values = np.asarray([_float(row.get("net_return_pct"), 0.0) or 0.0 for row in rows])
        # 目标仓位是相对于整套组合本金的比例，不能在同一退出日重新归一化
        # 为 100%；否则几只小仓位交易会被错误放大成整仓收益。
        if float(weights.sum()) <= 0:
            weights = np.zeros(len(rows), dtype=float)
        period_returns = {
            "strategy": float(np.dot(weights, strategy_values)),
            "equal_weight": float(np.mean(strategy_values)),
        }
        for key in BENCHMARKS:
            values = [_float(row.get(f"benchmark_{key}_pct")) for row in rows]
            values = [value for value in values if value is not None]
            period_returns[key] = float(np.mean(values)) if values else 0.0
        result.append({"date": date, **{key: round(value, 4) for key, value in period_returns.items()}})
    return result


def _equity_curve(trades: list[dict]) -> list[dict]:
    levels = {"strategy": 100.0, "equal_weight": 100.0, "hs300": 100.0, "csi500": 100.0, "csi1000": 100.0}
    result = []
    for row in _equity_period_returns(trades):
        for key in levels:
            levels[key] *= 1.0 + float(row.get(key) or 0.0) / 100.0
        result.append({"date": row["date"], **{key: round(value, 4) for key, value in levels.items()}})
    return result


def portfolio_validation_payload(
    root: Path,
    db_path: Path,
    algorithm: str = "",
    scope: str = "",
    page: int = 1,
    page_size: int = 20,
    selection_source: str = "",
    status: str = "",
    asset_type: str = "",
    search: str = "",
) -> dict:
    safe_page = max(1, int(page or 1))
    safe_size = max(10, min(100, int(page_size or 20)))
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_validation_schema(conn)
        conditions, params = ["COALESCE(is_superseded, 0) = 0"], []
        if algorithm:
            conditions.append("algorithm_key = ?")
            params.append(str(algorithm))
        if scope:
            conditions.append("scope = ?")
            params.append(str(scope))
        if selection_source:
            conditions.append("COALESCE(NULLIF(selection_source, ''), '未知来源') = ?")
            params.append(str(selection_source))
        if status:
            conditions.append("status = ?")
            params.append(str(status))
        if asset_type:
            conditions.append("asset_type = ?")
            params.append(str(asset_type))
        if search:
            conditions.append("(symbol LIKE ? OR COALESCE(name, '') LIKE ?)")
            pattern = f"%{str(search).strip()}%"
            params.extend([pattern, pattern])
        where = " WHERE " + " AND ".join(conditions)
        all_rows = [dict(row) for row in conn.execute(
            f"SELECT * FROM portfolio_simulated_trades{where} ORDER BY recommendation_date, trade_id", params
        ).fetchall()]
        latest = conn.execute(
            "SELECT * FROM portfolio_validation_updates ORDER BY created_at DESC, update_id DESC LIMIT 1"
        ).fetchone()
    completed = [row for row in all_rows if row.get("status") == "evaluated" and _float(row.get("net_return_pct")) is not None]
    completed.sort(key=lambda row: (str(row.get("actual_exit_date") or ""), str(row.get("trade_id") or "")))
    strategy_values = [float(row["net_return_pct"]) for row in completed]
    open_rows = [row for row in all_rows if row.get("status") == "open"]
    open_values = [
        float(value)
        for row in open_rows
        if (value := _float(row.get("unrealized_return_pct"))) is not None
    ]
    sold_metrics = _metrics(strategy_values, f"summary:{algorithm}:{scope}")
    including_open_metrics = _metrics(
        strategy_values + open_values,
        f"summary-including-open:{algorithm}:{scope}",
    )
    daily_portfolio_metrics = _metrics(_daily_portfolio_returns(completed), f"daily-portfolio:{algorithm}:{scope}")
    current_total_position_pct = round(
        100.0 * sum(max(0.0, _float(row.get("target_weight_pct"), 0.0) or 0.0) for row in open_rows),
        2,
    )
    sold_direct_return_pct = round(sum(strategy_values), 4) if strategy_values else None
    sold_weighted_return_pct = round(
        sum(float(row.get("net_return_pct") or 0.0) * float(row.get("target_weight_pct") or 0.0) for row in completed), 4
    ) if completed else None
    open_direct_values = open_values
    including_direct_return_pct = round(sum(strategy_values + open_direct_values), 4) if strategy_values or open_direct_values else None
    including_weighted_values = [
        float(row.get("net_return_pct") or row.get("unrealized_return_pct") or 0.0) * float(row.get("target_weight_pct") or 0.0)
        for row in completed + open_rows
    ]
    including_weighted_return_pct = round(sum(including_weighted_values), 4) if including_weighted_values else None
    def _avg_days(rows: list[dict], asset: str | None = None) -> float | None:
        values = [float(row["holding_trade_days"]) for row in rows if (not asset or row.get("asset_type") == asset) and _float(row.get("holding_trade_days")) is not None]
        return round(float(np.mean(values)), 2) if values else None
    sold_positive_count = sum(value > 0 for value in strategy_values)
    including_positive_count = sum(value > 0 for value in strategy_values + open_values)
    period_returns = _equity_period_returns(completed)
    comparison = [{
        "key": "strategy", "label": "风控可执行组合",
        **_metrics([float(row["strategy"]) for row in period_returns], f"strategy:{algorithm}:{scope}"),
    }]
    comparison.append({
        "key": "equal_weight", "label": "同批标的等权组合",
        **_metrics([float(row["equal_weight"]) for row in period_returns], f"equal:{algorithm}:{scope}"),
    })
    for key, meta in BENCHMARKS.items():
        values = [float(row[key]) for row in period_returns]
        comparison.append({"key": key, "label": meta["label"], "note": meta["note"], **_metrics(values, f"{key}:{algorithm}:{scope}")})
    counts = {key: 0 for key in STATUS_LABELS}
    for row in all_rows:
        row_status = str(row.get("status") or "pending")
        counts[row_status] = counts.get(row_status, 0) + 1
        row["status_label"] = STATUS_LABELS.get(row_status, row_status)
        row["exit_reason_label"] = EXIT_REASON_LABELS.get(str(row.get("exit_reason") or ""), str(row.get("exit_reason") or ""))
    total = len(all_rows)
    total_pages = max(1, math.ceil(total / safe_size))
    safe_page = min(safe_page, total_pages)
    start = (safe_page - 1) * safe_size
    page_rows = list(reversed(all_rows))[start:start + safe_size]
    assessment = _sample_assessment(len(completed))
    return {
        "ok": True,
        "filters": {
            "algorithm": algorithm,
            "scope": scope,
            "selection_source": selection_source,
            "status": status,
            "asset_type": asset_type,
            "search": search,
        },
        "summary": {
            "trade_count": total,
            "completed_count": counts.get("evaluated", 0),
            "open_count": counts.get("open", 0),
            "pending_count": counts.get("pending", 0),
            "not_filled_count": counts.get("not_filled", 0),
            "no_data_count": counts.get("no_data", 0),
            **sold_metrics,
            "current_total_position_pct": current_total_position_pct,
            "sold_win_rate_pct": sold_metrics.get("win_rate"),
            "including_open_win_rate_pct": including_open_metrics.get("win_rate"),
            "sold_total_return_pct": sold_metrics.get("compounded_return_pct"),
            "including_open_total_return_pct": including_open_metrics.get("compounded_return_pct"),
            "sold_total_return_direct_pct": sold_direct_return_pct,
            "sold_total_return_weighted_pct": sold_weighted_return_pct,
            "including_open_total_return_direct_pct": including_direct_return_pct,
            "including_open_total_return_weighted_pct": including_weighted_return_pct,
            "sold_profitable_count": sold_positive_count,
            "including_open_profitable_count": including_positive_count,
            "sold_profitable_count_pct": round(100.0 * sold_positive_count / len(strategy_values), 2) if strategy_values else None,
            "including_open_profitable_count_pct": round(100.0 * including_positive_count / len(strategy_values + open_values), 2) if strategy_values or open_values else None,
            "stock_average_holding_days": _avg_days(completed + open_rows, "stock"),
            "etf_average_holding_days": _avg_days(completed + open_rows, "etf"),
            "profit_loss_ratio": sold_metrics.get("profit_loss_ratio"),
            "max_consecutive_loss_days": _max_consecutive_loss_days(completed),
            "sharpe_ratio": daily_portfolio_metrics.get("sharpe_ratio"),
        },
        "assessment": assessment,
        "comparison": comparison,
        "equity_curve": _equity_curve(all_rows),
        "trades": {"rows": page_rows, "page": safe_page, "page_size": safe_size, "total": total, "total_pages": total_pages},
        "latest_update": dict(latest) if latest else None,
        "benchmarks": BENCHMARKS,
        "methodology": {
            "confidence_interval": "基于完成交易净收益进行 2,000 次固定随机种子 Bootstrap，输出均值 95% 置信区间。",
            "worst_10pct": "将完成交易按净收益升序排列，取最差 10% 的平均净收益。",
            "equity_curve": "按实际退出日结算；风控组合使用净收益率×原始目标仓位，保留现金仓位，不把当日退出的小仓位重新放大到100%；等权组合用于展示同批标的满仓等权假设。",
            "benchmark": "基准使用真实可交易 ETF 代理，并与每笔交易使用相同的成交和退出日期；算法对比统计与资金曲线统一按退出日收益序列计算。",
            "position_and_profit": "当前持仓总和按仍在持仓中的模拟交易目标仓位相加；盈利单数按收益大于0的交易笔数计算；总盈利收益率斜杠前为逐笔收益率直接加和，斜杠后为逐笔收益率乘目标仓位后的加权加和，‘含持仓’口径会把当前未实现收益一并计入。",
        },
    }


def portfolio_profit_ranking_payload(
    db_path: Path,
    algorithm: str = "",
    asset_type: str = "",
) -> dict:
    """返回所有已卖出模拟交易的净收益率排行榜。

    模拟成交没有可靠的本金和成交数量，因此这里只按每笔交易的净收益率
    排序，并单独给出“净收益率 × 目标仓位”的组合收益贡献，绝不虚构盈利
    金额。同一标的只要属于不同且完整的交易周期，就会分别保留在榜单中。
    """
    safe_algorithm = str(algorithm or "").strip()
    safe_asset_type = str(asset_type or "").strip().lower()
    if safe_asset_type not in {"", "stock", "etf"}:
        safe_asset_type = ""

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_validation_schema(conn)
        base_conditions = [
            "COALESCE(is_superseded, 0) = 0",
            "status = 'evaluated'",
            "net_return_pct IS NOT NULL",
        ]
        conditions = list(base_conditions)
        params: list[Any] = []
        if safe_algorithm:
            conditions.append("algorithm_key = ?")
            params.append(safe_algorithm)
        if safe_asset_type:
            conditions.append("asset_type = ?")
            params.append(safe_asset_type)
        rows = [dict(row) for row in conn.execute(f"""
            SELECT *
            FROM portfolio_simulated_trades
            WHERE {' AND '.join(conditions)}
            ORDER BY net_return_pct DESC,
                     COALESCE(actual_exit_date, '') DESC,
                     trade_id ASC
        """, params).fetchall()]
        algorithms = [dict(row) for row in conn.execute(f"""
            SELECT algorithm_key,
                   COALESCE(NULLIF(MAX(algorithm_label), ''), algorithm_key) AS algorithm_label,
                   COUNT(*) AS completed_count
            FROM portfolio_simulated_trades
            WHERE {' AND '.join(base_conditions)}
            GROUP BY algorithm_key
            ORDER BY algorithm_label, algorithm_key
        """).fetchall()]
        latest = conn.execute("""
            SELECT * FROM portfolio_validation_updates
            ORDER BY created_at DESC, update_id DESC
            LIMIT 1
        """).fetchone()
        latest_trade_update = conn.execute(f"""
            SELECT MAX(updated_at) AS updated_at, MAX(data_through) AS data_through
            FROM portfolio_simulated_trades
            WHERE {' AND '.join(base_conditions)}
        """).fetchone()

    returns: list[float] = []
    total_contribution = 0.0
    for rank, row in enumerate(rows, start=1):
        net_return = float(_float(row.get("net_return_pct"), 0.0) or 0.0)
        target_weight = max(0.0, float(_float(row.get("target_weight_pct"), 0.0) or 0.0))
        contribution = net_return * target_weight
        returns.append(net_return)
        total_contribution += contribution
        row.update({
            "rank": rank,
            "net_return_pct": round(net_return, 4),
            "target_weight_pct": round(target_weight, 6),
            "portfolio_contribution_pct": round(contribution, 4),
            "asset_type_label": "ETF" if str(row.get("asset_type") or "").lower() == "etf" else "个股",
            "exit_reason_label": EXIT_REASON_LABELS.get(
                str(row.get("exit_reason") or ""), str(row.get("exit_reason") or ""),
            ),
        })

    profitable_count = sum(value > 0 for value in returns)
    losing_count = sum(value < 0 for value in returns)
    flat_count = len(returns) - profitable_count - losing_count
    latest_update = dict(latest) if latest else None
    latest_trade = dict(latest_trade_update) if latest_trade_update else {}
    data_through = (
        (latest_update or {}).get("data_through")
        or latest_trade.get("data_through")
        or max((str(row.get("actual_exit_date") or "") for row in rows), default="")
        or None
    )
    updated_at = (
        (latest_update or {}).get("created_at")
        or latest_trade.get("updated_at")
        or None
    )
    return {
        "ok": True,
        "filters": {"algorithm": safe_algorithm, "asset_type": safe_asset_type},
        "filter_options": {"algorithms": algorithms},
        "summary": {
            "completed_count": len(rows),
            "profitable_count": profitable_count,
            "losing_count": losing_count,
            "flat_count": flat_count,
            "win_rate_pct": round(100.0 * profitable_count / len(rows), 2) if rows else None,
            "average_return_pct": round(float(np.mean(returns)), 4) if returns else None,
            "best_return_pct": round(max(returns), 4) if returns else None,
            "worst_return_pct": round(min(returns), 4) if returns else None,
            "total_portfolio_contribution_pct": round(total_contribution, 4) if rows else None,
        },
        "rows": rows,
        "data_through": data_through,
        "updated_at": updated_at,
        "latest_update": latest_update,
        "methodology": {
            "ranking": "仅统计未归档且已经真实模拟卖出的交易，按扣除交易成本后的净收益率从高到低排列。",
            "contribution": "组合收益贡献 = 单笔净收益率 × 该笔交易的目标仓位；目标仓位 10% 且净收益率 5% 时，贡献为 0.5 个百分点。",
            "trade_cycle": "同一股票在不同完整交易周期中的买卖会分别排名。",
            "amount": "模拟交易没有可靠的本金和成交数量，因此不展示或推算盈利金额。",
        },
    }


PNL_CALENDAR_VIEW_LABELS = {
    "daily": "日",
    "weekly": "周",
    "monthly": "月",
    "yearly": "年",
}

PNL_CALENDAR_STATUS_LABELS = {
    "all": "全部",
    "open": "持仓中",
    "evaluated": "已卖出",
}


def _month_end(value: dt.date) -> dt.date:
    if value.month == 12:
        return dt.date(value.year, 12, 31)
    return dt.date(value.year, value.month + 1, 1) - dt.timedelta(days=1)


def _shift_month(value: dt.date, months: int) -> dt.date:
    month_index = value.year * 12 + value.month - 1 + months
    target_year, target_month_index = divmod(month_index, 12)
    target_month = target_month_index + 1
    target_day = min(value.day, _month_end(dt.date(target_year, target_month, 1)).day)
    return dt.date(target_year, target_month, target_day)


def _shift_year(value: dt.date, years: int) -> dt.date:
    try:
        return value.replace(year=value.year + years)
    except ValueError:
        return value.replace(year=value.year + years, day=28)


def _pnl_period_for_anchor(view: str, anchor: dt.date) -> dict:
    if view == "daily":
        return {
            "key": anchor.isoformat(),
            "label": f"{anchor.year}年{anchor.month}月{anchor.day}日",
            "short_label": str(anchor.day),
            "start_date": anchor.isoformat(),
            "end_date": anchor.isoformat(),
        }
    if view == "weekly":
        start = anchor - dt.timedelta(days=anchor.weekday())
        end = start + dt.timedelta(days=6)
        iso_year, iso_week, _ = start.isocalendar()
        return {
            "key": start.isoformat(),
            "label": f"{iso_year}年第{iso_week}周（{start:%m-%d} 至 {end:%m-%d}）",
            "short_label": f"第{iso_week}周",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
    if view == "monthly":
        start = anchor.replace(day=1)
        end = _month_end(start)
        return {
            "key": start.strftime("%Y-%m"),
            "label": f"{start.year}年{start.month}月",
            "short_label": f"{start.month}月",
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
    start = dt.date(anchor.year, 1, 1)
    end = dt.date(anchor.year, 12, 31)
    return {
        "key": str(anchor.year),
        "label": f"{anchor.year}年",
        "short_label": f"{anchor.year}年",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }


def _pnl_calendar_periods(view: str, anchor: dt.date) -> tuple[list[dict], dict]:
    """生成当前日历视窗中的日期、周、月或年卡片。"""
    if view == "daily":
        month_start = anchor.replace(day=1)
        month_end = _month_end(month_start)
        range_start = month_start - dt.timedelta(days=month_start.weekday())
        range_end = month_end + dt.timedelta(days=6 - month_end.weekday())
        periods = []
        cursor = range_start
        while cursor <= range_end:
            period = _pnl_period_for_anchor(view, cursor)
            period["outside_primary_range"] = cursor.month != anchor.month
            periods.append(period)
            cursor += dt.timedelta(days=1)
        navigation = {
            "title": f"{anchor.year}年{anchor.month}月",
            "previous_anchor": _shift_month(anchor, -1).isoformat(),
            "next_anchor": _shift_month(anchor, 1).isoformat(),
            "previous_label": "上个月",
            "next_label": "下个月",
        }
        return periods, navigation

    if view == "weekly":
        iso_year = anchor.isocalendar().year
        range_start = dt.date.fromisocalendar(iso_year, 1, 1)
        next_range_start = dt.date.fromisocalendar(iso_year + 1, 1, 1)
        periods = []
        cursor = range_start
        while cursor < next_range_start:
            periods.append(_pnl_period_for_anchor(view, cursor))
            cursor += dt.timedelta(days=7)
        navigation = {
            "title": f"{iso_year}年周历",
            "previous_anchor": dt.date.fromisocalendar(iso_year - 1, 1, 1).isoformat(),
            "next_anchor": next_range_start.isoformat(),
            "previous_label": "上一年周历",
            "next_label": "下一年周历",
        }
        return periods, navigation

    if view == "monthly":
        periods = [
            _pnl_period_for_anchor(view, dt.date(anchor.year, month, 1))
            for month in range(1, 13)
        ]
        navigation = {
            "title": f"{anchor.year}年月历",
            "previous_anchor": _shift_year(anchor, -1).isoformat(),
            "next_anchor": _shift_year(anchor, 1).isoformat(),
            "previous_label": "上一年",
            "next_label": "下一年",
        }
        return periods, navigation

    decade_start = (anchor.year // 10) * 10
    periods = [
        _pnl_period_for_anchor(view, dt.date(year, 1, 1))
        for year in range(decade_start, decade_start + 10)
    ]
    navigation = {
        "title": f"{decade_start}—{decade_start + 9}年",
        "previous_anchor": dt.date(decade_start - 10, 1, 1).isoformat(),
        "next_anchor": dt.date(decade_start + 10, 1, 1).isoformat(),
        "previous_label": "上十年",
        "next_label": "下十年",
    }
    return periods, navigation


def _pnl_calendar_project_root(db_path: Path) -> Path:
    resolved = Path(db_path).resolve()
    return resolved.parent.parent if resolved.parent.name == "data" else resolved.parent


def _pnl_calendar_trade_events(row: dict, history: pd.DataFrame) -> list[dict]:
    """把一笔模拟成交拆成持仓期间逐个交易日的盈亏事件。

    每日收益使用“当日价格相对上一交易日价格的变化 ÷ 实际买入价”，
    因而整段持仓的每日收益相加后，能够与该笔交易的累计收益一致。卖出
    日或最新标记日再用已保存的净收益/浮盈亏校准，把交易成本也放进最后
    一个交易日，而不是把累计收益在每一天重复相加。
    """
    trade_status = str(row.get("status") or "")
    entry_date = _date(row.get("actual_entry_date"))
    entry_price = _float(row.get("actual_entry_price"))
    if entry_date is None or entry_price is None or entry_price <= 0:
        return []

    history_rows: list[tuple[dt.date, float]] = []
    if isinstance(history, pd.DataFrame) and not history.empty:
        for item in history[["trade_date", "close"]].to_dict("records"):
            trade_date = _date(item.get("trade_date"))
            close = _float(item.get("close"))
            if trade_date is not None and close is not None and close > 0:
                history_rows.append((trade_date, float(close)))
    history_dates = {trade_date for trade_date, _ in history_rows}

    if trade_status == "evaluated":
        end_date = _date(row.get("actual_exit_date"))
        end_price = _float(row.get("actual_exit_price"))
        recorded_total_return = _float(row.get("net_return_pct"))
    else:
        mark_date = _date(row.get("mark_date"))
        data_through = _date(row.get("data_through"))
        eligible_history_dates = [
            trade_date for trade_date in history_dates
            if trade_date >= entry_date and (mark_date is None or trade_date <= mark_date)
        ]
        latest_history_date = max(eligible_history_dates) if eligible_history_dates else None
        effective_mark_date = mark_date or data_through
        if mark_date is not None and mark_date in history_dates:
            end_date = mark_date
        elif data_through is not None and data_through in history_dates:
            end_date = data_through
        elif (
            effective_mark_date is not None
            and effective_mark_date >= entry_date
            and effective_mark_date.weekday() < 5
            and (latest_history_date is None or effective_mark_date > latest_history_date)
        ):
            # 交易日午间可能只有实时标记价、尚未落入正式日线，允许临时补
            # 一根当日价格；周末和节假日则回退到最后一个真实交易日。
            end_date = effective_mark_date
        elif latest_history_date is not None:
            end_date = latest_history_date
        else:
            end_date = effective_mark_date
        end_price = _float(row.get("mark_price"))
        recorded_total_return = _float(row.get("unrealized_return_pct"))

    if end_date is None or end_date < entry_date:
        return []

    prices = {
        trade_date: close
        for trade_date, close in history_rows
        if entry_date <= trade_date <= end_date
    }
    # 没有正式日线时仍保留真实买入日；买入日已有收盘价时，则计算从实际
    # 成交价到当日收盘价的盈亏。
    prices.setdefault(entry_date, float(entry_price))
    if end_price is not None and end_price > 0:
        prices[end_date] = float(end_price)
    if end_date not in prices:
        return []

    target_weight = max(0.0, float(_float(row.get("target_weight_pct"), 0.0) or 0.0))
    previous_cumulative_return = 0.0
    events: list[dict] = []
    for holding_day, trade_date in enumerate(sorted(prices), start=1):
        price = float(prices[trade_date])
        cumulative_return = (price / float(entry_price) - 1.0) * 100.0
        is_endpoint = trade_date == end_date
        if is_endpoint and recorded_total_return is not None:
            cumulative_return = float(recorded_total_return)
        daily_return = cumulative_return - previous_cumulative_return
        previous_cumulative_return = cumulative_return
        is_exit_day = trade_status == "evaluated" and is_endpoint
        calendar_status = "evaluated" if is_exit_day else "open"
        event = {
            **row,
            "trade_status": trade_status,
            "status": calendar_status,
            "event_type": "realized_exit" if is_exit_day else "holding_daily",
            "event_date": trade_date.isoformat(),
            "event_price": round(price, 6),
            "is_entry_day": trade_date == entry_date,
            "is_exit_day": is_exit_day,
            "holding_count": 1,
            "holding_trade_day": holding_day,
            "return_pct": round(daily_return, 4),
            "daily_return_pct": round(daily_return, 4),
            "cumulative_return_pct": round(cumulative_return, 4),
            "return_label": "当日实现盈亏率" if is_exit_day else "当日持仓盈亏率",
            "portfolio_contribution_pct": round(daily_return * target_weight, 4),
            "target_weight_pct": round(target_weight, 6),
            "status_label": STATUS_LABELS.get(calendar_status, calendar_status),
            "asset_type_label": "ETF" if str(row.get("asset_type") or "").lower() == "etf" else "个股",
            "exit_reason_label": EXIT_REASON_LABELS.get(
                str(row.get("exit_reason") or ""), str(row.get("exit_reason") or ""),
            ),
        }
        if trade_status == "open":
            event["source_mark_date"] = row.get("mark_date")
            event["mark_date"] = end_date.isoformat()
        events.append(event)
    return events


def _pnl_calendar_group_events(events: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for event in events:
        key = str(event.get("trade_id") or "")
        if not key:
            key = "|".join((
                str(event.get("algorithm_key") or ""),
                str(event.get("symbol") or ""),
                str(event.get("actual_entry_date") or ""),
            ))
        groups.setdefault(key, []).append(event)
    return groups


def _pnl_calendar_summary(events: list[dict]) -> dict:
    groups = _pnl_calendar_group_events(events)
    completed_groups: list[list[dict]] = []
    open_groups: list[list[dict]] = []
    trade_returns: list[float] = []
    for rows in groups.values():
        ordered = sorted(rows, key=lambda item: str(item.get("event_date") or ""))
        trade_returns.append(sum(float(item.get("return_pct") or 0.0) for item in ordered))
        if ordered[-1].get("status") == "evaluated":
            completed_groups.append(ordered)
        else:
            open_groups.append(ordered)

    def contribution(group_rows: list[list[dict]]) -> float | None:
        rows = [row for group in group_rows for row in group]
        if not rows:
            return None
        return round(sum(float(row.get("portfolio_contribution_pct") or 0.0) for row in rows), 4)

    all_groups = list(groups.values())
    total_contribution = contribution(all_groups)
    return {
        "trade_count": len(groups),
        "holding_count": len(groups),
        "holding_day_count": len(events),
        "entry_count": sum(any(bool(row.get("is_entry_day")) for row in rows) for rows in groups.values()),
        "exit_count": sum(any(bool(row.get("is_exit_day")) for row in rows) for rows in groups.values()),
        "completed_count": len(completed_groups),
        "open_count": len(open_groups),
        "profitable_count": sum(value > 0 for value in trade_returns),
        "losing_count": sum(value < 0 for value in trade_returns),
        "flat_count": sum(value == 0 for value in trade_returns),
        "realized_contribution_pct": contribution(completed_groups),
        "unrealized_contribution_pct": contribution(open_groups),
        "total_contribution_pct": total_contribution,
        "pnl_rate_pct": total_contribution,
        "average_trade_return_pct": round(float(np.mean(trade_returns)), 4) if trade_returns else None,
    }


def _pnl_calendar_details(events: list[dict]) -> list[dict]:
    details: list[dict] = []
    for rows in _pnl_calendar_group_events(events).values():
        ordered = sorted(rows, key=lambda item: str(item.get("event_date") or ""))
        detail = dict(ordered[-1])
        start_date = str(ordered[0].get("event_date") or "")
        end_date = str(ordered[-1].get("event_date") or "")
        detail.update({
            "period_start_date": start_date,
            "period_end_date": end_date,
            "period_holding_days": len(ordered),
            "return_pct": round(sum(float(row.get("return_pct") or 0.0) for row in ordered), 4),
            "portfolio_contribution_pct": round(sum(
                float(row.get("portfolio_contribution_pct") or 0.0) for row in ordered
            ), 4),
            "return_label": "当日盈亏率" if start_date == end_date else "本期逐日盈亏合计",
        })
        details.append(detail)
    return sorted(details, key=lambda item: (
        str(item.get("period_end_date") or ""),
        float(item.get("return_pct") or 0.0),
        str(item.get("trade_id") or ""),
    ), reverse=True)


def portfolio_pnl_calendar_payload(
    db_path: Path,
    view: str = "daily",
    anchor: str = "",
    status: str = "all",
    algorithm: str = "",
) -> dict:
    """返回模拟成交的日、周、月、年盈亏日历和选中时期明细。

    每笔已实际买入的交易，从买入日至卖出日（或最新行情日）按真实日线
    生成逐日持仓事件。日、周、月、年盈亏均由这些每日价格变化汇总，
    组合盈亏率按“每日收益率 × 目标仓位”相加，不重复累计整段持仓收益。
    """
    db_path = Path(db_path)
    safe_view = str(view or "").strip().lower()
    if safe_view not in PNL_CALENDAR_VIEW_LABELS:
        safe_view = "daily"
    safe_status = str(status or "").strip().lower()
    if safe_status not in PNL_CALENDAR_STATUS_LABELS:
        safe_status = "all"
    safe_algorithm = str(algorithm or "").strip()
    # 日历默认定位到最新共同行情日，避免凌晨跨日后打开到一个尚未有行情的空白日。
    latest_business_date = latest_common_market_date(
        db_path,
        _pnl_calendar_project_root(db_path),
        fallback=dt.date.today(),
    )
    anchor_date = _date(anchor) or latest_business_date
    today = latest_business_date
    project_root = _pnl_calendar_project_root(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_validation_schema(conn)
        base_conditions = [
            "COALESCE(is_superseded, 0) = 0",
            "actual_entry_date IS NOT NULL",
            "actual_entry_price IS NOT NULL",
            "("
            "(status = 'evaluated' AND actual_exit_date IS NOT NULL AND net_return_pct IS NOT NULL) "
            "OR (status = 'open' AND mark_date IS NOT NULL AND unrealized_return_pct IS NOT NULL)"
            ")",
        ]
        conditions = list(base_conditions)
        params: list[Any] = []
        if safe_algorithm:
            conditions.append("algorithm_key = ?")
            params.append(safe_algorithm)
        rows = [dict(row) for row in conn.execute(f"""
            SELECT *
            FROM portfolio_simulated_trades
            WHERE {' AND '.join(conditions)}
            ORDER BY COALESCE(actual_exit_date, mark_date) DESC, trade_id ASC
        """, params).fetchall()]
        algorithms = [dict(row) for row in conn.execute(f"""
            SELECT algorithm_key,
                   COALESCE(NULLIF(MAX(algorithm_label), ''), algorithm_key) AS algorithm_label,
                   COUNT(*) AS trade_count
            FROM portfolio_simulated_trades
            WHERE {' AND '.join(base_conditions)}
            GROUP BY algorithm_key
            ORDER BY algorithm_label, algorithm_key
        """).fetchall()]
        latest = conn.execute("""
            SELECT * FROM portfolio_validation_updates
            ORDER BY created_at DESC, update_id DESC
            LIMIT 1
        """).fetchone()
        latest_conditions = [
            "COALESCE(is_superseded, 0) = 0",
            "status IN ('open', 'evaluated')",
        ]
        latest_params: list[Any] = []
        if safe_algorithm:
            latest_conditions.append("algorithm_key = ?")
            latest_params.append(safe_algorithm)
        latest_trade_update = conn.execute(f"""
            SELECT MAX(updated_at) AS updated_at, MAX(data_through) AS data_through
            FROM portfolio_simulated_trades
            WHERE {' AND '.join(latest_conditions)}
        """, latest_params).fetchone()
        histories = {
            str(row.get("trade_id") or index): _load_history(
                conn,
                project_root,
                str(row.get("asset_type") or "stock"),
                str(row.get("symbol") or ""),
            )
            for index, row in enumerate(rows)
        }

    algorithm_label = "全部算法"
    if safe_algorithm:
        algorithm_label = next(
            (
                str(row.get("algorithm_label") or row.get("algorithm_key") or safe_algorithm)
                for row in algorithms
                if str(row.get("algorithm_key") or "") == safe_algorithm
            ),
            safe_algorithm,
        )

    events: list[dict] = []
    for index, row in enumerate(rows):
        history_key = str(row.get("trade_id") or index)
        events.extend(_pnl_calendar_trade_events(row, histories.get(history_key, pd.DataFrame())))

    filtered_events = events if safe_status == "all" else [
        event for event in events if event["status"] == safe_status
    ]
    selected = _pnl_period_for_anchor(safe_view, anchor_date)
    selected_start = _date(selected["start_date"])
    selected_end = _date(selected["end_date"])

    def in_period(event: dict, start: dt.date, end: dt.date) -> bool:
        event_date = _date(event.get("event_date"))
        return event_date is not None and start <= event_date <= end

    selected_events = [
        event for event in filtered_events
        if selected_start is not None and selected_end is not None
        and in_period(event, selected_start, selected_end)
    ]
    selected_all_events = [
        event for event in events
        if selected_start is not None and selected_end is not None
        and in_period(event, selected_start, selected_end)
    ]
    period_rows, navigation = _pnl_calendar_periods(safe_view, anchor_date)
    selected_key = selected["key"]
    for period in period_rows:
        start = _date(period["start_date"])
        end = _date(period["end_date"])
        period_events = [
            event for event in filtered_events
            if start is not None and end is not None and in_period(event, start, end)
        ]
        period["summary"] = _pnl_calendar_summary(period_events)
        period["is_selected"] = period["key"] == selected_key
        period["is_today"] = bool(start is not None and end is not None and start <= today <= end)
        period.setdefault("outside_primary_range", False)

    all_selected_summary = _pnl_calendar_summary(selected_all_events)
    selected.update({
        "summary": _pnl_calendar_summary(selected_events),
        "status_counts": {
            "all": len(selected_all_events),
            "open": all_selected_summary["open_count"],
            "evaluated": all_selected_summary["completed_count"],
        },
    })
    latest_update = dict(latest) if latest else None
    latest_trade = dict(latest_trade_update) if latest_trade_update else {}
    latest_event_date = max((str(event.get("event_date") or "") for event in events), default="")
    data_through = latest_event_date or (
        (latest_update or {}).get("data_through")
        or latest_trade.get("data_through")
        or None
    )
    updated_at = (
        (latest_update or {}).get("created_at")
        or latest_trade.get("updated_at")
        or None
    )
    return {
        "ok": True,
        "view": safe_view,
        "view_label": PNL_CALENDAR_VIEW_LABELS[safe_view],
        "anchor_date": anchor_date.isoformat(),
        "status": safe_status,
        "status_label": PNL_CALENDAR_STATUS_LABELS[safe_status],
        "algorithm": safe_algorithm,
        "algorithm_label": algorithm_label,
        "filters": {"algorithm": safe_algorithm, "status": safe_status},
        "filter_options": {"algorithms": algorithms},
        "navigation": {
            **navigation,
            "today_anchor": today.isoformat(),
        },
        "selected_period": selected,
        "periods": period_rows,
        "details": _pnl_calendar_details(selected_events),
        "data_through": data_through,
        "updated_at": updated_at,
        "latest_update": latest_update,
        "methodology": {
            "realized": "已卖出交易从实际买入日至实际卖出日逐个交易日计算；卖出日使用扣除交易成本后的最终净收益校准。",
            "unrealized": "持仓中交易从实际买入日至最新有效行情日逐日计算，每个交易日都会计入当日持仓数和当日浮动盈亏。",
            "contribution": "日历盈亏率采用每日组合收益贡献口径：当日价格变化相对实际买入价的收益 × 目标仓位后相加；周、月、年汇总每日变化，不会重复累计整段收益。",
            "algorithm": "选择全部算法时合并展示所有裁决算法；选择单个算法后，日、周、月、年格子、顶部统计和时期明细都只使用该算法的模拟成交。",
            "time_precision": "模拟成交基于日线，仅有成交日期，没有可靠的盘中成交时刻；详情如实展示日期，不虚构具体时分秒。",
            "amount": "模拟成交没有可靠本金和成交数量，因此不展示或推算盈亏金额。",
        },
    }


_UNCATEGORIZED_INDUSTRIES = {"", "未分类", "未知", "其他", "--", "-", "none", "nan"}


def _is_uncategorized_industry(value: Any) -> bool:
    return str(value or "").strip().lower() in _UNCATEGORIZED_INDUSTRIES


def _pct_change(current: float, previous: float | None) -> float | None:
    if previous is None or previous <= 0:
        return None
    return round((current / previous - 1.0) * 100.0, 4)


def _industry_period_ranking(
    current: dict[str, dict],
    previous: dict[str, dict],
    market_volume: float,
    market_amount: float,
) -> list[dict]:
    ordered = sorted(
        current.items(),
        key=lambda item: (-float(item[1].get("volume") or 0.0), item[0]),
    )
    previous_ordered = sorted(
        previous.items(),
        key=lambda item: (-float(item[1].get("volume") or 0.0), item[0]),
    )
    previous_ranks = {industry: index for index, (industry, _) in enumerate(previous_ordered, start=1)}
    rows = []
    for rank, (industry, values) in enumerate(ordered, start=1):
        volume = float(values.get("volume") or 0.0)
        amount = float(values.get("amount") or 0.0)
        prior = previous.get(industry) or {}
        prior_volume = _float(prior.get("volume"))
        prior_amount = _float(prior.get("amount"))
        prior_rank = previous_ranks.get(industry)
        rows.append({
            "rank": rank,
            "industry": industry,
            "volume": round(volume, 4),
            "amount": round(amount, 4),
            "stock_count": int(values.get("stock_count") or 0),
            "market_share_pct": round(100.0 * volume / market_volume, 4) if market_volume > 0 else None,
            "amount_share_pct": round(100.0 * amount / market_amount, 4) if market_amount > 0 else None,
            "previous_rank": prior_rank,
            "rank_change": (prior_rank - rank) if prior_rank is not None else None,
            "previous_volume": round(float(prior_volume), 4) if prior_volume is not None else None,
            "previous_amount": round(float(prior_amount), 4) if prior_amount is not None else None,
            "volume_change_pct": _pct_change(volume, prior_volume),
            "amount_change_pct": _pct_change(amount, prior_amount),
        })
    return rows


def industry_volume_ranking_payload(db_path: Path, as_of_date: str = "") -> dict:
    """返回行业日成交量、本周累计成交量及日周升降温对比。

    查询以正式启用个股池为范围，使用 ``stock_hist`` 的真实日线成交量和
    成交额。未分类股票继续计入全市场分母和覆盖提示，但不参与行业名次，
    避免“未分类”长期占据榜首而掩盖真实行业变化。
    """
    generated_at = dt.datetime.now().isoformat(timespec="seconds")
    empty_payload = {
        "ok": True,
        "generated_at": generated_at,
        "data_through": None,
        "database_updated_at": None,
        "coverage": {
            "enabled_stock_count": 0,
            "classified_stock_count": 0,
            "unclassified_stock_count": 0,
            "classification_coverage_pct": None,
            "latest_data_stock_count": 0,
            "latest_classified_stock_count": 0,
            "latest_unclassified_stock_count": 0,
            "latest_unclassified_volume": 0.0,
            "latest_unclassified_volume_share_pct": None,
            "raw_latest_date": None,
            "raw_latest_stock_count": 0,
            "minimum_required_stock_count": 0,
            "incomplete_latest_skipped": False,
        },
        "daily": {"date": None, "previous_date": None, "rows": []},
        "weekly": {
            "start_date": None, "end_date": None, "trading_dates": [],
            "previous_start_date": None, "previous_end_date": None,
            "previous_trading_dates": [], "current_session_count": 0,
            "previous_session_count": 0, "rows": [],
        },
        "comparison": {"rows": []},
        "message": "暂无可用的个股历史成交量数据。",
        "automation": "排行榜直接读取每日自动增量检查后的数据库；弹窗每次打开都会重新计算。",
    }

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        tables = {str(row[0]) for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()}
        if not {"stock_hist", "stock_list"}.issubset(tables):
            return empty_payload
        history_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(stock_hist)")}
        if not {"symbol", "trade_date", "volume", "amount"}.issubset(history_columns):
            return {**empty_payload, "message": "个股历史行情缺少成交量或成交额字段。"}

        # AkShare 的不同历史行情接口对成交量单位并不完全一致：有的返回
        # “股”，有的返回“手”。利用成交额 /（成交量 × 收盘价）的数量级
        # 可以稳定识别两者，并在聚合前统一换算成“手”。极少数上游数据还
        # 会把“股”再放大 100 倍，因此同时处理约 0.01 的异常数量级。
        # 测试库或旧库缺少 close 字段时保留原值，以兼容已经按手入库的数据。
        if "close" in history_columns:
            normalized_volume_sql = """
                CASE
                    WHEN COALESCE(h.volume, 0) <= 0 THEN 0
                    WHEN COALESCE(h.amount, 0) > 0
                     AND COALESCE(h.close, 0) > 0
                     AND h.amount / NULLIF(h.volume * h.close, 0) >= 10
                        THEN h.volume
                    WHEN COALESCE(h.amount, 0) > 0
                     AND COALESCE(h.close, 0) > 0
                     AND h.amount / NULLIF(h.volume * h.close, 0) <= 0.1
                        THEN h.volume / 10000.0
                    ELSE h.volume / 100.0
                END
            """
        else:
            normalized_volume_sql = "COALESCE(h.volume, 0)"

        universe_rows = [dict(row) for row in conn.execute("""
            SELECT printf('%06d', CAST(code AS INTEGER)) AS code,
                   TRIM(COALESCE(industry, '')) AS industry
            FROM stock_list
            WHERE COALESCE(enabled, 1) != 0
        """).fetchall()]
        enabled_count = len({row["code"] for row in universe_rows})
        classified_codes = {
            row["code"] for row in universe_rows
            if not _is_uncategorized_industry(row.get("industry"))
        }
        unclassified_codes = {row["code"] for row in universe_rows} - classified_codes

        requested_date = _date(as_of_date)
        date_limit = requested_date.isoformat() if requested_date else "9999-12-31"
        coverage_rows = conn.execute("""
            WITH enabled_stocks AS (
                SELECT DISTINCT printf('%06d', CAST(code AS INTEGER)) AS code
                FROM stock_list
                WHERE COALESCE(enabled, 1) != 0
            )
            SELECT h.trade_date, COUNT(DISTINCT h.symbol) AS stock_count
            FROM enabled_stocks s
            JOIN stock_hist h
              ON h.symbol IN (s.code || '.SH', s.code || '.SZ', s.code || '.BJ')
            WHERE h.trade_date <= ?
            GROUP BY h.trade_date
            ORDER BY h.trade_date DESC
            LIMIT 60
        """, (date_limit,)).fetchall()
        raw_latest_date = _date(coverage_rows[0][0]) if coverage_rows else None
        raw_latest_stock_count = int(coverage_rows[0][1] or 0) if coverage_rows else 0
        minimum_required_stock_count = max(1, int(math.ceil(enabled_count * 0.80))) if enabled_count else 1
        latest_date = next(
            (
                parsed
                for value, count in coverage_rows
                if (parsed := _date(value)) is not None
                and int(count or 0) >= minimum_required_stock_count
            ),
            raw_latest_date,
        )
        if latest_date is None:
            return {
                **empty_payload,
                "coverage": {
                    **empty_payload["coverage"],
                    "enabled_stock_count": enabled_count,
                    "classified_stock_count": len(classified_codes),
                    "unclassified_stock_count": len(unclassified_codes),
                    "classification_coverage_pct": round(100.0 * len(classified_codes) / enabled_count, 2) if enabled_count else None,
                },
            }

        range_start = (latest_date - dt.timedelta(days=45)).isoformat()
        aggregated = [dict(row) for row in conn.execute(f"""
            WITH enabled_stocks AS (
                SELECT DISTINCT printf('%06d', CAST(code AS INTEGER)) AS code,
                                TRIM(COALESCE(industry, '')) AS industry
                FROM stock_list
                WHERE COALESCE(enabled, 1) != 0
            )
            SELECT h.trade_date,
                   s.industry,
                   SUM({normalized_volume_sql}) AS volume,
                   SUM(COALESCE(h.amount, 0)) AS amount,
                   COUNT(DISTINCT h.symbol) AS stock_count
            FROM enabled_stocks s
            JOIN stock_hist h
              ON h.symbol IN (s.code || '.SH', s.code || '.SZ', s.code || '.BJ')
            WHERE h.trade_date >= ? AND h.trade_date <= ?
            GROUP BY h.trade_date, s.industry
            ORDER BY h.trade_date, s.industry
        """, (range_start, latest_date.isoformat())).fetchall()]
        database_updated_at = None
        if "meta" in tables:
            meta_row = conn.execute(
                "SELECT value FROM meta WHERE key = 'updated_at' LIMIT 1"
            ).fetchone()
            database_updated_at = str(meta_row[0]) if meta_row and meta_row[0] else None

    by_date: dict[dt.date, dict[str, dict]] = {}
    all_market_by_date: dict[dt.date, dict[str, float | int]] = {}
    for row in aggregated:
        trade_date = _date(row.get("trade_date"))
        if trade_date is None:
            continue
        industry = str(row.get("industry") or "").strip()
        volume = float(_float(row.get("volume"), 0.0) or 0.0)
        amount = float(_float(row.get("amount"), 0.0) or 0.0)
        stock_count = int(row.get("stock_count") or 0)
        market = all_market_by_date.setdefault(
            trade_date,
            {"volume": 0.0, "amount": 0.0, "stock_count": 0, "unclassified_volume": 0.0, "unclassified_stock_count": 0},
        )
        market["volume"] = float(market["volume"]) + volume
        market["amount"] = float(market["amount"]) + amount
        market["stock_count"] = int(market["stock_count"]) + stock_count
        if _is_uncategorized_industry(industry):
            market["unclassified_volume"] = float(market["unclassified_volume"]) + volume
            market["unclassified_stock_count"] = int(market["unclassified_stock_count"]) + stock_count
            continue
        by_date.setdefault(trade_date, {})[industry] = {
            "volume": volume,
            "amount": amount,
            "stock_count": stock_count,
        }

    available_dates = sorted(
        trade_date
        for trade_date, values in all_market_by_date.items()
        if int(values.get("stock_count") or 0) >= minimum_required_stock_count
    )
    if not available_dates:
        return {
            **empty_payload,
            "coverage": {
                **empty_payload["coverage"],
                "enabled_stock_count": enabled_count,
                "classified_stock_count": len(classified_codes),
                "unclassified_stock_count": len(unclassified_codes),
                "classification_coverage_pct": round(100.0 * len(classified_codes) / enabled_count, 2) if enabled_count else None,
            },
            "database_updated_at": database_updated_at,
        }

    latest_date = available_dates[-1]
    previous_date = available_dates[-2] if len(available_dates) > 1 else None
    latest_market = all_market_by_date[latest_date]
    daily_rows = _industry_period_ranking(
        by_date.get(latest_date, {}),
        by_date.get(previous_date, {}) if previous_date else {},
        float(latest_market.get("volume") or 0.0),
        float(latest_market.get("amount") or 0.0),
    )

    weeks: dict[dt.date, list[dt.date]] = {}
    for trade_date in available_dates:
        week_start = trade_date - dt.timedelta(days=trade_date.weekday())
        weeks.setdefault(week_start, []).append(trade_date)
    current_week_start = latest_date - dt.timedelta(days=latest_date.weekday())
    current_week_dates = weeks.get(current_week_start, [])
    previous_week_starts = [week for week in weeks if week < current_week_start]
    previous_week_start = max(previous_week_starts) if previous_week_starts else None
    previous_week_dates_all = weeks.get(previous_week_start, []) if previous_week_start else []
    previous_week_dates = previous_week_dates_all[:len(current_week_dates)]

    def aggregate_dates(dates: list[dt.date]) -> tuple[dict[str, dict], float, float]:
        industries: dict[str, dict] = {}
        total_volume = 0.0
        total_amount = 0.0
        for trade_date in dates:
            market = all_market_by_date.get(trade_date, {})
            total_volume += float(market.get("volume") or 0.0)
            total_amount += float(market.get("amount") or 0.0)
            for industry, values in by_date.get(trade_date, {}).items():
                target = industries.setdefault(industry, {"volume": 0.0, "amount": 0.0, "stock_count": 0})
                target["volume"] += float(values.get("volume") or 0.0)
                target["amount"] += float(values.get("amount") or 0.0)
                target["stock_count"] = max(int(target["stock_count"]), int(values.get("stock_count") or 0))
        return industries, total_volume, total_amount

    current_week, current_week_market_volume, current_week_market_amount = aggregate_dates(current_week_dates)
    previous_week, _, _ = aggregate_dates(previous_week_dates)
    weekly_rows = _industry_period_ranking(
        current_week,
        previous_week,
        current_week_market_volume,
        current_week_market_amount,
    )

    daily_by_industry = {row["industry"]: row for row in daily_rows}
    weekly_by_industry = {row["industry"]: row for row in weekly_rows}
    comparison_rows = []
    current_sessions = max(1, len(current_week_dates))
    for industry in sorted(set(daily_by_industry) | set(weekly_by_industry)):
        daily = daily_by_industry.get(industry) or {}
        weekly = weekly_by_industry.get(industry) or {}
        daily_rank = int(daily["rank"]) if daily.get("rank") is not None else None
        weekly_rank = int(weekly["rank"]) if weekly.get("rank") is not None else None
        rank_gap = (weekly_rank - daily_rank) if daily_rank is not None and weekly_rank is not None else None
        weekly_average = float(weekly.get("volume") or 0.0) / current_sessions
        daily_volume = float(daily.get("volume") or 0.0)
        versus_average = _pct_change(daily_volume, weekly_average)
        if (rank_gap is not None and rank_gap >= 2 and (versus_average is None or versus_average >= 0)) or (versus_average is not None and versus_average >= 20):
            trend = "今日升温"
        elif (rank_gap is not None and rank_gap <= -2 and (versus_average is None or versus_average <= 0)) or (versus_average is not None and versus_average <= -20):
            trend = "今日降温"
        else:
            trend = "节奏一致"
        heat_score = float(rank_gap or 0) * 10.0 + max(-100.0, min(100.0, float(versus_average or 0.0))) / 10.0
        comparison_rows.append({
            "industry": industry,
            "trend": trend,
            "heat_score": round(heat_score, 4),
            "daily_rank": daily_rank,
            "weekly_rank": weekly_rank,
            "daily_vs_weekly_rank": rank_gap,
            "daily_volume": round(daily_volume, 4),
            "weekly_volume": round(float(weekly.get("volume") or 0.0), 4),
            "weekly_daily_average_volume": round(weekly_average, 4),
            "today_vs_weekly_average_pct": versus_average,
            "daily_market_share_pct": daily.get("market_share_pct"),
            "weekly_market_share_pct": weekly.get("market_share_pct"),
        })
    comparison_rows.sort(key=lambda row: (-float(row["heat_score"]), int(row["daily_rank"] or 10_000), row["industry"]))
    for index, row in enumerate(comparison_rows, start=1):
        row["comparison_rank"] = index

    latest_volume = float(latest_market.get("volume") or 0.0)
    unclassified_volume = float(latest_market.get("unclassified_volume") or 0.0)
    latest_stock_count = int(latest_market.get("stock_count") or 0)
    latest_unclassified_stock_count = int(latest_market.get("unclassified_stock_count") or 0)
    return {
        "ok": True,
        "generated_at": generated_at,
        "data_through": latest_date.isoformat(),
        "database_updated_at": database_updated_at,
        "coverage": {
            "enabled_stock_count": enabled_count,
            "classified_stock_count": len(classified_codes),
            "unclassified_stock_count": len(unclassified_codes),
            "classification_coverage_pct": round(100.0 * len(classified_codes) / enabled_count, 2) if enabled_count else None,
            "latest_data_stock_count": latest_stock_count,
            "latest_classified_stock_count": latest_stock_count - latest_unclassified_stock_count,
            "latest_unclassified_stock_count": latest_unclassified_stock_count,
            "latest_unclassified_volume": round(unclassified_volume, 4),
            "latest_unclassified_volume_share_pct": round(100.0 * unclassified_volume / latest_volume, 4) if latest_volume > 0 else None,
            "raw_latest_date": raw_latest_date.isoformat() if raw_latest_date else None,
            "raw_latest_stock_count": raw_latest_stock_count,
            "minimum_required_stock_count": minimum_required_stock_count,
            "incomplete_latest_skipped": bool(raw_latest_date and raw_latest_date > latest_date),
        },
        "daily": {
            "date": latest_date.isoformat(),
            "previous_date": previous_date.isoformat() if previous_date else None,
            "market_volume": round(latest_volume, 4),
            "market_amount": round(float(latest_market.get("amount") or 0.0), 4),
            "rows": daily_rows,
        },
        "weekly": {
            "start_date": current_week_dates[0].isoformat() if current_week_dates else None,
            "end_date": current_week_dates[-1].isoformat() if current_week_dates else None,
            "trading_dates": [value.isoformat() for value in current_week_dates],
            "previous_start_date": previous_week_dates[0].isoformat() if previous_week_dates else None,
            "previous_end_date": previous_week_dates[-1].isoformat() if previous_week_dates else None,
            "previous_trading_dates": [value.isoformat() for value in previous_week_dates],
            "current_session_count": len(current_week_dates),
            "previous_session_count": len(previous_week_dates),
            "market_volume": round(current_week_market_volume, 4),
            "market_amount": round(current_week_market_amount, 4),
            "rows": weekly_rows,
        },
        "comparison": {
            "default_view": "comparison",
            "rows": comparison_rows,
            "explanation": "默认按今日相对本周日均的升降温排列；同时比较今日行业名次与本周累计名次。",
        },
        "message": (
            f"最新原始交易日 {raw_latest_date.isoformat()} 仅覆盖 {raw_latest_stock_count}/{enabled_count} 只股票，"
            f"排行榜已回退到覆盖率合格的 {latest_date.isoformat()}。"
            if raw_latest_date and raw_latest_date > latest_date
            else "行业排行榜已按最新覆盖率合格的交易日重新计算。"
        ),
        "automation": "排行榜直接读取每日自动增量检查后的数据库；弹窗每次打开都会重新计算，已打开时也会在自动更新完成后刷新。",
        "methodology": {
            "unclassified": "未分类股票不参与行业名次，但仍计入全市场成交量、成交额和市场占比分母。",
            "weekly_comparison": "本周累计只与上一个有行情的交易周相同交易进度比较，避免用周初一两天直接对比完整五天。",
            "scope": "仅统计正式个股池中启用股票的真实历史日线；ETF不纳入行业排行榜。",
            "volume_unit": "不同数据源的原始成交量会先按成交额与收盘价核对，并统一换算成“手”后再排名。",
            "coverage_gate": "交易日个股覆盖率达到正式启用股票池的 80% 后才参与日榜、周榜和日周对比，避免把未下载完整的增量数据误判为全市场缩量。",
        },
        "units": {"volume": "手", "amount": "元"},
    }


def portfolio_trade_detail_payload(root: Path, db_path: Path, trade_id: str) -> dict:
    safe_trade_id = str(trade_id or "").strip()
    if not safe_trade_id:
        return {"ok": False, "status": 400, "error": "缺少模拟交易编号"}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_validation_schema(conn)
        found = conn.execute(
            "SELECT * FROM portfolio_simulated_trades WHERE trade_id = ?",
            (safe_trade_id,),
        ).fetchone()
        if found is None:
            return {"ok": False, "status": 404, "error": "未找到这笔模拟交易"}
        trade = dict(found)
        # 成交详情以这笔委托已经验证到的日期为上限；正式库不会越过共同
        # 行情日，测试库和盘中临时行情则仍能展示刚写入的真实标记日。
        business_date = (
            _date(trade.get("data_through"))
            or latest_common_market_date(db_path, root, fallback=dt.date.today())
        )
        history = _load_validation_history(
            conn, root, str(trade.get("asset_type") or "stock"), str(trade.get("symbol") or ""), business_date,
        )
        if not history.empty:
            history = history[history["trade_date"] <= business_date].copy()
        code = str(trade.get("symbol") or "").split(".")[0]
        spot_quote = None
        try:
            if str(trade.get("asset_type") or "stock").lower() == "etf":
                spot_quote = conn.execute("""
                    SELECT "最新价" AS current_price, "涨跌幅" AS change_pct,
                           "数据日期" AS quote_date, "更新时间" AS updated_at
                    FROM etf_spot
                    WHERE printf('%06d', CAST("代码" AS INTEGER)) = ?
                    LIMIT 1
                """, (code,)).fetchone()
            else:
                columns = _table_columns(conn, "stock_spot")
                select_fields = ", ".join((
                    _column_expr(columns, ("最新价", "zxj"), "current_price"),
                    _column_expr(columns, ("涨跌幅", "zdf"), "change_pct"),
                    _column_expr(columns, ("数据日期",), "quote_date"),
                    _column_expr(columns, ("更新时间",), "updated_at"),
                ))
                spot_quote = conn.execute(f"""
                    SELECT {select_fields}
                    FROM stock_spot
                    WHERE substr(code, -6) = ?
                       OR printf('%06d', CAST("代码" AS INTEGER)) = ?
                    LIMIT 1
                """, (code, code)).fetchone()
        except sqlite3.Error:
            spot_quote = None

    trade["status_label"] = STATUS_LABELS.get(str(trade.get("status") or ""), str(trade.get("status") or ""))
    trade["exit_reason_label"] = EXIT_REASON_LABELS.get(
        str(trade.get("exit_reason") or ""), str(trade.get("exit_reason") or ""),
    )
    candles: list[dict] = []
    if not history.empty:
        history = history.copy()
        history["change_pct"] = pd.to_numeric(history["close"], errors="coerce").pct_change() * 100.0
        focus = _date(trade.get("buy_start")) or _date(trade.get("recommendation_date"))
        visible = history
        if focus:
            indexes = history.index[history["trade_date"] >= focus].tolist()
            start_index = max(0, (indexes[0] if indexes else len(history) - 1) - 60)
            visible = history.iloc[start_index:]
        visible = visible.tail(120)
        for _, row in visible.iterrows():
            close = float(row["close"])
            change_pct = _float(row.get("change_pct"))
            candles.append({
                "date": row["trade_date"].isoformat(),
                "open": round(float(row["open"]), 4),
                "high": round(float(row["high"]), 4),
                "low": round(float(row["low"]), 4),
                "close": round(close, 4),
                "change_pct": round(change_pct, 4) if change_pct is not None else None,
            })
    quote = None
    if spot_quote is not None and _float(spot_quote["current_price"]) is not None:
        latest_history_date = history.iloc[-1]["trade_date"].isoformat() if not history.empty else None
        updated_at = str(spot_quote["updated_at"] or "")
        quote_date = str(spot_quote["quote_date"] or updated_at[:10] or "")
        if not quote_date and str(trade.get("asset_type") or "stock").lower() == "stock":
            spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
            if spot_path.exists():
                quote_date = dt.datetime.fromtimestamp(spot_path.stat().st_mtime).date().isoformat()
        quote = {
            "current_price": round(float(spot_quote["current_price"]), 4),
            "change_pct": round(float(_float(spot_quote["change_pct"], 0.0) or 0.0), 4),
            "quote_date": quote_date or latest_history_date or "",
            "updated_at": updated_at or None,
            "source": "实时行情",
            "history_through": latest_history_date,
            "candle_note": (
                "个股实时源缺少可靠开高低，今日未收盘行情只显示现价，不伪造当日K线。"
                if quote_date and latest_history_date and quote_date > latest_history_date
                and str(trade.get("asset_type") or "stock").lower() == "stock"
                else None
            ),
        }
    elif not history.empty:
        current_price = float(history.iloc[-1]["close"])
        previous_price = float(history.iloc[-2]["close"]) if len(history) > 1 else None
        change_pct = (current_price / previous_price - 1.0) * 100.0 if previous_price and previous_price > 0 else None
        quote = {
            "current_price": round(current_price, 4),
            "change_pct": round(change_pct, 4) if change_pct is not None else None,
            "quote_date": history.iloc[-1]["trade_date"].isoformat(),
            "updated_at": None,
            "source": "最新日线",
        }
    return {
        "ok": True,
        "trade": trade,
        "candles": candles,
        "quote": quote,
        "markers": {
            "recommended_buy": {
                "date": trade.get("buy_start") or trade.get("recommendation_date"),
                "price": trade.get("recommended_entry_price"),
            } if trade.get("recommended_entry_price") is not None else None,
            "recommended_sell": {
                "date": trade.get("sell_start") or trade.get("sell_end"),
                "price": trade.get("predicted_sell_price"),
            } if trade.get("predicted_sell_price") is not None else None,
            "stop_loss": {
                "date": trade.get("buy_start") or trade.get("recommendation_date"),
                "price": trade.get("stop_loss"),
            } if trade.get("stop_loss") is not None else None,
            "actual_buy": {
                "date": trade.get("actual_entry_date"),
                "price": trade.get("actual_entry_price"),
            } if trade.get("actual_entry_date") else None,
            "actual_sell": {
                "date": trade.get("actual_exit_date"),
                "price": trade.get("actual_exit_price"),
            } if trade.get("actual_exit_date") else None,
            # 兼容旧前端/测试，同时提供语义更明确的四类标记。
            "buy": {
                "date": trade.get("actual_entry_date"),
                "price": trade.get("actual_entry_price"),
            } if trade.get("actual_entry_date") else None,
            "sell": {
                "date": trade.get("actual_exit_date"),
                "price": trade.get("actual_exit_price"),
            } if trade.get("actual_exit_date") else None,
        },
    }
