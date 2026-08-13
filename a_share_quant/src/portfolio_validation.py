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
            row = conn.execute(
                """
                SELECT zxj AS close_price, zdf AS change_pct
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
        # 个股实时接口没有统一提供开高低和行情日期；文件更新时间可确认它属于哪一天。
        quote_date = None
        spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
        if spot_path.exists():
            quote_date = dt.datetime.fromtimestamp(spot_path.stat().st_mtime).date()
        if quote_date is None:
            quote_date = as_of_date
        change_pct = _float(values.get("change_pct"), 0.0) or 0.0
        previous_close = close / (1.0 + change_pct / 100.0) if change_pct > -100 else close
        open_price = previous_close
        high_price = max(previous_close, close)
        low_price = min(previous_close, close)

    if quote_date is None or quote_date > as_of_date:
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
) -> dict:
    """用已入库的真实日线更新所有模拟委托。"""
    cfg = load_backtest_config(root)
    as_of = as_of_date or dt.date.today()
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
            result = evaluate_recommendation(_trade_evaluation_row(trade), history_cache[key], as_of, cfg)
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


def _equity_curve(trades: list[dict]) -> list[dict]:
    completed = [row for row in trades if row.get("status") == "evaluated" and row.get("actual_exit_date")]
    if not completed:
        return []
    by_date: dict[str, list[dict]] = {}
    for row in completed:
        by_date.setdefault(str(row["actual_exit_date"]), []).append(row)
    levels = {"strategy": 100.0, "equal_weight": 100.0, "hs300": 100.0, "csi500": 100.0, "csi1000": 100.0}
    result = []
    for date in sorted(by_date):
        rows = by_date[date]
        weights = np.asarray([max(0.0, _float(row.get("target_weight_pct"), 0.0) or 0.0) for row in rows])
        if float(weights.sum()) <= 0:
            weights = np.ones(len(rows))
        weights = weights / weights.sum()
        strategy_values = np.asarray([_float(row.get("net_return_pct"), 0.0) or 0.0 for row in rows])
        period_returns = {
            "strategy": float(np.dot(weights, strategy_values)),
            "equal_weight": float(np.mean(strategy_values)),
        }
        for key in BENCHMARKS:
            values = [_float(row.get(f"benchmark_{key}_pct")) for row in rows]
            values = [value for value in values if value is not None]
            period_returns[key] = float(np.mean(values)) if values else 0.0
        for key, value in period_returns.items():
            levels[key] *= 1.0 + value / 100.0
        result.append({"date": date, **{key: round(value, 4) for key, value in levels.items()}})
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
    comparison = [{"key": "strategy", "label": "风控可执行组合", **_metrics(strategy_values, f"strategy:{algorithm}:{scope}")}]
    comparison.append({"key": "equal_weight", "label": "同批标的等权组合", **_metrics(strategy_values, f"equal:{algorithm}:{scope}")})
    for key, meta in BENCHMARKS.items():
        values = [float(row[f"benchmark_{key}_pct"]) for row in completed if _float(row.get(f"benchmark_{key}_pct")) is not None]
        comparison.append({"key": key, "label": meta["label"], "note": meta["note"], **_metrics(values, f"{key}:{algorithm}:{scope}")})
    counts = {key: 0 for key in STATUS_LABELS}
    for row in all_rows:
        status = str(row.get("status") or "pending")
        counts[status] = counts.get(status, 0) + 1
        row["status_label"] = STATUS_LABELS.get(status, status)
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
            "equity_curve": "按实际退出日结算，风控组合按目标仓位加权，等权组合对同批标的等权复利。",
            "benchmark": "基准使用真实可交易 ETF 代理，并与每笔交易使用相同的成交和退出日期。",
            "position_and_profit": "当前持仓总和按仍在持仓中的模拟交易目标仓位相加；盈利单数占比按收益大于0的交易笔数计算；总盈利收益率斜杠前为逐笔收益率直接加和，斜杠后为逐笔收益率乘目标仓位后的加权加和，‘含持仓’口径会把当前未实现收益一并计入。",
        },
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
        history = _load_validation_history(
            conn, root, str(trade.get("asset_type") or "stock"), str(trade.get("symbol") or ""), dt.date.today(),
        )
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
                spot_quote = conn.execute("""
                    SELECT COALESCE("最新价", zxj) AS current_price,
                           COALESCE("涨跌幅", zdf) AS change_pct,
                           NULL AS quote_date, NULL AS updated_at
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
        quote = {
            "current_price": round(float(spot_quote["current_price"]), 4),
            "change_pct": round(float(_float(spot_quote["change_pct"], 0.0) or 0.0), 4),
            "quote_date": str(spot_quote["quote_date"] or updated_at[:10] or latest_history_date or ""),
            "updated_at": updated_at or None,
            "source": "实时行情",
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
