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
    "pending": "等待成交",
    "open": "持仓中",
    "evaluated": "已完成",
    "not_filled": "未成交",
    "no_data": "缺少行情",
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
            benchmark_hs300_pct REAL,
            benchmark_csi500_pct REAL,
            benchmark_csi1000_pct REAL,
            updated_at TEXT,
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


def register_portfolio_trades(conn: sqlite3.Connection, payload: dict, decision_id: str) -> int:
    """把当日组合入选标的固化为模拟委托；重复刷新不会重复建仓。"""
    ensure_portfolio_validation_schema(conn)
    now = dt.datetime.now().isoformat(timespec="seconds")
    inserted = 0
    for item in payload.get("selected_items", []):
        identity = f"{decision_id}|{item.get('symbol', '')}"
        trade_id = "sim_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        cursor = conn.execute("""
            INSERT OR IGNORE INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type, industry,
                target_weight_pct, recommended_entry_price, stop_loss, invalid_price,
                predicted_sell_price, buy_start, buy_end, sell_start, sell_end,
                valid_until, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
        """, (
            trade_id, decision_id, now, payload.get("as_of_date"), payload.get("scope"),
            payload.get("algorithm_key"), payload.get("algorithm_label"), item.get("symbol"),
            item.get("name"), item.get("asset_type") or "stock", item.get("industry"),
            item.get("target_weight_pct") or 0.0, item.get("entry_price"), item.get("stop_loss"),
            item.get("invalid_price"), item.get("predicted_sell_price"), item.get("buy_start"),
            item.get("buy_end"), item.get("sell_start"), item.get("sell_end"),
            item.get("valid_until"), now,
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
            "SELECT * FROM portfolio_simulated_trades ORDER BY recommendation_date, trade_id"
        ).fetchall()]
        history_cache: dict[tuple[str, str], pd.DataFrame] = {}
        benchmark_cache = {
            key: _load_history(conn, root, meta["asset_type"], meta["symbol"])
            for key, meta in BENCHMARKS.items()
        }
        processed = changed = newly_completed = 0
        data_dates: list[dt.date] = []
        for trade in trades:
            key = (str(trade.get("asset_type") or "stock"), str(trade.get("symbol") or ""))
            if key not in history_cache:
                history_cache[key] = _load_history(conn, root, *key)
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


def _metrics(values: list[float], seed_key: str) -> dict:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    count = len(clean)
    if not clean:
        return {
            "completed_count": 0, "average_return_pct": None, "ci95_low_pct": None,
            "ci95_high_pct": None, "median_return_pct": None, "worst_10pct_return_pct": None,
            "max_consecutive_losses": 0, "win_rate": None, "compounded_return_pct": None,
        }
    low, high = _confidence_interval(clean, seed_key)
    tail_size = max(1, int(math.ceil(count * 0.10)))
    compounded = (float(np.prod(1.0 + np.asarray(clean) / 100.0)) - 1.0) * 100.0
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
) -> dict:
    safe_page = max(1, int(page or 1))
    safe_size = max(10, min(100, int(page_size or 20)))
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_portfolio_validation_schema(conn)
        conditions, params = [], []
        if algorithm:
            conditions.append("algorithm_key = ?")
            params.append(str(algorithm))
        if scope:
            conditions.append("scope = ?")
            params.append(str(scope))
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        all_rows = [dict(row) for row in conn.execute(
            f"SELECT * FROM portfolio_simulated_trades{where} ORDER BY recommendation_date, trade_id", params
        ).fetchall()]
        latest = conn.execute(
            "SELECT * FROM portfolio_validation_updates ORDER BY created_at DESC, update_id DESC LIMIT 1"
        ).fetchone()
    completed = [row for row in all_rows if row.get("status") == "evaluated" and _float(row.get("net_return_pct")) is not None]
    completed.sort(key=lambda row: (str(row.get("actual_exit_date") or ""), str(row.get("trade_id") or "")))
    strategy_values = [float(row["net_return_pct"]) for row in completed]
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
        "filters": {"algorithm": algorithm, "scope": scope},
        "summary": {
            "trade_count": total,
            "completed_count": counts.get("evaluated", 0),
            "open_count": counts.get("open", 0),
            "pending_count": counts.get("pending", 0),
            "not_filled_count": counts.get("not_filled", 0),
            "no_data_count": counts.get("no_data", 0),
            **_metrics(strategy_values, f"summary:{algorithm}:{scope}"),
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
        },
    }
