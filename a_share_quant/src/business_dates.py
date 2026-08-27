from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path


def _date(value) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value or "")[:10])
    except (TypeError, ValueError):
        return None


def latest_common_market_date(
    db_path: Path,
    root: Path | None = None,
    *,
    today: dt.date | None = None,
    fallback: dt.date | None = None,
) -> dt.date:
    """返回本地股票和 ETF 日线共同覆盖的最新业务日期。"""
    current = today or dt.date.today()
    maxima: list[dt.date] = []
    selected_db = Path(db_path)
    if selected_db.exists():
        try:
            with sqlite3.connect(selected_db, timeout=10) as conn:
                tables = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                for table in ("stock_hist", "etf_hist"):
                    if table not in tables:
                        continue
                    row = conn.execute(
                        f"SELECT MAX(date(trade_date)) FROM {table} WHERE date(trade_date) <= ?",
                        (current.isoformat(),),
                    ).fetchone()
                    parsed = _date(row[0] if row else None)
                    if parsed is not None:
                        maxima.append(parsed)
        except sqlite3.Error:
            maxima = []
    if maxima:
        # 报告同时使用股票和 ETF 时，以两类行情共同覆盖日为准，避免混用日期。
        return min(maxima)

    if root is not None:
        summary_path = Path(root) / "data" / "data_update_summary.json"
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            target = _date(payload.get("target_trade_date"))
            if target is not None and target <= current:
                return target
        except (OSError, ValueError, TypeError):
            pass
    return fallback or current
