from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"
sys.path.insert(0, str(ROOT))

from src.business_dates import latest_common_market_date
from src.portfolio_validation import update_portfolio_validation


def _status_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        str(row[0]): int(row[1])
        for row in conn.execute(
            """
            SELECT status, COUNT(*)
            FROM portfolio_simulated_trades
            WHERE COALESCE(is_superseded, 0) = 0
            GROUP BY status
            ORDER BY status
            """
        )
    }


def repair() -> dict:
    business_date = latest_common_market_date(DB_PATH, ROOT)
    marker = f"cleanup_historical_backfill_{dt.datetime.now():%Y%m%dT%H%M%S}"
    backup_dir = DB_PATH.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"quant_data_before_validation_cleanup_{dt.datetime.now():%Y%m%d_%H%M%S}.sqlite"

    # SQLite's backup API includes committed WAL content and produces a consistent recovery copy.
    with sqlite3.connect(DB_PATH, timeout=60) as source, sqlite3.connect(backup_path) as target:
        source.backup(target)

    with sqlite3.connect(DB_PATH, timeout=60) as conn:
        before = _status_counts(conn)
        contaminated = conn.execute(
            """
            SELECT trade_id
            FROM portfolio_simulated_trades
            WHERE COALESCE(is_superseded, 0) = 0
              AND (
                    (created_at >= '2026-08-27T07:00:00' AND recommendation_date < ?)
                    OR recommendation_date > ?
              )
            ORDER BY recommendation_date, trade_id
            """,
            (business_date.isoformat(), business_date.isoformat()),
        ).fetchall()
        now = dt.datetime.now().isoformat(timespec="microseconds")
        conn.execute(
            """
            UPDATE portfolio_simulated_trades
            SET is_superseded = 1,
                superseded_by_trade_id = ?,
                updated_at = ?
            WHERE COALESCE(is_superseded, 0) = 0
              AND (
                    (created_at >= '2026-08-27T07:00:00' AND recommendation_date < ?)
                    OR recommendation_date > ?
              )
            """,
            (marker, now, business_date.isoformat(), business_date.isoformat()),
        )

    validation = update_portfolio_validation(ROOT, DB_PATH, business_date)

    with sqlite3.connect(DB_PATH, timeout=60) as conn:
        conn.row_factory = sqlite3.Row
        after = _status_counts(conn)
        active_total = sum(after.values())
        future_dates = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM portfolio_simulated_trades
                WHERE COALESCE(is_superseded, 0) = 0 AND recommendation_date > ?
                """,
                (business_date.isoformat(),),
            ).fetchone()[0]
        )
        duplicate_cycles = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT cycle_key
                    FROM portfolio_simulated_trades
                    WHERE COALESCE(is_superseded, 0) = 0 AND cycle_key IS NOT NULL
                    GROUP BY cycle_key HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]
        )
        date_anomalies = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM portfolio_simulated_trades
                WHERE COALESCE(is_superseded, 0) = 0
                  AND (
                        (actual_entry_date IS NOT NULL AND
                         (actual_entry_date < buy_start OR actual_entry_date > buy_end))
                     OR (actual_exit_date IS NOT NULL AND actual_entry_date IS NOT NULL AND
                         actual_exit_date < actual_entry_date)
                     OR data_through > ?
                  )
                """,
                (business_date.isoformat(),),
            ).fetchone()[0]
        )
        latest_update = conn.execute(
            """
            SELECT as_of_date, data_through, processed_trades, changed_trades, newly_completed
            FROM portfolio_validation_updates ORDER BY created_at DESC LIMIT 1
            """
        ).fetchone()

    return {
        "business_date": business_date.isoformat(),
        "backup_path": str(backup_path),
        "audit_marker": marker,
        "superseded_count": len(contaminated),
        "before": before,
        "after": after,
        "active_total": active_total,
        "future_recommendation_dates": future_dates,
        "duplicate_active_cycles": duplicate_cycles,
        "date_anomalies": date_anomalies,
        "validation": validation,
        "latest_update": dict(latest_update) if latest_update else None,
    }


if __name__ == "__main__":
    print(json.dumps(repair(), ensure_ascii=False, indent=2))
