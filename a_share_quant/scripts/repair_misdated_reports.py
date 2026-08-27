from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dashboard_server import (
    DB_PATH,
    ROOT,
    generate_all_reports,
    refresh_portfolio_validation_after_reports,
)
from src.business_dates import latest_common_market_date


def repair() -> dict:
    business_date = latest_common_market_date(DB_PATH, ROOT)
    invalid_runs: list[dict] = []
    paths: set[str] = set()
    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT r.run_id, r.report_date, r.period, r.algorithm_key, r.report_path,
                   COUNT(i.symbol) AS item_count, MAX(date(i.data_trade_date)) AS max_data_date
            FROM recommendation_runs r
            LEFT JOIN recommendation_items i ON i.run_id = r.run_id
            WHERE r.status = 'complete' AND date(r.report_date) > ?
            GROUP BY r.run_id
            ORDER BY r.created_at
        """, (business_date.isoformat(),)).fetchall()
        for row in rows:
            max_data_date = str(row["max_data_date"] or "")
            if max_data_date and max_data_date > business_date.isoformat():
                continue
            item = dict(row)
            invalid_runs.append(item)
            if str(row["report_path"] or "").strip():
                paths.add(str(row["report_path"]))
        if invalid_runs:
            placeholders = ",".join("?" for _ in invalid_runs)
            conn.execute(
                f"UPDATE recommendation_runs SET status = 'invalid_date' WHERE run_id IN ({placeholders})",
                [row["run_id"] for row in invalid_runs],
            )

    archive_dir = ROOT / "data" / "reports" / "invalid_date" / business_date.isoformat()
    archived: list[str] = []
    for relative in sorted(paths):
        source = ROOT / relative
        if not source.exists() or not source.is_file():
            continue
        target = archive_dir / source.parent.name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        shutil.move(str(source), str(target))
        archived.append(target.relative_to(ROOT).as_posix())

    reports = generate_all_reports(
        task_id=f"repair-report-date-{business_date.isoformat()}",
        source="repair",
        detail_prefix=f"修复错误跨日标签，统一使用实际行情日期 {business_date.isoformat()}",
        report_date=business_date,
    )
    portfolio = refresh_portfolio_validation_after_reports(
        ROOT,
        DB_PATH,
        report_result=reports,
        task_id=f"repair-report-date-{business_date.isoformat()}:portfolio",
        source="repair",
    )
    return {
        "ok": bool(reports.get("ok")) and bool(portfolio.get("ok")),
        "business_date": business_date.isoformat(),
        "invalidated_runs": len(invalid_runs),
        "archived_files": archived,
        "reports": {
            "generated": reports.get("generated", 0),
            "failed": reports.get("failed", 0),
            "skipped": reports.get("skipped", 0),
        },
        "portfolio": portfolio,
    }


if __name__ == "__main__":
    print(json.dumps(repair(), ensure_ascii=False, indent=2, default=str))
