from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import akshare as ak

from scripts.update_all_data import (
    ROOT,
    merge_update_summary,
    refresh_market_snapshots,
    refresh_trade_calendar,
    sync_database,
)
from src.incremental_update import latest_complete_trade_date
from src.quant_app import QuantApp
from src.runtime_paths import nonblocking_process_lock


def main() -> int:
    now = dt.datetime.now().replace(tzinfo=None)
    app = QuantApp()
    calendar, coverage, calendar_summary = refresh_trade_calendar(
        ak,
        now,
        root=ROOT,
        retry_cooldown_minutes=int(app.data_cfg.get("calendar_retry_cooldown_minutes", 30)),
    )
    target = latest_complete_trade_date(
        now,
        calendar,
        calendar_complete_through=coverage,
    )
    if not calendar or target not in set(calendar):
        print(f"snapshot_error={calendar_summary.get('error') or '无法确认交易日'}")
        return 1
    stocks, etfs, results = refresh_market_snapshots(
        ak,
        now,
        target,
        root=ROOT,
        retry_cooldown_minutes=int(app.data_cfg.get("snapshot_retry_cooldown_minutes", 30)),
        is_trading_day=now.date() in set(calendar),
    )
    changed_tables = set()
    if results.get("stock", {}).get("refreshed"):
        changed_tables.update({"stock_list", "stock_spot"})
    if results.get("etf", {}).get("refreshed"):
        changed_tables.update({"etf_list", "etf_spot"})
    counts = sync_database(changed_history_symbols={}, changed_tables=changed_tables)
    errors = [
        f"{asset} 行情快照检查失败：{item.get('error') or item.get('reason') or '未知错误'}"
        for asset, item in results.items()
        if not item.get("ok", False)
    ]
    merge_update_summary(
        counts=counts,
        target_trade_date=target.isoformat(),
        calendar=calendar_summary,
        snapshots=results,
        ok=not errors,
        errors=errors,
        warnings=[],
    )
    for asset, item in results.items():
        print(
            f"{asset}_snapshot_status={item.get('status')};rows={item.get('rows', 0)};"
            f"bucket={item.get('bucket')};error={item.get('error', '')}"
        )
    print(f"stock_spot_rows={counts.get('stock_spot', len(stocks))}")
    print(f"etf_spot_rows={counts.get('etf_spot', len(etfs))}")
    return 0 if all(item.get("ok", False) for item in results.values()) else 1


if __name__ == "__main__":
    with nonblocking_process_lock(ROOT / "data" / "runtime" / "data_update.lock") as acquired:
        if not acquired:
            print("snapshot_skipped=another_update_process_running")
            raise SystemExit(0)
        raise SystemExit(main())
