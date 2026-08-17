import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.update_all_data import run_incremental_history_and_aux, sync_database


if __name__ == "__main__":
    result = run_incremental_history_and_aux(include_aux=False)
    if not result.get("ok", True) and result.get("blocked_reason") == "trade_calendar_unavailable":
        for error in result.get("errors") or ["无法确认最近交易日，本轮未继续检查。"]:
            print(f"incremental_update_error={error}")
        raise SystemExit(1)
    changed = {
        asset_type: list(result["history"].get(asset_type, {}).get("changed_symbols") or [])
        for asset_type in ("stock", "etf")
    }
    # 历史专用入口不重写名单、快照和辅助小表。缺表时数据库同步器仍会
    # 从现有本地缓存完成首次初始化。
    db_counts = sync_database(changed, result.get("universes") or {}, changed_tables=set())

    has_error = not result.get("ok", True)
    for error in result.get("errors") or []:
        print(f"incremental_update_error={error}")
    for asset_type in ("stock", "etf"):
        item = result["incremental_summary"].get(f"{asset_type}_history", {})
        print(
            f"{asset_type}_history_checked={item.get('total', 0)};"
            f"planned={item.get('planned_requests', 0)};"
            f"already_current={item.get('already_current', 0)};"
            f"updated={item.get('updated', 0)};"
            f"failed={item.get('failed', 0)}"
        )
        has_error = has_error or bool(
            int(item.get("failed") or 0)
            or int(item.get("incomplete") or 0)
            or int(item.get("skipped_retry_cooldown") or 0)
            or int(item.get("skipped_checked_incomplete") or 0)
        )
    print(f"target_trade_date={result.get('target_trade_date', '')}")
    print(f"db_stock_hist_rows={db_counts.get('stock_hist', 0)}")
    print(f"db_etf_hist_rows={db_counts.get('etf_hist', 0)}")
    if has_error:
        raise SystemExit(1)
