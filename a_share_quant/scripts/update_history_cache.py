import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.update_all_data import ROOT, merge_update_summary, run_incremental_history_and_aux, sync_database
from src.runtime_paths import nonblocking_process_lock


if __name__ == "__main__":
    with nonblocking_process_lock(ROOT / "data" / "runtime" / "data_update.lock") as acquired:
        if not acquired:
            print("incremental_update_skipped=another_update_process_running")
            raise SystemExit(0)
        result = run_incremental_history_and_aux(include_aux=False)
        if not result.get("ok", True) and result.get("blocked_reason") == "trade_calendar_unavailable":
            for error in result.get("errors") or ["无法确认最近交易日，本轮未继续检查。"]:
                print(f"incremental_update_error={error}")
            raise SystemExit(1)
        changed = {
            asset_type: list(result["history"].get(asset_type, {}).get("changed_symbols") or [])
            for asset_type in ("stock", "etf")
        }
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
            f"source_lag={item.get('source_lag', 0)};"
            f"failed={item.get('failed', 0)};deferred={item.get('deferred', 0)}"
        )
        has_error = has_error or bool(int(item.get("failed") or 0))
    warnings = []
    for asset_type in ("stock", "etf"):
        item = result["incremental_summary"].get(f"{asset_type}_history", {})
        if int(item.get("source_lag") or 0):
            warnings.append(
                f"{asset_type} 数据源暂未发布目标交易日，"
                f"{int(item.get('source_lag') or 0)} 个标的等待下一批更新"
            )
        if int(item.get("deferred") or 0):
            warnings.append(
                f"{asset_type} 有 {int(item.get('deferred') or 0)} 个标的连接中断，已保留旧缓存并安排后续重试"
            )
        if int(item.get("skipped_retry_cooldown") or 0):
            warnings.append(
                f"{asset_type} 有 {int(item.get('skipped_retry_cooldown') or 0)} 个标的处于失败冷却期，等待下一轮重试"
            )
    merge_update_summary(
        counts=db_counts,
        target_trade_date=result.get("target_trade_date", ""),
        calendar=result.get("calendar", {}),
        incremental_summary=result.get("incremental_summary", {}),
        ok=not has_error,
        errors=list(result.get("errors") or []),
        warnings=warnings,
    )
    print(f"target_trade_date={result.get('target_trade_date', '')}")
    print(f"db_stock_hist_rows={db_counts.get('stock_hist', 0)}")
    print(f"db_etf_hist_rows={db_counts.get('etf_hist', 0)}")
    if has_error:
        raise SystemExit(1)
