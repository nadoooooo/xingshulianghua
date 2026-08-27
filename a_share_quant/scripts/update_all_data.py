import datetime as dt
import json
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.update_universe_lists import update_etfs, update_stocks, write_markdown
from src.incremental_update import (
    latest_complete_trade_date,
    latest_frame_date,
    parse_date_value,
    plan_history_updates,
    read_json,
    snapshot_bucket,
    snapshot_refresh_needed,
    write_json,
)
from src.quant_app import (
    DATABASE_DISPLAY_NAME,
    DEFAULT_REPORT_TITLE,
    PLATFORM_NAME,
    QuantApp,
    _normalize_code,
)
from src.multi_timeframe_strategy import refresh_fundamental_cache
from src.runtime_paths import nonblocking_process_lock
from src.symbols import is_beijing_stock


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"


def configure_network_for_update() -> None:
    """清除失效代理，并给 AkShare 的 requests 调用设置硬超时。"""
    proxy_keys = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
    for key in proxy_keys:
        value = str(os.environ.get(key) or "").strip()
        if re.search(r"(?:127\.0\.0\.1|localhost):9(?:\D|$)", value, re.IGNORECASE):
            os.environ.pop(key, None)
    try:
        import requests
    except Exception:
        return
    request = requests.sessions.Session.request
    if getattr(request, "_lianghua_timeout_wrapper", False):
        return

    def bounded_request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", (8, 20))
        return request(self, method, url, **kwargs)

    bounded_request._lianghua_timeout_wrapper = True
    requests.sessions.Session.request = bounded_request


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"code": str})


def _state_datetime(value) -> dt.datetime | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    result = parsed.to_pydatetime()
    return result.replace(tzinfo=None) if result.tzinfo else result


def refresh_trade_calendar(
    ak,
    now: dt.datetime,
    *,
    root: Path = ROOT,
    retry_cooldown_minutes: int = 30,
) -> tuple[list[dt.date], dt.date | None, dict]:
    """按覆盖范围维护交易日历；源接口不支持日期参数时每天最多检查一次。"""
    calendar_path = root / "data" / "cache" / "calendar" / "trade_dates.csv"
    state_path = root / "data" / "cache" / "update_meta" / "trade_calendar.json"
    state = read_json(state_path)
    cached = read_csv(calendar_path)
    date_column = next(
        (column for column in ("trade_date", "日期", "date") if column in cached.columns),
        None,
    )
    dates = sorted({
        value
        for raw in (cached[date_column].tolist() if date_column else [])
        if (value := parse_date_value(raw)) is not None
    })
    coverage = parse_date_value(state.get("last_checked_through"))
    latest = dates[-1] if dates else None
    candidate = now.date()
    summary = {
        "status": "",
        "source_mode": "source_full_series_cached",
        "latest_available": latest.isoformat() if latest else "",
        "last_checked_through": coverage.isoformat() if coverage else "",
        "rows": len(dates),
        "error": "",
    }
    if (latest is not None and latest >= candidate) or (coverage is not None and coverage >= candidate):
        summary["status"] = "skipped_current"
        return dates, coverage, summary

    attempted_at = _state_datetime(state.get("last_attempted_at"))
    if (
        state.get("last_error")
        and parse_date_value(state.get("last_attempted_target")) == candidate
        and attempted_at is not None
        and now.replace(tzinfo=None) - attempted_at
        < dt.timedelta(minutes=max(0, int(retry_cooldown_minutes)))
    ):
        summary.update({"status": "skipped_retry_cooldown", "error": str(state.get("last_error"))})
        return dates, coverage, summary

    now_text = now.replace(tzinfo=None).isoformat(timespec="seconds")
    state.update({
        "last_attempted_at": now_text,
        "last_attempted_target": candidate.isoformat(),
        "source_mode": "source_full_series_cached",
    })
    try:
        if ak is None or not hasattr(ak, "tool_trade_date_hist_sina"):
            raise RuntimeError("AkShare.tool_trade_date_hist_sina unavailable")
        incoming = ak.tool_trade_date_hist_sina()
        if not isinstance(incoming, pd.DataFrame):
            raise TypeError(f"invalid response type {type(incoming).__name__}")
        incoming_column = next(
            (column for column in ("trade_date", "日期", "date") if column in incoming.columns),
            None,
        )
        if incoming_column is None:
            raise ValueError("trade calendar response has no date column")
        incoming_dates = {
            value for raw in incoming[incoming_column].tolist()
            if (value := parse_date_value(raw)) is not None
        }
        if not incoming_dates:
            raise ValueError("trade calendar response is empty")
        dates = sorted(set(dates) | incoming_dates)
        calendar_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"trade_date": [value.isoformat() for value in dates]}).to_csv(
            calendar_path, index=False, encoding="utf-8-sig"
        )
        coverage = candidate
        state.update({
            "last_checked_at": now_text,
            "last_checked_through": candidate.isoformat(),
            "latest_available": dates[-1].isoformat(),
            "rows": len(dates),
            "last_error": "",
        })
        summary.update({
            "status": "updated",
            "latest_available": dates[-1].isoformat(),
            "last_checked_through": candidate.isoformat(),
            "rows": len(dates),
        })
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        state.update({"last_error": error})
        summary.update({"status": "failed", "error": error})
    write_json(state_path, state)
    return dates, coverage, summary


def refresh_market_snapshots(
    ak,
    now: dt.datetime,
    target_trade_date: dt.date,
    *,
    root: Path = ROOT,
    retry_cooldown_minutes: int = 30,
    is_trading_day: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """全市场快照源不支持逐标的增量，因此按收盘时间桶去重。"""
    bucket = snapshot_bucket(now, target_trade_date, is_trading_day=is_trading_day)
    state_path = root / "data" / "cache" / "update_meta" / "snapshots.json"
    state = read_json(state_path)
    components = state.get("components") if isinstance(state.get("components"), dict) else {}
    specs = {
        "stock": {
            "cache": root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv",
            "list": root / "lists" / "stocks.csv",
            "loader": lambda: update_stocks(ak, root, require_fresh_snapshot=True),
        },
        "etf": {
            "cache": root / "data" / "cache" / "spot" / "fund_etf_spot_em.csv",
            "list": root / "lists" / "etfs.csv",
            "loader": lambda: update_etfs(ak, root, require_fresh_snapshot=True),
        },
    }
    frames: dict[str, pd.DataFrame] = {}
    results: dict[str, dict] = {}
    refreshed_any = False
    current = now.replace(tzinfo=None)
    for key, spec in specs.items():
        component_state = components.get(key) if isinstance(components.get(key), dict) else {}
        needed, reason = snapshot_refresh_needed(spec["cache"], {key: component_state}, key, bucket, now)
        if not spec["list"].exists():
            needed, reason = True, "list_missing"
        attempted_at = _state_datetime(component_state.get("last_attempted_at"))
        if (
            needed
            and component_state.get("last_error")
            and component_state.get("last_attempted_bucket") == bucket
            and attempted_at is not None
            and current - attempted_at < dt.timedelta(minutes=max(0, int(retry_cooldown_minutes)))
        ):
            needed = False
            reason = "retry_cooldown"

        if not needed:
            frame = read_csv(spec["list"])
            frames[key] = frame
            if reason == "cache_already_covers_bucket":
                component_state.update({
                    "last_success_bucket": bucket,
                    "last_success_at": file_mtime(spec["cache"]),
                    "last_error": "",
                })
            results[key] = {
                "ok": reason != "retry_cooldown",
                "status": "skipped_retry_cooldown" if reason == "retry_cooldown" else "skipped_current_bucket",
                "refreshed": False,
                "rows": int(len(frame)),
                "bucket": bucket,
                "reason": reason,
                "error": str(component_state.get("last_error") or "") if reason == "retry_cooldown" else "",
                "source_mode": "full_snapshot_once_per_bucket",
            }
            components[key] = component_state
            continue

        now_text = current.isoformat(timespec="seconds")
        component_state.update({
            "last_attempted_at": now_text,
            "last_attempted_bucket": bucket,
        })
        try:
            frame = spec["loader"]()
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                raise ValueError("snapshot response produced no active rows")
            frames[key] = frame
            refreshed_any = True
            component_state.update({
                "last_success_at": now_text,
                "last_success_bucket": bucket,
                "last_result_rows": int(len(frame)),
                "last_error": "",
            })
            results[key] = {
                "ok": True,
                "status": "updated",
                "refreshed": True,
                "rows": int(len(frame)),
                "bucket": bucket,
                "reason": "new_bucket",
                "error": "",
                "source_mode": "full_snapshot_once_per_bucket",
            }
        except Exception as exc:
            frame = read_csv(spec["list"])
            frames[key] = frame
            error = f"{type(exc).__name__}: {exc}"
            component_state.update({"last_result_rows": 0, "last_error": error})
            results[key] = {
                "ok": False,
                "status": "failed",
                "refreshed": False,
                "rows": int(len(frame)),
                "bucket": bucket,
                "reason": "snapshot_request_failed",
                "error": error,
                "source_mode": "full_snapshot_once_per_bucket",
            }
        components[key] = component_state

    state.update({
        "updated_at": current.isoformat(timespec="seconds"),
        "bucket": bucket,
        "components": components,
    })
    write_json(state_path, state)
    stocks = frames.get("stock", pd.DataFrame())
    etfs = frames.get("etf", pd.DataFrame())
    if refreshed_any and not stocks.empty and not etfs.empty:
        write_markdown(stocks, etfs, root)
    return stocks, etfs, results


def normalize_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype(str)
        elif out[col].dtype == "object":
            out[col] = out[col].map(lambda x: str(x) if isinstance(x, Path) else x)
    return out


def write_table(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> int:
    # 接口失败或缓存尚未建立时，绝不能用空结果清掉数据库里的有效数据。
    if not isinstance(df, pd.DataFrame) or df.empty:
        if _table_exists(conn, name):
            return int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        return 0
    clean = normalize_for_sql(df)
    clean.to_sql(name, conn, if_exists="replace", index=False)
    return len(clean)


def _history_paths(folder: Path, symbols: list[str] | None = None) -> list[Path]:
    if not folder.exists():
        return []
    if symbols is None:
        return sorted(folder.glob("*.csv"))
    paths = []
    for symbol in dict.fromkeys(str(value) for value in symbols if str(value).strip()):
        safe = symbol.replace("/", "_").replace(".", "_")
        path = folder / f"{safe}.csv"
        if path.exists():
            paths.append(path)
    return sorted(paths)


def history_folder_to_frame(folder: Path, symbols: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for path in _history_paths(folder, symbols):
        df = history_file_to_frame(path)
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def history_file_to_frame(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
    if df.empty or "trade_date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df.insert(0, "symbol", path.stem.replace("_", "."))
    dates = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df[dates.notna()].copy()
    df["trade_date"] = dates[dates.notna()].dt.strftime("%Y-%m-%d")
    return df


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def sync_history_table(
    conn: sqlite3.Connection,
    name: str,
    folder: Path,
    overlap_days: int = 30,
    changed_symbols: list[str] | None = None,
    active_symbols: list[str] | None = None,
) -> int:
    """只同步本轮发生变化的标的；首次建库或字段变化时导入当前启用名单。"""
    table_exists = _table_exists(conn, name)
    if changed_symbols is not None and not changed_symbols and table_exists:
        total = int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        print(f"{name}_sync_mode=skipped_no_history_change;total_rows={total}")
        return total

    if not table_exists and active_symbols is not None:
        # 首次建表必须导入当前启用名单，即使本轮没有历史文件发生变化。
        paths = _history_paths(folder, active_symbols)
    elif changed_symbols is None:
        # 兼容旧调用：未提供变化名单时执行一次本地全目录同步。
        paths = _history_paths(folder)
    else:
        paths = _history_paths(folder, changed_symbols)
    if not paths:
        return int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]) if table_exists else 0

    sample = next((frame for path in paths if not (frame := history_file_to_frame(path)).empty), pd.DataFrame())
    if sample.empty:
        return int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]) if _table_exists(conn, name) else 0
    expected_columns = list(sample.columns)
    current_columns = [row[1] for row in conn.execute(f"PRAGMA table_info({name})").fetchall()] if table_exists else []
    if current_columns != expected_columns:
        import_symbols = active_symbols if active_symbols is not None else None
        count = write_table(conn, name, history_folder_to_frame(folder, import_symbols))
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_symbol_trade_date ON {name}(symbol, trade_date)")
        print(f"{name}_sync_mode=initial_active_import;rows={count}")
        return count

    existing = {
        str(row[0]): {"min": str(row[1] or ""), "max": str(row[2] or "")}
        for row in conn.execute(
            f"SELECT symbol, MIN(trade_date), MAX(trade_date) FROM {name} GROUP BY symbol"
        ).fetchall()
    }
    delete_ranges: list[tuple[str, str]] = []
    replace_symbols: list[tuple[str]] = []
    pending: list[pd.DataFrame] = []
    for path in paths:
        frame = history_file_to_frame(path)
        if frame.empty:
            continue
        symbol = str(frame.iloc[0]["symbol"])
        dates = pd.to_datetime(frame["trade_date"], errors="coerce")
        file_min = dates.min()
        state = existing.get(symbol)
        if not state or pd.isna(file_min):
            if state:
                replace_symbols.append((symbol,))
            pending.append(frame)
            continue
        db_min = pd.to_datetime(state.get("min"), errors="coerce")
        db_max = pd.to_datetime(state.get("max"), errors="coerce")
        if pd.isna(db_min) or pd.isna(db_max) or file_min < db_min:
            replace_symbols.append((symbol,))
            pending.append(frame)
            continue
        cutoff = (db_max - pd.Timedelta(days=max(1, int(overlap_days)))).strftime("%Y-%m-%d")
        recent = frame[frame["trade_date"] >= cutoff].copy()
        delete_ranges.append((symbol, cutoff))
        if not recent.empty:
            pending.append(recent)

    if replace_symbols:
        conn.executemany(f"DELETE FROM {name} WHERE symbol = ?", replace_symbols)
    if delete_ranges:
        conn.executemany(f"DELETE FROM {name} WHERE symbol = ? AND trade_date >= ?", delete_ranges)
    changed_rows = 0
    if pending:
        updates = normalize_for_sql(pd.concat(pending, ignore_index=True))
        changed_rows = int(len(updates))
        updates.to_sql(name, conn, if_exists="append", index=False, chunksize=10000)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_symbol_trade_date ON {name}(symbol, trade_date)")
    total = int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
    print(f"{name}_sync_mode=incremental;changed_rows={changed_rows};total_rows={total}")
    return total


def _update_history_batch(app: QuantApp, symbols: list[str], asset_type: str) -> int:
    loader = app._get_etf_hist if asset_type == "etf" else app._get_stock_hist
    workers = max(1, min(32, int(app.data_cfg.get("data_update_workers", 8))))
    completed = 0
    success = 0
    target_day = app._history_start_day()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"{asset_type}-history") as executor:
        futures = {executor.submit(loader, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            completed += 1
            try:
                hist = future.result()
                coverage_ok = app._history_range_was_requested(asset_type, str(futures[future]), target_day)
                if isinstance(hist, pd.DataFrame) and not hist.empty and coverage_ok:
                    success += 1
                elif isinstance(hist, pd.DataFrame) and not hist.empty:
                    print(f"{asset_type}_history_incomplete={futures[future]}:missing_full_range_source_confirmation")
            except Exception as exc:
                print(f"{asset_type}_history_error={futures[future]}:{type(exc).__name__}:{exc}")
            if completed % 50 == 0 or completed == len(symbols):
                print(f"{asset_type}_history_progress={completed}/{len(symbols)} success={success}")
    return success


def _update_history_assets(app: QuantApp, plans: dict[str, dict]) -> dict[str, dict]:
    """只执行计划器选中的标的，并记录真实更新、空检查和失败结果。"""
    workers = max(1, min(32, int(app.data_cfg.get("data_update_workers", 8))))
    requested_start = app._history_start_day()
    target_end = app._data_target_day()
    results: dict[str, dict] = {}
    for asset_type, plan in plans.items():
        results[asset_type] = {
            "planned_requests": int(plan.get("planned_requests") or 0),
            "processed": 0,
            "updated": 0,
            "checked_no_rows": 0,
            "checked_no_history": 0,
                    "failed": 0,
                    "deferred": 0,
                    "incomplete": 0,
            "source_lag": 0,
            "ready_after": 0,
            "changed_symbols": [],
            "details": [],
        }

    def load(asset_type: str, symbol: str) -> tuple[str, str, pd.DataFrame, dict, dict]:
        before = app._read_history_coverage(asset_type, symbol)
        loader = app._get_etf_hist if asset_type == "etf" else app._get_stock_hist
        frame = loader(symbol)
        after = app._read_history_coverage(asset_type, symbol)
        return asset_type, symbol, frame, before, after

    selected = [
        (asset_type, symbol)
        for asset_type, plan in plans.items()
        for symbol in plan.get("selected_symbols", [])
    ]
    planned_modes = {
        (asset_type, str(item.get("symbol") or "")): str(item.get("mode") or "")
        for asset_type, plan in plans.items()
        for item in plan.get("details", [])
    }
    if not selected:
        return results

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="history-increment") as executor:
        futures = {
            executor.submit(load, asset_type, symbol): (asset_type, symbol)
            for asset_type, symbol in selected
        }
        for future in as_completed(futures):
            asset_type, symbol = futures[future]
            bucket = results[asset_type]
            bucket["processed"] += 1
            detail = {
                "symbol": symbol,
                "status": "",
                "rows": 0,
                "result_rows": 0,
                "latest_available": "",
                "error": "",
            }
            try:
                _, _, hist, before, after = future.result()
                rows = int(len(hist)) if isinstance(hist, pd.DataFrame) else 0
                latest = parse_date_value(after.get("latest_available"))
                checked = parse_date_value(after.get("last_checked_through"))
                attempted_target = parse_date_value(after.get("last_attempted_target"))
                result_rows = int(after.get("last_result_rows") or 0)
                error = str(after.get("last_error") or "")
                coverage_ok = app._history_range_was_requested(asset_type, symbol, requested_start)
                detail.update({
                    "rows": rows,
                    "result_rows": result_rows,
                    "latest_available": latest.isoformat() if latest else "",
                    "error": error,
                })
                source_lag = error.startswith("history source has not published ")
                plan_mode = planned_modes.get((asset_type, symbol), "")
                if error and not source_lag and attempted_target == target_end and (checked is None or checked < target_end):
                    status = "deferred" if _is_deferred_history_error(error) else "failed"
                elif source_lag and plan_mode != "initial_backfill" and (result_rows > 0 or rows > 0):
                    # 源接口只返回了上一交易日：这是供应商发布时间差，
                    # 不是网络/程序失败。下一轮补抓会再次确认目标日。
                    status = "source_lag"
                elif not coverage_ok and rows > 0:
                    # 只有近期片段、尚未确认统一历史起点的标的仍是真正不完整，
                    # 不能因目标日数据源延迟而降级成普通等待状态。
                    status = "incomplete"
                elif checked is not None and checked >= target_end:
                    if rows <= 0:
                        # 新上市、已退市或源接口明确无该标的数据：当天不再重复访问。
                        status = "checked_no_history"
                    elif not coverage_ok:
                        # 本地虽有近期数据，但统一历史起点尚未得到数据源确认。
                        # 空响应不能把这种标的冒充成“完整可训练”。
                        status = "incomplete"
                    elif result_rows > 0:
                        status = "updated"
                    else:
                        status = "checked_no_rows"
                else:
                    status = "incomplete"
                detail["status"] = status
                bucket[status] += 1
                if result_rows > 0 and attempted_target == target_end:
                    bucket["changed_symbols"].append(symbol)
                if coverage_ok and rows > 0 and (
                    (latest is not None and latest >= target_end)
                    or (checked is not None and checked >= target_end)
                ):
                    bucket["ready_after"] += 1
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if _is_deferred_history_error(error):
                    detail.update({"status": "deferred", "error": error})
                    bucket["deferred"] += 1
                else:
                    detail.update({"status": "failed", "error": error})
                    bucket["failed"] += 1
            bucket["details"].append(detail)
            if bucket["processed"] % 50 == 0 or bucket["processed"] == bucket["planned_requests"]:
                print(
                    f"{asset_type}_history_increment_progress={bucket['processed']}/{bucket['planned_requests']} "
                    f"updated={bucket['updated']} checked={bucket['checked_no_rows']} failed={bucket['failed']}"
                )

    for bucket in results.values():
        bucket["changed_symbols"] = list(dict.fromkeys(bucket["changed_symbols"]))
        bucket["details"].sort(key=lambda item: item["symbol"])
    return results


def _is_deferred_history_error(error: str) -> bool:
    """临时断连或限流只影响单标的，保留缓存并在下一批补抓。"""
    text = str(error or "").lower()
    markers = (
        "brokenpipeerror", "broken pipe", "connectionreseterror",
        "connection aborted", "connection reset", "remotedisconnected",
        "timeout", "timed out", "temporarily unavailable", "rate limit",
        "too many requests", "429", "502", "503", "504",
    )
    return any(marker in text for marker in markers)


def write_history_audit(app: QuantApp, universes: dict[str, list[str]]) -> dict:
    target_day = app._history_start_day()
    payload = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "requested_start": target_day.isoformat(),
        "policy": "只保存真实数据源返回的交易日；上市较晚时保留其最早可得交易日；不插值、不补零、不生成模拟行情。",
        "assets": {},
    }
    for asset_type, symbols in universes.items():
        pool_symbols = list(dict.fromkeys(str(symbol) for symbol in symbols))
        meta_dir = app.cache_dir / "history_meta" / asset_type
        recorded_symbols = [path.stem for path in meta_dir.glob("*.json")] if meta_dir.exists() else []
        extra_local_symbols = sorted(
            symbol for symbol in (set(recorded_symbols) - set(pool_symbols))
            if asset_type != "stock" or not is_beijing_stock(symbol)
        )
        audit_symbols = pool_symbols + extra_local_symbols
        rows = []
        for symbol in audit_symbols:
            meta_path = app._history_coverage_path(asset_type, str(symbol))
            meta = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            try:
                complete = pd.Timestamp(meta.get("requested_start")).date() <= target_day and int(meta.get("rows") or 0) > 0
            except Exception:
                complete = False
            rows.append({"symbol": str(symbol), "complete": complete, **meta})
        complete_rows = [row for row in rows if row["complete"]]
        pool_complete = sum(row["complete"] for row in rows if row["symbol"] in set(pool_symbols))
        payload["assets"][asset_type] = {
            "requested_symbols": len(pool_symbols),
            "pool_complete_symbols": pool_complete,
            "local_symbols": len(rows),
            "extra_local_symbols": extra_local_symbols,
            "complete_symbols": len(complete_rows),
            "incomplete_symbols": len(rows) - len(complete_rows),
            "total_rows": sum(int(row.get("rows") or 0) for row in complete_rows),
            "earliest_available": min((row.get("earliest_available", "") for row in complete_rows), default=""),
            "latest_available": max((row.get("latest_available", "") for row in complete_rows), default=""),
            "incomplete_list": [row["symbol"] for row in rows if not row["complete"]],
            "details": rows,
        }
    audit_root = Path(getattr(app, "root", ROOT))
    json_path = audit_root / "data" / "history_update_summary.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    labels = {"stock": "个股", "etf": "ETF"}
    lines = [
        "# 历史行情真实数据覆盖审计",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 统一请求起点：{payload['requested_start']}",
        f"- 数据规则：{payload['policy']}",
        "- 明细来源：`data/cache/history_meta/stock/` 与 `data/cache/history_meta/etf/`",
        "",
        "| 类型 | 当前名单数 | 本地文件标的 | 已完成 | 待重试 | 本地日线行数 | 最早真实日期 | 最新日期 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for asset_type in ("stock", "etf"):
        item = payload["assets"].get(asset_type, {})
        lines.append(
            f"| {labels[asset_type]} | {item.get('requested_symbols', 0)} | {item.get('local_symbols', 0)} | "
            f"{item.get('complete_symbols', 0)} | {item.get('incomplete_symbols', 0)} | {item.get('total_rows', 0)} | "
            f"{item.get('earliest_available') or '-'} | {item.get('latest_available') or '-'} |"
        )
        extras = item.get("extra_local_symbols", [])
        if extras:
            lines.extend(["", f"- {labels[asset_type]}额外本地历史文件（不在当前名单中但已同样补齐）：{', '.join(extras)}"])
    for asset_type in ("stock", "etf"):
        missing = payload["assets"].get(asset_type, {}).get("incomplete_list", [])
        if missing:
            lines.extend(["", f"## {labels[asset_type]}待重试", "", ", ".join(missing)])
    (audit_root / "data" / "history_update_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _enabled_symbols(frame: pd.DataFrame, asset_type: str = "stock") -> list[str]:
    """从正式名单提取启用代码，不触发任何远端查询。"""
    if not isinstance(frame, pd.DataFrame) or frame.empty or "code" not in frame.columns:
        return []
    selected = frame.copy()
    if "enabled" in selected.columns:
        disabled = {"false", "0", "no", "n", "否", "停用", "nan", "none", ""}
        selected = selected[
            ~selected["enabled"].astype(str).str.strip().str.lower().isin(disabled)
        ]

    symbols: list[str] = []
    for raw in selected["code"].tolist():
        if asset_type == "stock" and is_beijing_stock(raw):
            continue
        digits = "".join(character for character in str(raw) if character.isdigit())
        if not digits:
            continue
        # 历史缓存和覆盖状态统一使用 600000.SH / 000001.SZ 形式。若这里只
        # 保留六位数字，计划器会误以为所有带后缀的本地文件都不存在。
        symbols.append(_normalize_code(digits[:6].zfill(6)))
    return list(dict.fromkeys(symbols))


def _cached_trade_calendar(root: Path = ROOT) -> tuple[list[dt.date], dt.date | None]:
    calendar_path = root / "data" / "cache" / "calendar" / "trade_dates.csv"
    state_path = root / "data" / "cache" / "update_meta" / "trade_calendar.json"
    frame = read_csv(calendar_path)
    date_column = next(
        (column for column in ("trade_date", "日期", "date") if column in frame.columns),
        None,
    )
    dates = sorted({
        value
        for raw in (frame[date_column].tolist() if date_column else [])
        if (value := parse_date_value(raw)) is not None
    })
    coverage = parse_date_value(read_json(state_path).get("last_checked_through"))
    return dates, coverage


def _compact_history_summary(plan: dict, result: dict) -> dict:
    fields = (
        "total",
        "planned_requests",
        "initial_backfill",
        "incremental",
        "skipped_current",
        "skipped_checked",
        "skipped_checked_no_history",
        "skipped_checked_incomplete",
        "skipped_retry_cooldown",
    )
    payload = {field: int(plan.get(field) or 0) for field in fields}
    payload.update({
        "processed": int(result.get("processed") or 0),
        "updated": int(result.get("updated") or 0),
        "checked_no_rows": int(result.get("checked_no_rows") or 0),
        "checked_no_history": int(result.get("checked_no_history") or 0),
        "failed": int(result.get("failed") or 0),
        "deferred": int(result.get("deferred") or 0),
        "incomplete": int(result.get("incomplete") or 0),
        "source_lag": int(result.get("source_lag") or 0),
        "ready_after": int(result.get("ready_after") or 0),
        "changed_symbols": len(result.get("changed_symbols") or []),
    })
    payload["already_current"] = (
        payload["skipped_current"] + payload["skipped_checked"]
    )
    return payload


def run_incremental_history_and_aux(
    include_aux: bool = True,
    *,
    target_trade_date: dt.date | None = None,
    now: dt.datetime | None = None,
    universes: dict[str, list[str]] | None = None,
    app: QuantApp | None = None,
) -> dict:
    """规划并执行真正缺失的历史、辅助和基本面增量。"""
    current = (now or dt.datetime.now()).replace(tzinfo=None)
    quant_app = app or QuantApp()
    quant_app.today = current.date()
    quant_app.data_update_now = current
    quant_app.allow_remote_data_refresh = True
    # force_data_refresh 的旧语义会绕过缓存；增量入口必须保持关闭。
    quant_app.force_data_refresh = False

    calendar_summary: dict = {}
    calendar_errors: list[str] = []
    if target_trade_date is None:
        calendar_cooldown = max(
            0, int(quant_app.data_cfg.get("calendar_retry_cooldown_minutes", 30))
        )
        calendar_dates, calendar_coverage, calendar_summary = refresh_trade_calendar(
            quant_app._load_akshare(),
            current,
            root=Path(quant_app.root),
            retry_cooldown_minutes=calendar_cooldown,
        )
        target_trade_date = latest_complete_trade_date(
            current,
            calendar_dates,
            calendar_complete_through=calendar_coverage,
        )
        # 没有任何可用交易日，或日历中没有一个已经完整收盘的交易日时，不能
        # 用普通工作日猜测目标日期。否则法定节假日会让全部标的产生虚假缺口。
        if not calendar_dates or target_trade_date not in set(calendar_dates):
            detail = str(calendar_summary.get("error") or "本地和数据源均无可用交易日历")
            error = f"无法确认最近交易日，本轮未继续检查，避免制造虚假缺口：{detail}"
            empty_plans = {
                asset_type: {
                    "asset_type": asset_type,
                    "target_trade_date": "",
                    "total": 0,
                    "planned_requests": 0,
                    "selected_symbols": [],
                    "details": [],
                }
                for asset_type in ("stock", "etf")
            }
            empty_history = {
                asset_type: {
                    "planned_requests": 0,
                    "processed": 0,
                    "updated": 0,
                    "checked_no_rows": 0,
                    "checked_no_history": 0,
            "failed": 0,
            "deferred": 0,
            "incomplete": 0,
                    "ready_after": 0,
                    "changed_symbols": [],
                    "details": [],
                }
                for asset_type in ("stock", "etf")
            }
            return {
                "ok": False,
                "errors": [error],
                "blocked_reason": "trade_calendar_unavailable",
                "target_trade_date": "",
                "calendar": calendar_summary,
                "universes": {"stock": [], "etf": []},
                "plans": empty_plans,
                "history": empty_history,
                "incremental_summary": {
                    f"{asset_type}_history": _compact_history_summary(
                        empty_plans[asset_type], empty_history[asset_type]
                    )
                    for asset_type in ("stock", "etf")
                },
                "ready_counts": {"stock": 0, "etf": 0},
                "auxiliary": {},
                "auxiliary_counts": {},
                "fundamentals": {},
            }
        if calendar_summary.get("status") in {"failed", "skipped_retry_cooldown"}:
            calendar_errors.append(
                f"交易日历检查失败，已保守使用最后确认的交易日："
                f"{calendar_summary.get('error') or '未知错误'}"
            )
    quant_app.data_update_target_date = target_trade_date

    selected_universes = universes or {
        "stock": _enabled_symbols(read_csv(Path(quant_app.root) / "lists" / "stocks.csv"), "stock"),
        "etf": _enabled_symbols(read_csv(Path(quant_app.root) / "lists" / "etfs.csv"), "etf"),
    }
    selected_universes = {
        asset_type: list(dict.fromkeys(
            str(symbol)
            for symbol in selected_universes.get(asset_type, [])
            if asset_type != "stock" or not is_beijing_stock(symbol)
        ))
        for asset_type in ("stock", "etf")
    }

    requested_start = quant_app._history_start_day()
    # 实时名单可能包含当天首日上市的 N 股，而历史目标
    # 是最近一个已收盘交易日。先修复这类标的的检查状态，避免旧版
    # 留下的 KeyError 进入冷却后继续让整个更新任务失败。
    quant_app._mark_pre_target_new_listings_checked(
        selected_universes.get("stock", []),
        target_trade_date,
        requested_start,
    )
    cooldown = max(0, int(quant_app.data_cfg.get("history_retry_cooldown_minutes", 30)))
    plans = {
        asset_type: plan_history_updates(
            quant_app.cache_dir,
            asset_type,
            symbols,
            target_trade_date,
            requested_start,
            now=current,
            retry_cooldown_minutes=cooldown,
        )
        for asset_type, symbols in selected_universes.items()
    }
    history_results = _update_history_assets(quant_app, plans)
    write_history_audit(quant_app, selected_universes)

    fundamental_result = {
        "planned": 0,
        "updated": [],
        "checked": [],
        "skipped": [],
        "retry_cooldown": [],
        "retry_cooldown_count": 0,
        "errors": [],
    }
    auxiliary_frames: dict[str, pd.DataFrame] = {}
    if include_aux:
        ak = quant_app._load_akshare()
        fundamental_cooldown = max(
            0, int(quant_app.data_cfg.get("fundamental_retry_cooldown_minutes", 30))
        )
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="incremental-aux") as executor:
            fundamental_future = executor.submit(
                refresh_fundamental_cache,
                ak,
                Path(quant_app.root),
                current.date(),
                retry_cooldown_minutes=fundamental_cooldown,
                now=current,
            )
            auxiliary_future = executor.submit(quant_app._load_aux_data)
            fundamental_result = fundamental_future.result()
            auxiliary_frames = auxiliary_future.result()
        for error in fundamental_result.get("errors", []):
            print(f"fundamental_update_error={error}")

    aux_counts = {
        key: int(len(value)) if isinstance(value, pd.DataFrame) else 0
        for key, value in auxiliary_frames.items()
    }
    aux_counts["fundamental_rows"] = sum(
        int(item.get("rows") or 0) for item in fundamental_result.get("updated", [])
    )

    ready_counts = {}
    for asset_type in ("stock", "etf"):
        plan = plans.get(asset_type, {})
        result = history_results.get(asset_type, {})
        ready_counts[asset_type] = (
            int(plan.get("skipped_current") or 0)
            + int(plan.get("skipped_checked") or 0)
            + int(result.get("ready_after") or 0)
        )

    return {
        "ok": not calendar_errors,
        "errors": calendar_errors,
        "target_trade_date": target_trade_date.isoformat(),
        "calendar": calendar_summary,
        "universes": selected_universes,
        "plans": plans,
        "history": history_results,
        "incremental_summary": {
            f"{asset_type}_history": _compact_history_summary(
                plans.get(asset_type, {}), history_results.get(asset_type, {})
            )
            for asset_type in ("stock", "etf")
        },
        "ready_counts": ready_counts,
        "auxiliary": dict(quant_app.last_aux_update_summary or {}),
        "auxiliary_counts": aux_counts,
        "fundamentals": fundamental_result,
    }


def update_history_and_aux(include_aux: bool = True) -> tuple[int, int, dict[str, int]]:
    """兼容旧脚本的三元组返回；内部已经改为缺多少补多少。"""
    result = run_incremental_history_and_aux(include_aux=include_aux)
    update_history_and_aux.last_result = result
    return (
        int(result["ready_counts"].get("stock", 0)),
        int(result["ready_counts"].get("etf", 0)),
        dict(result.get("auxiliary_counts") or {}),
    )


update_history_and_aux.last_result = {}


def _table_row_count(conn: sqlite3.Connection, name: str) -> int:
    if not _table_exists(conn, name):
        return 0
    return int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])


def _sync_cached_table(
    conn: sqlite3.Connection,
    name: str,
    path: Path,
    *,
    refresh: bool,
) -> int:
    """仅在缓存确实变化或数据库首次缺表时读取并替换小表。"""
    if not refresh and _table_exists(conn, name):
        total = _table_row_count(conn, name)
        print(f"{name}_sync_mode=skipped_no_cache_change;total_rows={total}")
        return total
    frame = read_csv(path)
    if name in {"stock_list", "stock_spot"} and not frame.empty:
        code_column = next(
            (column for column in ("code", "代码", "symbol") if column in frame.columns),
            None,
        )
        if code_column is not None:
            frame = frame[~frame[code_column].map(is_beijing_stock)].copy()
    if frame.empty and _table_exists(conn, name):
        total = _table_row_count(conn, name)
        print(f"{name}_sync_mode=skipped_empty_cache;total_rows={total}")
        return total
    total = write_table(conn, name, frame)
    print(f"{name}_sync_mode=replace_changed_cache;total_rows={total}")
    return total


def sync_database(
    changed_history_symbols: dict[str, list[str]] | None = None,
    active_symbols: dict[str, list[str]] | None = None,
    changed_tables: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, int]:
    """同步数据库。

    历史大表只读取本轮变化标的；名单、快照和辅助小表只在对应缓存变化时
    重写。``changed_tables=None`` 保留旧调用的完整本地同步语义，显式传空集合
    则只同步历史变化。数据库首次缺表时仍从现有本地缓存初始化。
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    app = QuantApp()
    app.db_path = DB_PATH
    # 先迁移推荐实验表，确保量能字段和机器学习字段在同一个数据库中可用。
    app._ensure_recommendation_tables()
    counts: dict[str, int] = {}
    changed = changed_history_symbols or {} if changed_history_symbols is not None else None
    active = active_symbols or {}
    if changed is not None:
        changed = {
            "stock": [symbol for symbol in changed.get("stock", []) if not is_beijing_stock(symbol)],
            "etf": list(changed.get("etf", [])),
        }
    if active_symbols is not None:
        active = {
            "stock": [symbol for symbol in active.get("stock", []) if not is_beijing_stock(symbol)],
            "etf": list(active.get("etf", [])),
        }
    selected_tables = None if changed_tables is None else {str(value) for value in changed_tables}
    small_sources = {
        "stock_list": ROOT / "lists" / "stocks.csv",
        "etf_list": ROOT / "lists" / "etfs.csv",
        "stock_spot": ROOT / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv",
        "etf_spot": ROOT / "data" / "cache" / "spot" / "fund_etf_spot_em.csv",
        "lhb": ROOT / "data" / "cache" / "lhb" / "stock_lhb_detail_em.csv",
        "margin": ROOT / "data" / "cache" / "margin" / "stock_margin_detail_sse.csv",
        "announcements": ROOT / "data" / "cache" / "announcements" / "stock_notice_report.csv",
        "northbound": ROOT / "data" / "cache" / "northbound" / "stock_hsgt_hist_em.csv",
    }
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        missing_before = {
            name for name in [*small_sources, "stock_hist", "etf_hist", "meta"]
            if not _table_exists(conn, name)
        }
        for name, source in small_sources.items():
            refresh = selected_tables is None or name in selected_tables or name in missing_before
            counts[name] = _sync_cached_table(conn, name, source, refresh=refresh)

        overlap_days = max(15, int(app.data_cfg.get("history_update_overlap_days", 15)) * 2)
        counts["stock_hist"] = sync_history_table(
            conn,
            "stock_hist",
            ROOT / "data" / "cache" / "stock_hist",
            overlap_days,
            changed_symbols=None if changed is None else list(changed.get("stock", [])),
            active_symbols=list(active.get("stock", [])) if active_symbols is not None else None,
        )
        counts["etf_hist"] = sync_history_table(
            conn,
            "etf_hist",
            ROOT / "data" / "cache" / "etf_hist",
            overlap_days,
            changed_symbols=None if changed is None else list(changed.get("etf", [])),
            active_symbols=list(active.get("etf", [])) if active_symbols is not None else None,
        )

        history_changed = changed is None or any(changed.get(kind, []) for kind in ("stock", "etf"))
        small_changed = selected_tables is None or bool(selected_tables)
        refresh_meta = history_changed or small_changed or bool(missing_before)
        if refresh_meta:
            meta = pd.DataFrame([
                {"key": "updated_at", "value": pd.Timestamp.now().isoformat(timespec="seconds")},
                {"key": "db_path", "value": str(DB_PATH)},
                {"key": "platform_name", "value": PLATFORM_NAME},
                {"key": "report_title", "value": DEFAULT_REPORT_TITLE},
                {"key": "database_display_name", "value": DATABASE_DISPLAY_NAME},
                {"key": "stock_list_mtime", "value": file_mtime(ROOT / "lists" / "stocks.csv")},
                {"key": "etf_list_mtime", "value": file_mtime(ROOT / "lists" / "etfs.csv")},
                {"key": "stock_spot_mtime", "value": file_mtime(ROOT / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv")},
                {"key": "etf_spot_mtime", "value": file_mtime(ROOT / "data" / "cache" / "spot" / "fund_etf_spot_em.csv")},
            ])
            counts["meta"] = write_table(conn, "meta", meta)
        else:
            counts["meta"] = _table_row_count(conn, "meta")
            print(f"meta_sync_mode=skipped_no_data_change;total_rows={counts['meta']}")
    return counts


def file_mtime(path: Path) -> str:
    if not path.exists():
        return ""
    return pd.Timestamp.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def write_update_summary(
    list_refresh: dict | None = None,
    counts: dict[str, int] | None = None,
    *,
    target_trade_date: str = "",
    calendar: dict | None = None,
    snapshots: dict | None = None,
    incremental_summary: dict | None = None,
    auxiliary: dict | None = None,
    fundamentals: dict | None = None,
    ok: bool = True,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> dict:
    snapshot_payload = snapshots if snapshots is not None else (list_refresh or {})
    payload = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "ok": bool(ok),
        "errors": list(errors or []),
        "warnings": list(warnings or []),
        "target_trade_date": str(target_trade_date or ""),
        # list_refresh 保留给旧页面/旧测试；新页面读取 snapshots。
        "list_refresh": list_refresh or snapshot_payload,
        "calendar": calendar or {},
        "snapshots": snapshot_payload,
        "incremental_summary": incremental_summary or {},
        "auxiliary": auxiliary or {},
        "fundamentals": fundamentals or {},
        "file_times": {
            "stock_list": file_mtime(ROOT / "lists" / "stocks.csv"),
            "etf_list": file_mtime(ROOT / "lists" / "etfs.csv"),
            "stock_spot": file_mtime(ROOT / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"),
            "etf_spot": file_mtime(ROOT / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"),
        },
        "database_counts": counts or {},
    }
    target = ROOT / "data" / "data_update_summary.json"
    write_json(target, payload)
    return payload


def merge_update_summary(*, counts: dict[str, int] | None = None, **changes) -> dict:
    """更新单个数据维护阶段的状态，同时保留其他阶段最近一次摘要。"""
    current = read_json(ROOT / "data" / "data_update_summary.json")
    snapshots = changes.get("snapshots", current.get("snapshots") or current.get("list_refresh") or {})
    return write_update_summary(
        snapshots,
        counts if counts is not None else current.get("database_counts", {}),
        target_trade_date=changes.get("target_trade_date", current.get("target_trade_date", "")),
        calendar=changes.get("calendar", current.get("calendar", {})),
        snapshots=snapshots,
        incremental_summary=changes.get("incremental_summary", current.get("incremental_summary", {})),
        auxiliary=changes.get("auxiliary", current.get("auxiliary", {})),
        fundamentals=changes.get("fundamentals", current.get("fundamentals", {})),
        ok=changes.get("ok", current.get("ok", True)),
        errors=changes.get("errors", current.get("errors", [])),
        warnings=changes.get("warnings", current.get("warnings", [])),
    )


def run_incremental_data_update(ak, *, now: dt.datetime | None = None) -> dict:
    """完整数据维护入口：检查全部范围，但只下载和入库缺失增量。"""
    current = (now or dt.datetime.now()).replace(tzinfo=None)
    app = QuantApp()
    app.today = current.date()
    app.data_update_now = current
    app.akshare_client = ak
    app.allow_remote_data_refresh = True
    app.force_data_refresh = False
    calendar_cooldown = max(0, int(app.data_cfg.get("calendar_retry_cooldown_minutes", 30)))
    snapshot_cooldown = max(0, int(app.data_cfg.get("snapshot_retry_cooldown_minutes", 30)))

    trading_dates, calendar_coverage, calendar_summary = refresh_trade_calendar(
        ak,
        current,
        root=ROOT,
        retry_cooldown_minutes=calendar_cooldown,
    )
    target_trade_date = latest_complete_trade_date(
        current,
        trading_dates,
        calendar_complete_through=calendar_coverage,
    )
    if not trading_dates or target_trade_date not in set(trading_dates):
        detail = str(calendar_summary.get("error") or "本地和数据源均无可用交易日历")
        errors = [f"无法确认最近交易日，本轮未继续检查，避免制造虚假缺口：{detail}"]
        empty_incremental = {
            "ok": False,
            "errors": errors,
            "blocked_reason": "trade_calendar_unavailable",
            "target_trade_date": "",
            "calendar": calendar_summary,
            "universes": {"stock": [], "etf": []},
            "plans": {"stock": {}, "etf": {}},
            "history": {"stock": {}, "etf": {}},
            "incremental_summary": {},
            "ready_counts": {"stock": 0, "etf": 0},
            "auxiliary": {},
            "auxiliary_counts": {},
            "fundamentals": {},
        }
        summary = write_update_summary(
            {},
            {},
            target_trade_date="",
            calendar=calendar_summary,
            snapshots={},
            incremental_summary={},
            auxiliary={},
            fundamentals={},
            ok=False,
            errors=errors,
        )
        return {
            "ok": False,
            "errors": errors,
            "blocked_reason": "trade_calendar_unavailable",
            "target_trade_date": "",
            "calendar": calendar_summary,
            "snapshots": {},
            "incremental": empty_incremental,
            "database_counts": {},
            "summary": summary,
        }
    stocks, etfs, snapshot_summary = refresh_market_snapshots(
        ak,
        current,
        target_trade_date,
        root=ROOT,
        retry_cooldown_minutes=snapshot_cooldown,
        is_trading_day=current.date() in set(trading_dates) if trading_dates else None,
    )
    universes = {
        "stock": _enabled_symbols(
            stocks if not stocks.empty else read_csv(ROOT / "lists" / "stocks.csv"), "stock"
        ),
        "etf": _enabled_symbols(
            etfs if not etfs.empty else read_csv(ROOT / "lists" / "etfs.csv"), "etf"
        ),
    }
    incremental = run_incremental_history_and_aux(
        include_aux=True,
        target_trade_date=target_trade_date,
        now=current,
        universes=universes,
        app=app,
    )
    changed_symbols = {
        asset_type: list(incremental["history"].get(asset_type, {}).get("changed_symbols") or [])
        for asset_type in ("stock", "etf")
    }
    changed_tables: set[str] = set()
    if snapshot_summary.get("stock", {}).get("refreshed"):
        changed_tables.update({"stock_list", "stock_spot"})
    if snapshot_summary.get("etf", {}).get("refreshed"):
        changed_tables.update({"etf_list", "etf_spot"})
    for key, item in (incremental.get("auxiliary", {}).get("components") or {}).items():
        if str(item.get("status") or "") == "updated" and int(item.get("rows_received") or 0) > 0:
            if key in {"lhb", "margin", "announcements", "northbound"}:
                changed_tables.add(key)
    db_counts = sync_database(changed_symbols, universes, changed_tables=changed_tables)

    errors: list[str] = []
    warnings: list[str] = []
    if calendar_summary.get("status") in {"failed", "skipped_retry_cooldown"}:
        message = f"交易日历检查失败：{calendar_summary.get('error') or '未知错误'}"
        # 只要本地仍有可用交易日历，就沿用缓存继续更新；不能因为日历源
        # 短暂不可用把整批任务标红。
        if trading_dates:
            warnings.append(message + "；已沿用本地日历缓存")
        else:
            errors.append(message)
    for asset_type, item in snapshot_summary.items():
        if not item.get("ok", False):
            warnings.append(
                f"{asset_type} 行情快照检查失败：{item.get('error') or item.get('reason') or '未知错误'}；已沿用本地缓存"
            )
    for asset_type, result in incremental["history"].items():
        if int(result.get("failed") or 0):
            warnings.append(
                f"{asset_type} 历史增量暂有 {int(result.get('failed') or 0)} 个标的未更新；已沿用旧缓存并安排后续重试"
            )
        deferred = int(result.get("deferred") or 0)
        if deferred:
            warnings.append(f"{asset_type} 有 {deferred} 个标的连接中断，已保留旧缓存并安排后续重试")
        incomplete = int(result.get("incomplete") or 0)
        source_lag = int(result.get("source_lag") or 0)
        # 源滞后、首日上市和历史起始范围未证明都只影响个别标的，
        # 不应阻断全市场快照和其他历史增量；真正请求失败仍在上面报错。
        genuine_incomplete = max(0, incomplete - source_lag)
        if genuine_incomplete:
            warnings.append(f"{asset_type} 有 {genuine_incomplete} 个标的历史起始范围待补齐")
        if source_lag:
            warnings.append(
                f"{asset_type} 数据源暂未发布目标交易日，{source_lag} 个标的等待下一批更新"
            )
        plan = incremental["plans"].get(asset_type, {})
        cooldown_count = int(plan.get("skipped_retry_cooldown") or 0)
        if cooldown_count:
            warnings.append(f"{asset_type} 有 {cooldown_count} 个标的处于失败冷却期，已保留旧缓存并等待下一轮重试")
        checked_incomplete = int(plan.get("skipped_checked_incomplete") or 0)
        if checked_incomplete:
            warnings.append(f"{asset_type} 有 {checked_incomplete} 个标的历史起始范围尚未完整确认")
    auxiliary = incremental.get("auxiliary") or {}
    if int(auxiliary.get("failed") or 0):
        warnings.append(
            f"辅助数据更新失败 {int(auxiliary.get('failed') or 0)} 项，已沿用本地缓存继续执行"
        )
    if int(auxiliary.get("retry_cooldown") or 0):
        warnings.append(
            f"辅助数据仍在失败冷却期 {int(auxiliary.get('retry_cooldown') or 0)} 项，已沿用本地缓存继续执行"
        )
    fundamentals = incremental.get("fundamentals") or {}
    fundamental_errors = list(fundamentals.get("errors") or [])
    if fundamental_errors:
        warnings.append(
            f"基本面数据暂有 {len(fundamental_errors)} 个报告期未更新；已沿用旧缓存并安排后续重试"
        )
    fundamental_cooldown = int(
        fundamentals.get("retry_cooldown_count")
        or len(fundamentals.get("retry_cooldown") or [])
    )
    if fundamental_cooldown:
        warnings.append(f"基本面数据仍在失败冷却期 {fundamental_cooldown} 个报告期；已沿用旧缓存")

    ok = not errors
    summary = write_update_summary(
        snapshot_summary,
        db_counts,
        target_trade_date=target_trade_date.isoformat(),
        calendar=calendar_summary,
        snapshots=snapshot_summary,
        incremental_summary=incremental["incremental_summary"],
        auxiliary=auxiliary,
        fundamentals=incremental.get("fundamentals") or {},
        ok=ok,
        errors=errors,
        warnings=warnings,
    )
    return {
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "target_trade_date": target_trade_date.isoformat(),
        "calendar": calendar_summary,
        "snapshots": snapshot_summary,
        "incremental": incremental,
        "database_counts": db_counts,
        "summary": summary,
    }


def run_target_date_data_update(ak, target_date: dt.date) -> dict:
    """按指定历史交易日独立补齐日线、辅助数据并同步数据库。"""
    target_now = dt.datetime.combine(target_date, dt.time(20, 30))
    app = QuantApp(report_date=target_date)
    app.akshare_client = ak
    incremental = run_incremental_history_and_aux(
        include_aux=True,
        target_trade_date=target_date,
        now=target_now,
        app=app,
    )
    changed_symbols = {
        asset_type: list(incremental.get("history", {}).get(asset_type, {}).get("changed_symbols") or [])
        for asset_type in ("stock", "etf")
    }
    changed_tables = {
        key
        for key, item in (incremental.get("auxiliary", {}).get("components") or {}).items()
        if key in {"lhb", "margin", "announcements", "northbound"}
        and str(item.get("status") or "") == "updated"
        and int(item.get("rows_received") or 0) > 0
    }
    counts = sync_database(
        changed_symbols,
        incremental.get("universes") or {"stock": [], "etf": []},
        changed_tables=changed_tables,
    )
    errors = list(incremental.get("errors") or [])
    for asset_type in ("stock", "etf"):
        failed = int(incremental.get("history", {}).get(asset_type, {}).get("failed") or 0)
        if failed:
            errors.append(f"{asset_type} 历史增量失败 {failed} 个")
    result = {
        "ok": not errors,
        "target_trade_date": target_date.isoformat(),
        "errors": errors,
        "incremental": incremental,
        "database_counts": counts,
    }
    write_json(
        ROOT / "data" / "runtime" / f"backfill_data_{target_date.isoformat()}.json",
        result,
    )
    return result


if __name__ == "__main__":
    import argparse
    configure_network_for_update()
    import akshare as ak

    parser = argparse.ArgumentParser(description="检查并补齐量化系统本地数据")
    parser.add_argument("--target-date", default="", help="仅补齐指定历史交易日，格式 YYYY-MM-DD")
    args = parser.parse_args()
    target_date = parse_date_value(args.target_date)
    if args.target_date and target_date is None:
        parser.error("--target-date 必须使用 YYYY-MM-DD 格式")

    with nonblocking_process_lock(ROOT / "data" / "runtime" / "data_update.lock") as acquired:
        if not acquired:
            print("incremental_update_skipped=another_update_process_running")
            raise SystemExit(0)
        result = (
            run_target_date_data_update(ak, target_date)
            if target_date is not None
            else run_incremental_data_update(ak)
        )
    if target_date is not None:
        print(f"target_trade_date={result['target_trade_date']}")
        print(f"backfill_ok={str(bool(result.get('ok'))).lower()}")
        for error in result.get("errors") or []:
            print(f"incremental_update_error={error}")
        raise SystemExit(0 if result.get("ok") else 1)
    print(f"target_trade_date={result['target_trade_date']}")
    for asset_type in ("stock", "etf"):
        item = result["incremental"]["incremental_summary"].get(f"{asset_type}_history", {})
        print(
            f"{asset_type}_history_checked={item.get('total', 0)};"
            f"planned={item.get('planned_requests', 0)};"
            f"already_current={item.get('already_current', 0)};"
            f"updated={item.get('updated', 0)};"
            f"failed={item.get('failed', 0)}"
        )
    for key, item in result["snapshots"].items():
        print(
            f"{key}_snapshot_status={item.get('status', '')};"
            f"rows={item.get('rows', 0)};bucket={item.get('bucket', '')};"
            f"error={item.get('error', '')}"
        )
    for table, count in result["database_counts"].items():
        print(f"db_{table}_rows={count}")
    for warning in result.get("warnings") or []:
        print(f"incremental_update_warning={warning}")
    if result["errors"]:
        for error in result["errors"]:
            print(f"incremental_update_error={error}")
        raise SystemExit(1)
