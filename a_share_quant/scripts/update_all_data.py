import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from scripts.update_universe_lists import update_etfs, update_stocks, write_markdown
from src.quant_app import DATABASE_DISPLAY_NAME, DEFAULT_REPORT_TITLE, PLATFORM_NAME, QuantApp


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"code": str})


def normalize_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype(str)
        elif out[col].dtype == "object":
            out[col] = out[col].map(lambda x: str(x) if isinstance(x, Path) else x)
    return out


def write_table(conn: sqlite3.Connection, name: str, df: pd.DataFrame) -> int:
    if df.empty:
        pd.DataFrame().to_sql(name, conn, if_exists="replace", index=False)
        return 0
    clean = normalize_for_sql(df)
    clean.to_sql(name, conn, if_exists="replace", index=False)
    return len(clean)


def history_folder_to_frame(folder: Path) -> pd.DataFrame:
    frames = []
    if not folder.exists():
        return pd.DataFrame()
    for path in sorted(folder.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if df.empty:
            continue
        df.insert(0, "symbol", path.stem.replace("_", "."))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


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
        extra_local_symbols = sorted(set(recorded_symbols) - set(pool_symbols))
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
    json_path = ROOT / "data" / "history_update_summary.json"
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
    (ROOT / "data" / "history_update_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def update_history_and_aux(include_aux: bool = True) -> tuple[int, int, dict[str, int]]:
    app = QuantApp()
    # 更新命令必须真正访问远端数据源；即使当天已经有新鲜缓存也不能直接返回。
    app.force_data_refresh = True
    app.data_cfg["refresh_stock_spot"] = True
    app.data_cfg["refresh_etf_history"] = True
    app.data_cfg["refresh_aux_data"] = True

    stock_universe = app._filter_universe(app._stock_universe())
    etf_universe = app._etf_universe()

    # 本地名单中的所有启用标的都应参与更新；报告/缓存不能因为固定 head(n)
    # 而漏掉排在后面的股票。
    stock_ok = _update_history_batch(app, stock_universe["symbol"].astype(str).tolist(), "stock")
    etf_ok = _update_history_batch(app, etf_universe["symbol"].astype(str).tolist(), "etf")
    write_history_audit(app, {
        "stock": stock_universe["symbol"].astype(str).tolist(),
        "etf": etf_universe["symbol"].astype(str).tolist(),
    })

    aux = app._load_aux_data() if include_aux else {}
    aux_counts = {
        key: int(len(value)) if isinstance(value, pd.DataFrame) else 0
        for key, value in aux.items()
    }
    return stock_ok, etf_ok, aux_counts


def sync_database() -> dict[str, int]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # 先迁移推荐实验表，确保量能字段和机器学习字段在同一个数据库中可用。
    QuantApp()._ensure_recommendation_tables()
    counts: dict[str, int] = {}
    with sqlite3.connect(DB_PATH) as conn:
        counts["stock_list"] = write_table(conn, "stock_list", read_csv(ROOT / "lists" / "stocks.csv"))
        counts["etf_list"] = write_table(conn, "etf_list", read_csv(ROOT / "lists" / "etfs.csv"))
        counts["stock_spot"] = write_table(conn, "stock_spot", read_csv(ROOT / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"))
        counts["etf_spot"] = write_table(conn, "etf_spot", read_csv(ROOT / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"))
        counts["stock_hist"] = write_table(conn, "stock_hist", history_folder_to_frame(ROOT / "data" / "cache" / "stock_hist"))
        counts["etf_hist"] = write_table(conn, "etf_hist", history_folder_to_frame(ROOT / "data" / "cache" / "etf_hist"))
        counts["lhb"] = write_table(conn, "lhb", read_csv(ROOT / "data" / "cache" / "lhb" / "stock_lhb_detail_em.csv"))
        counts["margin"] = write_table(conn, "margin", read_csv(ROOT / "data" / "cache" / "margin" / "stock_margin_detail_sse.csv"))
        counts["announcements"] = write_table(conn, "announcements", read_csv(ROOT / "data" / "cache" / "announcements" / "stock_notice_report.csv"))
        counts["northbound"] = write_table(conn, "northbound", read_csv(ROOT / "data" / "cache" / "northbound" / "stock_hsgt_hist_em.csv"))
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
    return counts


def file_mtime(path: Path) -> str:
    if not path.exists():
        return ""
    return pd.Timestamp.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def write_update_summary(list_refresh: dict, counts: dict[str, int] | None = None) -> dict:
    payload = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "list_refresh": list_refresh,
        "file_times": {
            "stock_list": file_mtime(ROOT / "lists" / "stocks.csv"),
            "etf_list": file_mtime(ROOT / "lists" / "etfs.csv"),
            "stock_spot": file_mtime(ROOT / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"),
            "etf_spot": file_mtime(ROOT / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"),
        },
        "database_counts": counts or {},
    }
    target = ROOT / "data" / "data_update_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    import akshare as ak

    list_refresh = {}
    try:
        stocks = update_stocks(ak)
        list_refresh["stock"] = {"ok": True, "rows": int(len(stocks)), "error": ""}
    except Exception as exc:
        stocks = read_csv(ROOT / "lists" / "stocks.csv")
        list_refresh["stock"] = {"ok": False, "rows": int(len(stocks)), "error": f"{type(exc).__name__}: {exc}"}
        print(f"stock_list_refresh_error={type(exc).__name__}:{exc};fallback_rows={len(stocks)}")
    try:
        etfs = update_etfs(ak)
        list_refresh["etf"] = {"ok": True, "rows": int(len(etfs)), "error": ""}
    except Exception as exc:
        etfs = read_csv(ROOT / "lists" / "etfs.csv")
        list_refresh["etf"] = {"ok": False, "rows": int(len(etfs)), "error": f"{type(exc).__name__}: {exc}"}
        print(f"etf_list_refresh_error={type(exc).__name__}:{exc};fallback_rows={len(etfs)}")
    write_markdown(stocks, etfs)
    print(f"stock_list_updated={len(stocks)}")
    print(f"etf_list_updated={len(etfs)}")

    stock_ok, etf_ok, aux_counts = update_history_and_aux()
    print(f"stock_history_cached={stock_ok}/{len(stocks)}")
    print(f"etf_history_cached={etf_ok}/{len(etfs)}")
    for key, count in aux_counts.items():
        print(f"{key}_rows={count}")

    db_counts = sync_database()
    summary = write_update_summary(list_refresh, db_counts)
    print(f"database={DB_PATH}")
    for table, count in db_counts.items():
        print(f"db_{table}_rows={count}")
    for key, item in list_refresh.items():
        status = "ok" if item.get("ok") else "fallback"
        print(f"{key}_list_refresh_status={status};rows={item.get('rows', 0)};error={item.get('error', '')}")
    for key, value in summary["file_times"].items():
        print(f"{key}_file_time={value or 'missing'}")
