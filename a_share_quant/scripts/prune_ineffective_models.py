import argparse
import datetime as dt
import json
import sqlite3
from pathlib import Path


def csv_set(value: str) -> set[str]:
    return {item.strip() for item in (value or "").split(",") if item.strip()}


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def normalize_weights(weights: dict, allowed: set[str]) -> dict:
    kept = {key: float(value) for key, value in (weights or {}).items() if key in allowed and float(value) > 0}
    total = sum(kept.values())
    return {key: round(value / total, 8) for key, value in kept.items()} if total > 0 else {}


def filtered_ml_manifest(payload: dict, retired_models: set[str], retired_periods: set[str]) -> dict:
    output = json.loads(json.dumps(payload, ensure_ascii=False)) if payload else {}
    periods = {}
    for period, meta_raw in (output.get("periods") or {}).items():
        if period in retired_periods:
            continue
        meta = dict(meta_raw or {})
        models = {
            key: value for key, value in (meta.get("models") or {}).items()
            if key not in retired_models
        }
        if not models:
            continue
        rows = sorted(
            models.values(),
            key=lambda row: (
                bool(row.get("is_usable")),
                float(row.get("composite_score") or -999),
                float(row.get("activation_quality_score") or 0),
            ),
            reverse=True,
        )
        champion = rows[0]
        for row in rows:
            row["is_champion"] = row.get("model_key") == champion.get("model_key")
        allowed = set(models)
        meta["models"] = models
        meta["champion_model_key"] = champion.get("model_key", "")
        meta["champion_model_label"] = champion.get("model_label", "")
        for key in ["ensemble_weights", "ensemble_return_weights", "ensemble_probability_weights"]:
            meta[key] = normalize_weights(meta.get(key) or {}, allowed)
        periods[period] = meta
    output["periods"] = periods
    source_runs = sorted({
        str(row.get("source_training_run_id") or "")
        for meta in periods.values()
        for row in (meta.get("models") or {}).values()
        if str(row.get("source_training_run_id") or "")
    })
    output["active_training_run_ids"] = source_runs
    return output


def filtered_cycle_manifest(payload: dict, retired_models: set[str]) -> dict:
    output = json.loads(json.dumps(payload, ensure_ascii=False)) if payload else {}
    output["cycles"] = {
        key: value for key, value in (output.get("cycles") or {}).items()
        if str((value or {}).get("model_key") or "") not in retired_models
    }
    return output


def active_artifacts(root: Path, ml_manifest: dict, cycle_manifest: dict) -> set[Path]:
    paths: set[Path] = set()

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.endswith("artifact_path") and isinstance(child, str) and child:
                    paths.add((root / child).resolve())
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(ml_manifest)
    visit(cycle_manifest)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="安全清理已淘汰模型、周期能力、推荐实验和未被活动清单引用的文件")
    parser.add_argument("--models", default="", help="兼容旧用法：同时匹配普通ML和周期模型")
    parser.add_argument("--ml-models", default="", help="逗号分隔的普通ML模型键")
    parser.add_argument("--cycle-models", default="", help="逗号分隔的周期顶底模型键")
    parser.add_argument("--ml-periods", default="", help="彻底停用ML能力的周期，如daily,monthly")
    parser.add_argument("--algorithms", default="", help="逗号分隔的推荐算法键，同时清理实验与回测快照")
    parser.add_argument("--prune-unreferenced-artifacts", action="store_true", help="删除所有未被生产活动清单引用的重复joblib，保留JSON/CSV/Markdown评估报告")
    parser.add_argument("--apply", action="store_true", help="确认执行；未提供时只预览")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    shared = csv_set(args.models)
    ml_models = csv_set(args.ml_models) | shared
    cycle_models = csv_set(args.cycle_models) | shared
    ml_periods = csv_set(args.ml_periods)
    algorithms = csv_set(args.algorithms)
    ml_manifest_path = root / "data" / "ml_models" / "active_manifest.json"
    cycle_manifest_path = root / "data" / "cycle_models" / "active_manifest.json"
    ml_manifest = filtered_ml_manifest(read_json(ml_manifest_path), ml_models, ml_periods)
    cycle_manifest = filtered_cycle_manifest(read_json(cycle_manifest_path), cycle_models)
    referenced = active_artifacts(root, ml_manifest, cycle_manifest)

    candidates: set[Path] = set()
    db_path = root / "data" / "quant_data.sqlite"
    if db_path.exists():
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            if ml_models or ml_periods:
                clauses, values = [], []
                if ml_models:
                    clauses.append(f"model_key IN ({','.join('?' for _ in ml_models)})")
                    values.extend(sorted(ml_models))
                if ml_periods:
                    clauses.append(f"period IN ({','.join('?' for _ in ml_periods)})")
                    values.extend(sorted(ml_periods))
                for row in conn.execute(f"SELECT artifact_path FROM ml_model_registry WHERE {' OR '.join(clauses)}", values):
                    if row["artifact_path"]:
                        candidates.add((root / row["artifact_path"]).resolve())
            if cycle_models:
                placeholders = ",".join("?" for _ in cycle_models)
                for row in conn.execute(f"SELECT artifact_path FROM cycle_model_registry WHERE model_key IN ({placeholders})", sorted(cycle_models)):
                    if row["artifact_path"]:
                        candidates.add((root / row["artifact_path"]).resolve())
            if algorithms:
                placeholders = ",".join("?" for _ in algorithms)
                for row in conn.execute(
                    f"SELECT DISTINCT report_path FROM recommendation_runs WHERE algorithm_key IN ({placeholders})",
                    sorted(algorithms),
                ):
                    if row["report_path"]:
                        candidates.add((root / row["report_path"]).resolve())

    for key in ml_models:
        candidates.update(path.resolve() for path in (root / "data" / "ml_models").glob(f"**/*_{key}.joblib"))
    for period in ml_periods:
        candidates.update(path.resolve() for path in (root / "data" / "ml_models").glob(f"**/{period}_*.joblib"))
    for key in cycle_models:
        candidates.update(path.resolve() for path in (root / "data" / "cycle_models").glob(f"**/*_{key}.joblib"))
    for key in algorithms:
        candidates.update(path.resolve() for path in (root / "data" / "reports").glob(f"**/*_{key}.md"))
    if args.prune_unreferenced_artifacts:
        candidates.update(path.resolve() for path in (root / "data" / "ml_models").glob("**/*.joblib"))
        candidates.update(path.resolve() for path in (root / "data" / "cycle_models").glob("**/*.joblib"))

    removable = sorted(path for path in candidates if path not in referenced and path.exists())
    blocked = sorted(path for path in candidates if path in referenced and path.exists())
    result = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "mode": "apply" if args.apply else "preview",
        "ml_models": sorted(ml_models),
        "cycle_models": sorted(cycle_models),
        "ml_periods": sorted(ml_periods),
        "algorithms": sorted(algorithms),
        "prune_unreferenced_artifacts": bool(args.prune_unreferenced_artifacts),
        "removable_files": [str(path) for path in removable],
        "active_files_kept": [str(path) for path in blocked],
        "removed_bytes": 0,
        "database_rows_removed": {},
    }
    if args.apply:
        ml_manifest_path.write_text(json.dumps(ml_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        cycle_manifest_path.write_text(json.dumps(cycle_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        for path in removable:
            result["removed_bytes"] += path.stat().st_size
            path.unlink()
        with sqlite3.connect(db_path) as conn:
            def table_exists(table: str) -> bool:
                return conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                    (table,),
                ).fetchone() is not None

            def delete(table: str, where: str, values: list[str]) -> None:
                if not table_exists(table):
                    return
                before = conn.total_changes
                conn.execute(f"DELETE FROM {table} WHERE {where}", values)
                result["database_rows_removed"][table] = result["database_rows_removed"].get(table, 0) + conn.total_changes - before

            if ml_models:
                placeholders = ",".join("?" for _ in ml_models)
                delete("ml_model_registry", f"model_key IN ({placeholders})", sorted(ml_models))
            if ml_periods:
                placeholders = ",".join("?" for _ in ml_periods)
                delete("ml_model_registry", f"period IN ({placeholders})", sorted(ml_periods))
            if cycle_models:
                placeholders = ",".join("?" for _ in cycle_models)
                delete("cycle_model_registry", f"model_key IN ({placeholders})", sorted(cycle_models))
            if algorithms:
                placeholders = ",".join("?" for _ in algorithms)
                run_rows = list(conn.execute(
                    f"SELECT run_id, report_path FROM recommendation_runs WHERE algorithm_key IN ({placeholders})",
                    sorted(algorithms),
                )) if table_exists("recommendation_runs") else []
                run_ids = [row[0] for row in run_rows]
                report_paths = sorted({str(row[1] or "") for row in run_rows if str(row[1] or "")})
                if run_ids:
                    run_placeholders = ",".join("?" for _ in run_ids)
                    delete("ml_prediction_log", f"recommendation_run_id IN ({run_placeholders})", run_ids)
                    delete("ml_shadow_predictions", f"recommendation_run_id IN ({run_placeholders})", run_ids)
                    delete("recommendation_items", f"run_id IN ({run_placeholders})", run_ids)
                    delete("report_sync_state", f"run_id IN ({run_placeholders})", run_ids)
                    delete("recommendation_runs", f"run_id IN ({run_placeholders})", run_ids)
                if report_paths:
                    report_placeholders = ",".join("?" for _ in report_paths)
                    delete("report_sync_state", f"report_path IN ({report_placeholders})", report_paths)
                decision_ids = [row[0] for row in conn.execute(
                    f"SELECT decision_id FROM executable_portfolio_runs WHERE algorithm_key IN ({placeholders})",
                    sorted(algorithms),
                )] if table_exists("executable_portfolio_runs") else []
                if decision_ids:
                    decision_placeholders = ",".join("?" for _ in decision_ids)
                    delete("executable_portfolio_items", f"decision_id IN ({decision_placeholders})", decision_ids)
                    delete("portfolio_simulated_trades", f"decision_id IN ({decision_placeholders})", decision_ids)
                delete("portfolio_simulated_trades", f"algorithm_key IN ({placeholders})", sorted(algorithms))
                delete("executable_portfolio_runs", f"algorithm_key IN ({placeholders})", sorted(algorithms))
                delete("backtest_algorithm_snapshots", f"algorithm_key IN ({placeholders})", sorted(algorithms))

            for table in ["ml_model_registry", "cycle_model_registry"]:
                missing_ids = [
                    row[0] for row in conn.execute(f"SELECT model_id, artifact_path FROM {table} WHERE artifact_path <> ''")
                    if not (root / row[1]).exists()
                ]
                if missing_ids:
                    placeholders = ",".join("?" for _ in missing_ids)
                    before = conn.total_changes
                    conn.execute(f"UPDATE {table} SET artifact_path = '' WHERE model_id IN ({placeholders})", missing_ids)
                    result["database_rows_removed"][f"{table}_missing_paths_cleared"] = conn.total_changes - before

        audit_dir = root / "data" / "model_research" / dt.date.today().strftime("%Y%m%d")
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / f"prune_audit_{dt.datetime.now().strftime('%H%M%S')}.json"
        result["audit_path"] = audit_path.relative_to(root).as_posix()
        audit_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
