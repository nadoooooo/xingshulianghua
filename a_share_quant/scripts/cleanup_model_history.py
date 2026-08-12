"""按现役依赖清理推荐算法、ML训练和周期顶底历史冗余数据。"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cycle_engine import _cycle_training_report
from src.ml_engine import _training_report


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"
KEEP_ML_MODELS = {"random_forest", "extra_trees"}
REMOVE_ALGORITHMS = {"ml_ensemble", "ml_gradient_boosting", "ml_xgboost", "ml_random_forest"}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _directory_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def _filter_csv(path: Path, predicate) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [row for row in reader if predicate(row)]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _normalized_weights(weights: dict, allowed: set[str]) -> dict:
    selected = {key: float(value) for key, value in (weights or {}).items() if key in allowed and float(value) > 0}
    total = sum(selected.values())
    return {key: round(value / total, 8) for key, value in selected.items()} if total else {}


def cleanup(apply: bool = False) -> dict:
    ml_root = ROOT / "data" / "ml_models"
    cycle_root = ROOT / "data" / "cycle_models"
    active_ml_path = ml_root / "active_manifest.json"
    active_cycle_path = cycle_root / "active_manifest.json"
    active_ml = _read_json(active_ml_path)
    active_cycle = _read_json(active_cycle_path)
    active_ml_run = str(active_ml.get("training_run_id") or "")
    active_cycle_runs = {
        str(row.get("source_training_run_id") or row.get("training_run_id") or "")
        for row in (active_cycle.get("cycles") or {}).values()
        if str(row.get("source_training_run_id") or row.get("training_run_id") or "")
    }

    delete_paths: set[Path] = set()
    for folder in ml_root.glob("ml_*"):
        if folder.is_dir() and folder.name != active_ml_run:
            delete_paths.add(folder)
    for folder in cycle_root.glob("cycle_*"):
        if folder.is_dir() and folder.name not in active_cycle_runs:
            delete_paths.add(folder)
    historical_root = ROOT / "data" / "historical_experiments"
    historical_runs = sorted(path for path in historical_root.glob("walk_forward_*") if path.is_dir())
    if len(historical_runs) > 1:
        delete_paths.update(historical_runs[:-1])

    deleted_run_ids: list[str] = []
    deleted_report_paths: set[Path] = set()
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT run_id, algorithm_key, period, scope, created_at,
                       recommendation_count, report_path
                FROM recommendation_runs ORDER BY created_at DESC, run_id DESC
            """).fetchall()
            seen: set[tuple[str, str, str]] = set()
            for row in rows:
                identity = (str(row["algorithm_key"]), str(row["period"]), str(row["scope"]))
                superseded = identity in seen
                seen.add(identity)
                remove = (
                    str(row["algorithm_key"]) in REMOVE_ALGORITHMS
                    or int(row["recommendation_count"] or 0) == 0
                    or superseded
                )
                if remove:
                    deleted_run_ids.append(str(row["run_id"]))
                    report = (ROOT / str(row["report_path"] or "")).resolve()
                    if str(row["report_path"] or ""):
                        deleted_report_paths.add(report)

    report = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "applied": bool(apply),
        "kept_ml_recommendation_algorithms": ["ml_extra_trees"],
        "removed_ml_recommendation_algorithms": sorted(REMOVE_ALGORITHMS),
        "active_ml_training_run": active_ml_run,
        "active_cycle_training_runs": sorted(active_cycle_runs),
        "recommendation_run_ids_to_delete": sorted(deleted_run_ids),
        "paths_to_delete": [str(path.relative_to(ROOT)) for path in sorted(delete_paths)],
        "estimated_bytes_to_release": sum(_directory_size(path) for path in delete_paths),
    }
    if not apply:
        return report

    # 把结果校准器并入现役训练目录，使旧训练目录可以完整删除。
    calibrator = dict(active_ml.get("outcome_calibrator") or {})
    calibrator_source = ROOT / str(calibrator.get("artifact_path") or "")
    active_ml_dir = ml_root / active_ml_run
    if calibrator_source.exists() and calibrator_source.parent != active_ml_dir:
        calibrator_target = active_ml_dir / "outcome_calibrator.joblib"
        shutil.copy2(calibrator_source, calibrator_target)
        calibrator["artifact_path"] = calibrator_target.relative_to(ROOT).as_posix()
        active_ml["outcome_calibrator"] = calibrator

    # 现役清单、训练摘要和排名只保留两个胜出的树模型。
    for period_key, period in list((active_ml.get("periods") or {}).items()):
        period["models"] = {
            key: value for key, value in (period.get("models") or {}).items() if key in KEEP_ML_MODELS
        }
        for weight_key in ["ensemble_weights", "ensemble_return_weights", "ensemble_probability_weights"]:
            period[weight_key] = _normalized_weights(period.get(weight_key) or {}, KEEP_ML_MODELS)
        if period.get("champion_model_key") not in period["models"] and period["models"]:
            champion_key = max(period["models"], key=lambda key: float(period["models"][key].get("activation_quality_score") or 0))
            period["champion_model_key"] = champion_key
            period["champion_model_label"] = period["models"][champion_key].get("model_label", champion_key)
    active_ml["active_training_run_ids"] = [active_ml_run]
    _write_json(active_ml_path, active_ml)

    cleaned_ml_summary: dict = {}
    cleaned_ml_config: dict = {}
    active_summary_path = active_ml_dir / "summary.json"
    if active_summary_path.exists():
        summary = _read_json(active_summary_path)
        summary.setdefault("config", {})["models"] = sorted(KEEP_ML_MODELS)
        kept_periods = set((active_ml.get("periods") or {}).keys())
        summary["periods"] = [period for period in summary.get("periods", []) if period.get("period") in kept_periods]
        for period in summary["periods"]:
            period["models"] = [row for row in period.get("models", []) if row.get("model_key") in KEEP_ML_MODELS]
            active_period = active_ml["periods"].get(period.get("period"), {})
            for key in ["champion_model_key", "champion_model_label", "ensemble_weights", "ensemble_return_weights", "ensemble_probability_weights"]:
                period[key] = active_period.get(key)
        summary["outcome_calibrator"] = (active_ml.get("outcome_calibrator") or {}).get("metrics", {})
        _write_json(active_summary_path, summary)
        (active_ml_dir / "机器学习训练报告.md").write_text(_training_report(summary), encoding="utf-8")
        cleaned_ml_summary = summary
    active_manifest_copy = active_ml_dir / "manifest.json"
    if active_manifest_copy.exists():
        _write_json(active_manifest_copy, active_ml)
    config_path = active_ml_dir / "config.json"
    if config_path.exists():
        config = _read_json(config_path)
        config["models"] = sorted(KEEP_ML_MODELS)
        config["retired_models"] = sorted(set(config.get("retired_models", [])) | {"gradient_boosting", "xgboost"})
        _write_json(config_path, config)
        cleaned_ml_config = config
    _filter_csv(active_ml_dir / "model_ranking.csv", lambda row: row.get("model_key") in KEEP_ML_MODELS and row.get("period") in (active_ml.get("periods") or {}))
    for path in [active_ml_dir / "weekly_gradient_boosting.joblib", active_ml_dir / "weekly_xgboost.joblib"]:
        if path.exists():
            path.unlink()

    active_cycle_models = {
        (str(row.get("source_training_run_id") or row.get("training_run_id") or ""), str(row.get("cycle_key") or "")): str(row.get("model_key") or "")
        for row in (active_cycle.get("cycles") or {}).values()
    }
    for run_id in active_cycle_runs:
        run_dir = cycle_root / run_id
        allowed = {cycle: model for (source, cycle), model in active_cycle_models.items() if source == run_id}
        for artifact in run_dir.glob("*.joblib"):
            keep = any(artifact.name == f"{cycle}_{model}.joblib" for cycle, model in allowed.items())
            if not keep:
                artifact.unlink()
        _filter_csv(run_dir / "model_ranking.csv", lambda row, allowed=allowed: row.get("model_key") == allowed.get(row.get("cycle_key")))
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            summary = _read_json(summary_path)
            summary["cycles"] = [cycle for cycle in summary.get("cycles", []) if cycle.get("cycle_key") in allowed]
            for cycle in summary["cycles"]:
                cycle["models"] = [row for row in cycle.get("models", []) if row.get("model_key") == allowed.get(cycle.get("cycle_key"))]
            summary["config"]["models"] = sorted(set(allowed.values()))
            summary["config"]["cycles"] = sorted(allowed)
            _write_json(summary_path, summary)
            (run_dir / "周期顶底训练报告.md").write_text(_cycle_training_report(summary), encoding="utf-8")

    with sqlite3.connect(DB_PATH) as conn:
        placeholders = ",".join("?" for _ in deleted_run_ids)
        if deleted_run_ids:
            for table, column in [
                ("ml_prediction_log", "recommendation_run_id"),
                ("ml_shadow_predictions", "recommendation_run_id"),
                ("recommendation_items", "run_id"),
                ("recommendation_runs", "run_id"),
            ]:
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    conn.execute(f"DELETE FROM {table} WHERE {column} IN ({placeholders})", deleted_run_ids)
        conn.execute(
            "DELETE FROM ml_model_registry WHERE training_run_id != ? OR model_key NOT IN (?, ?)",
            (active_ml_run, "random_forest", "extra_trees"),
        )
        conn.execute("DELETE FROM ml_training_runs WHERE training_run_id != ?", (active_ml_run,))
        if cleaned_ml_summary:
            conn.execute(
                "UPDATE ml_training_runs SET summary_json = ? WHERE training_run_id = ?",
                (json.dumps(cleaned_ml_summary, ensure_ascii=False), active_ml_run),
            )
        if cleaned_ml_config:
            conn.execute(
                "UPDATE ml_training_runs SET config_json = ? WHERE training_run_id = ?",
                (json.dumps(cleaned_ml_config, ensure_ascii=False), active_ml_run),
            )
        cycle_placeholders = ",".join("?" for _ in active_cycle_runs)
        conn.execute(f"DELETE FROM cycle_training_runs WHERE training_run_id NOT IN ({cycle_placeholders})", sorted(active_cycle_runs))
        active_cycle_ids = [str(row.get("model_id") or "") for row in (active_cycle.get("cycles") or {}).values()]
        model_placeholders = ",".join("?" for _ in active_cycle_ids)
        conn.execute(f"DELETE FROM cycle_model_registry WHERE model_id NOT IN ({model_placeholders})", active_cycle_ids)

        retained_reports = {
            (ROOT / str(row[0])).resolve()
            for row in conn.execute("SELECT DISTINCT report_path FROM recommendation_runs WHERE report_path IS NOT NULL")
            if str(row[0] or "")
        }

    for path in sorted(delete_paths):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    reports_root = ROOT / "data" / "reports"
    for path in reports_root.rglob("*"):
        if path.is_file() and (path.suffix.lower() == ".md" or path.name == ".DS_Store") and path.resolve() not in retained_reports:
            path.unlink()

    report["completed_at"] = dt.datetime.now().isoformat(timespec="seconds")
    report["remaining_ml_training_runs"] = [active_ml_run]
    report["remaining_cycle_training_runs"] = sorted(active_cycle_runs)
    report_dir = ROOT / "data" / "cleanup_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"model_history_cleanup_{dt.date.today().isoformat()}.json"
    _write_json(report_path, report)
    report["report_path"] = report_path.relative_to(ROOT).as_posix()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="实际执行清理；默认只输出预览")
    args = parser.parse_args()
    print(json.dumps(cleanup(args.apply), ensure_ascii=False, indent=2))
