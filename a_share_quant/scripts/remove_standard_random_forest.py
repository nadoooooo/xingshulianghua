"""删除普通收益机器学习中的随机森林产物，不触碰周期顶底模型。"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ML_ROOT = ROOT / "data" / "ml_models"
DB_PATH = ROOT / "data" / "quant_data.sqlite"
REMOVED_MODEL = "random_forest"


def _clean_period(period: dict) -> dict:
    result = dict(period or {})
    models = {
        key: value
        for key, value in (result.get("models") or {}).items()
        if key != REMOVED_MODEL
    }
    result["models"] = models
    for key in ("ensemble_weights", "ensemble_return_weights", "ensemble_probability_weights"):
        weights = {name: value for name, value in (result.get(key) or {}).items() if name in models}
        total = sum(float(value) for value in weights.values())
        result[key] = {name: float(value) / total for name, value in weights.items()} if total else {}
    if result.get("champion_model_key") == REMOVED_MODEL:
        result["champion_model_key"] = ""
        result["champion_model_label"] = ""
    return result


def _clean_payload(payload: dict) -> dict:
    result = dict(payload or {})
    if isinstance(result.get("config"), dict):
        config = dict(result["config"])
        config["models"] = [item for item in config.get("models", []) if item != REMOVED_MODEL]
        config["retired_models"] = sorted(set(config.get("retired_models", [])) | {REMOVED_MODEL})
        result["config"] = config
    periods = result.get("periods")
    if isinstance(periods, dict):
        cleaned = {key: _clean_period(value) for key, value in periods.items()}
        result["periods"] = {key: value for key, value in cleaned.items() if value.get("models")}
    elif isinstance(periods, list) and all(isinstance(period, dict) for period in periods):
        cleaned_rows = []
        for period in periods:
            row = dict(period or {})
            row["models"] = [
                model for model in (row.get("models") or [])
                if model.get("model_key") != REMOVED_MODEL
            ]
            if row.get("champion_model_key") == REMOVED_MODEL:
                row["champion_model_key"] = ""
                row["champion_model_label"] = ""
            for key in ("ensemble_weights", "ensemble_return_weights", "ensemble_probability_weights"):
                row[key] = {name: value for name, value in (row.get(key) or {}).items() if name != REMOVED_MODEL}
            if row["models"]:
                cleaned_rows.append(row)
        result["periods"] = cleaned_rows
    promotion = result.get("promotion")
    if isinstance(promotion, dict):
        promotion = dict(promotion)
        promotion["decisions"] = [
            row for row in (promotion.get("decisions") or [])
            if row.get("model_key") != REMOVED_MODEL
        ]
        result["promotion"] = promotion
    return result


def _rewrite_json(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    cleaned = _clean_payload(payload)
    if cleaned == payload:
        return False
    path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def _filter_csv(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    kept = [row for row in rows if row.get("model_key") != REMOVED_MODEL]
    if len(kept) == len(rows):
        return False
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
    return True


def run() -> dict:
    deleted_files = []
    rewritten_files = []
    for path in ML_ROOT.rglob("*") if ML_ROOT.exists() else []:
        if path.is_file() and REMOVED_MODEL in path.name and path.suffix.lower() == ".joblib":
            path.unlink()
            deleted_files.append(path.relative_to(ROOT).as_posix())
    for name in ("active_manifest.json",):
        path = ML_ROOT / name
        if path.exists() and _rewrite_json(path):
            rewritten_files.append(path.relative_to(ROOT).as_posix())
    for folder in ML_ROOT.glob("ml_*") if ML_ROOT.exists() else []:
        for name in ("manifest.json", "summary.json", "config.json"):
            path = folder / name
            if path.exists() and _rewrite_json(path):
                rewritten_files.append(path.relative_to(ROOT).as_posix())
        ranking = folder / "model_ranking.csv"
        if _filter_csv(ranking):
            rewritten_files.append(ranking.relative_to(ROOT).as_posix())

    database_rows = {}
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH, timeout=60) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in ("ml_model_registry", "ml_prediction_log"):
                if table not in tables:
                    continue
                columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
                if "model_key" not in columns:
                    continue
                cursor = conn.execute(f"DELETE FROM {table} WHERE model_key = ?", (REMOVED_MODEL,))
                database_rows[table] = max(0, int(cursor.rowcount or 0))
    return {
        "deleted_files": deleted_files,
        "rewritten_files": rewritten_files,
        "database_rows": database_rows,
        "cycle_models_touched": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
