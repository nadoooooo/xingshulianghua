from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from src.ml_engine import FEATURE_COLUMNS, technical_feature_frame


CYCLE_FEATURE_VERSION = "1.0"
CYCLE_MODEL_VERSION = "1.1"
CYCLE_LABELS = {
    "short": "短线小周期",
    "medium": "中线周周期",
    "long": "长线大周期",
}
CYCLE_MODEL_LABELS = {
    "logistic_regression": "逻辑回归",
    "random_forest": "随机森林",
    "extra_trees": "极端随机树",
    "gradient_boosting": "直方图梯度提升",
    "balanced_gradient_boosting": "类别平衡直方图梯度提升",
}
DEFAULT_CYCLE_MODEL_KEYS = [
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "balanced_gradient_boosting",
]

CYCLE_EXTRA_FEATURE_COLUMNS = [
    "momentum_acceleration_5_20",
    "momentum_acceleration_20_60",
    "volatility_ratio_5_20",
    "volatility_ratio_20_60",
    "range_position_20",
    "range_position_60",
    "price_volume_divergence",
]
CYCLE_FEATURE_COLUMNS = [*FEATURE_COLUMNS, *CYCLE_EXTRA_FEATURE_COLUMNS]

DEFAULT_CYCLE_CONFIG = {
    "enabled": True,
    "models": DEFAULT_CYCLE_MODEL_KEYS,
    "cycles": ["short", "medium", "long"],
    "asset_types": ["stock", "etf"],
    "stock_sample_size": 80,
    "etf_sample_size": 20,
    "max_training_rows": 24000,
    "max_validation_rows": 8000,
    "min_training_rows": 1200,
    "min_validation_rows": 250,
    "validation_folds": 2,
    "validation_fraction": 0.18,
    "random_validation_cutoffs": False,
    "evaluation_only": False,
    "random_seed": 20260729,
    "short_horizon": 10,
    "short_lookback": 20,
    "short_move_threshold_pct": 4.0,
    "short_local_tolerance_pct": 5.0,
    "medium_horizon": 20,
    "medium_lookback": 60,
    "medium_move_threshold_pct": 7.0,
    "medium_local_tolerance_pct": 7.0,
    "long_horizon": 60,
    "long_lookback": 120,
    "long_move_threshold_pct": 12.0,
    "long_local_tolerance_pct": 10.0,
    "etf_threshold_scale": 0.72,
    "promotion_min_auc": 0.515,
    "promotion_min_balanced_accuracy": 0.52,
    "promotion_min_quality_improvement": 0.01,
    "ml_blend_weight": 0.70,
    "signal_bottom_probability": 0.58,
    "signal_top_probability": 0.60,
    "signal_probability_margin": 0.04,
    "scan_limit": 120,
}


def _safe_float(value, default: float = float("nan")) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except Exception:
        return default


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_value(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def load_cycle_config(root: Path, overrides: dict | None = None) -> dict:
    path = Path(root) / "configs" / "strategy.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        raw = {}
    supplied = raw.get("cycle_turning", {}) if isinstance(raw, dict) else {}
    config = {**DEFAULT_CYCLE_CONFIG, **(supplied if isinstance(supplied, dict) else {})}
    if isinstance(overrides, dict):
        config.update(overrides)
    return validate_cycle_training_config(config)


def validate_cycle_training_config(raw: dict | None) -> dict:
    supplied = raw if isinstance(raw, dict) else {}
    config = {**DEFAULT_CYCLE_CONFIG, **supplied}
    models = [str(value).strip() for value in config.get("models", DEFAULT_CYCLE_MODEL_KEYS)]
    unknown_models = [value for value in models if value not in CYCLE_MODEL_LABELS]
    if unknown_models:
        raise ValueError(f"不支持的周期顶底模型：{', '.join(unknown_models)}")
    if not models:
        raise ValueError("至少选择一种周期顶底模型")
    cycles = [str(value).strip().lower() for value in config.get("cycles", CYCLE_LABELS)]
    unknown_cycles = [value for value in cycles if value not in CYCLE_LABELS]
    if unknown_cycles:
        raise ValueError(f"不支持的周期：{', '.join(unknown_cycles)}")
    if not cycles:
        raise ValueError("至少选择短周期、中线周周期或长周期中的一种")
    asset_types = [str(value).strip().lower() for value in config.get("asset_types", ["stock", "etf"])]
    unknown_assets = [value for value in asset_types if value not in {"stock", "etf"}]
    if unknown_assets:
        raise ValueError(f"不支持的标的类型：{', '.join(unknown_assets)}")
    if not asset_types:
        raise ValueError("至少选择个股或 ETF 中的一种")

    config["models"] = list(dict.fromkeys(models))
    config["cycles"] = list(dict.fromkeys(cycles))
    config["asset_types"] = list(dict.fromkeys(asset_types))
    config["stock_sample_size"] = max(0, min(int(config.get("stock_sample_size", 80)), 1000))
    config["etf_sample_size"] = max(0, min(int(config.get("etf_sample_size", 20)), 100))
    if "stock" in config["asset_types"] and config["stock_sample_size"] <= 0:
        raise ValueError("选择个股训练时，个股抽样数量必须大于 0")
    if "etf" in config["asset_types"] and config["etf_sample_size"] <= 0:
        raise ValueError("选择 ETF 训练时，ETF 抽样数量必须大于 0")
    config["max_training_rows"] = max(1000, min(int(config.get("max_training_rows", 24000)), 500000))
    config["max_validation_rows"] = max(250, min(int(config.get("max_validation_rows", 8000)), 200000))
    config["min_training_rows"] = max(300, min(int(config.get("min_training_rows", 1200)), config["max_training_rows"]))
    config["min_validation_rows"] = max(100, min(int(config.get("min_validation_rows", 250)), config["max_validation_rows"]))
    config["validation_folds"] = max(1, min(int(config.get("validation_folds", 2)), 5))
    config["validation_fraction"] = min(max(float(config.get("validation_fraction", 0.18)), 0.08), 0.30)
    config["random_validation_cutoffs"] = bool(config.get("random_validation_cutoffs", False))
    config["evaluation_only"] = bool(config.get("evaluation_only", False))
    config["random_seed"] = int(config.get("random_seed", 20260729))

    for prefix, horizon_default, lookback_default, threshold_default, tolerance_default in [
        ("short", 10, 20, 4.0, 5.0),
        ("medium", 20, 60, 7.0, 7.0),
        ("long", 60, 120, 12.0, 10.0),
    ]:
        horizon = max(3, min(int(config.get(f"{prefix}_horizon", horizon_default)), 120))
        lookback = max(horizon, min(int(config.get(f"{prefix}_lookback", lookback_default)), 250))
        threshold = min(max(float(config.get(f"{prefix}_move_threshold_pct", threshold_default)), 0.5), 50.0)
        tolerance = min(max(float(config.get(f"{prefix}_local_tolerance_pct", tolerance_default)), 0.5), 35.0)
        config[f"{prefix}_horizon"] = horizon
        config[f"{prefix}_lookback"] = lookback
        config[f"{prefix}_move_threshold_pct"] = threshold
        config[f"{prefix}_local_tolerance_pct"] = tolerance
    if not config["short_horizon"] < config["medium_horizon"] < config["long_horizon"]:
        raise ValueError("预测天数必须满足：短周期 < 中线周周期 < 长周期")
    if not config["short_lookback"] < config["medium_lookback"] < config["long_lookback"]:
        raise ValueError("回看窗口必须满足：短周期 < 中线周周期 < 长周期")

    config["etf_threshold_scale"] = min(max(float(config.get("etf_threshold_scale", 0.72)), 0.30), 1.20)
    config["promotion_min_auc"] = min(max(float(config.get("promotion_min_auc", 0.515)), 0.50), 0.90)
    config["promotion_min_balanced_accuracy"] = min(max(float(config.get("promotion_min_balanced_accuracy", 0.50)), 0.45), 0.90)
    config["promotion_min_quality_improvement"] = max(0.0, min(float(config.get("promotion_min_quality_improvement", 0.01)), 0.50))
    config["ml_blend_weight"] = min(max(float(config.get("ml_blend_weight", 0.70)), 0.0), 1.0)
    config["signal_bottom_probability"] = min(max(float(config.get("signal_bottom_probability", 0.58)), 0.50), 0.95)
    config["signal_top_probability"] = min(max(float(config.get("signal_top_probability", 0.60)), 0.50), 0.95)
    config["signal_probability_margin"] = min(max(float(config.get("signal_probability_margin", 0.04)), 0.0), 0.40)
    config["scan_limit"] = max(10, min(int(config.get("scan_limit", 120)), 1100))
    config["enabled"] = bool(config.get("enabled", True))
    return config


def ensure_cycle_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS cycle_training_runs (
            training_run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            status TEXT NOT NULL,
            data_start TEXT,
            data_end TEXT,
            symbol_count INTEGER NOT NULL DEFAULT 0,
            training_rows INTEGER NOT NULL DEFAULT 0,
            config_json TEXT NOT NULL,
            summary_json TEXT,
            output_dir TEXT,
            error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_cycle_training_runs_created
            ON cycle_training_runs(created_at DESC);

        CREATE TABLE IF NOT EXISTS cycle_model_registry (
            model_id TEXT PRIMARY KEY,
            training_run_id TEXT NOT NULL,
            cycle_key TEXT NOT NULL,
            cycle_label TEXT NOT NULL,
            model_key TEXT NOT NULL,
            model_label TEXT NOT NULL,
            model_version TEXT NOT NULL,
            feature_version TEXT NOT NULL,
            artifact_path TEXT NOT NULL,
            training_rows INTEGER NOT NULL,
            validation_rows INTEGER NOT NULL,
            top_positive_rate REAL,
            bottom_positive_rate REAL,
            top_auc REAL,
            bottom_auc REAL,
            top_balanced_accuracy REAL,
            bottom_balanced_accuracy REAL,
            top_average_precision REAL,
            bottom_average_precision REAL,
            top_brier REAL,
            bottom_brier REAL,
            top_quality_score REAL,
            bottom_quality_score REAL,
            quality_score REAL,
            top_usable INTEGER NOT NULL DEFAULT 0,
            bottom_usable INTEGER NOT NULL DEFAULT 0,
            is_usable INTEGER NOT NULL DEFAULT 0,
            is_champion INTEGER NOT NULL DEFAULT 0,
            is_active INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (training_run_id) REFERENCES cycle_training_runs(training_run_id)
        );
        CREATE INDEX IF NOT EXISTS idx_cycle_model_registry_lookup
            ON cycle_model_registry(cycle_key, is_active, created_at DESC);
        """
    )


def cycle_feature_frame(history: pd.DataFrame, asset_type: str) -> pd.DataFrame:
    frame = technical_feature_frame(history, asset_type)
    if frame.empty:
        return pd.DataFrame(columns=["trade_date", *CYCLE_FEATURE_COLUMNS])
    frame = frame.copy()
    frame["momentum_acceleration_5_20"] = frame["ret_5d"] - frame["ret_20d"] * 0.25
    frame["momentum_acceleration_20_60"] = frame["ret_20d"] - frame["ret_60d"] / 3.0
    frame["volatility_ratio_5_20"] = frame["volatility_5"] / frame["volatility_20"].replace(0, np.nan)
    frame["volatility_ratio_20_60"] = frame["volatility_20"] / frame["volatility_60"].replace(0, np.nan)
    range20 = (frame["distance_low_20"] - frame["distance_high_20"]).replace(0, np.nan)
    range60 = (frame["distance_low_60"] - frame["distance_high_60"]).replace(0, np.nan)
    frame["range_position_20"] = frame["distance_low_20"] / range20
    frame["range_position_60"] = frame["distance_low_60"] / range60
    frame["price_volume_divergence"] = frame["ret_5d"] - frame["volume_trend_5_20"]
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    return frame[["trade_date", *CYCLE_FEATURE_COLUMNS]]


def _future_window_extreme(series: pd.Series, horizon: int, method: str) -> pd.Series:
    reversed_series = series.iloc[::-1]
    rolling = (
        reversed_series.rolling(horizon, min_periods=horizon).max()
        if method == "max"
        else reversed_series.rolling(horizon, min_periods=horizon).min()
    )
    return rolling.iloc[::-1].shift(-1)


def _cycle_supervised_symbol_frame(group: pd.DataFrame, asset_type: str, cycle_key: str, config: dict) -> pd.DataFrame:
    ordered = group.sort_values("trade_date").reset_index(drop=True)
    horizon = int(config[f"{cycle_key}_horizon"])
    lookback = int(config[f"{cycle_key}_lookback"])
    if len(ordered) < max(135, lookback + horizon + 10):
        return pd.DataFrame()
    features = cycle_feature_frame(ordered, asset_type)
    close = pd.to_numeric(ordered["close"], errors="coerce").reset_index(drop=True)
    high = pd.to_numeric(ordered.get("high", close), errors="coerce").reset_index(drop=True)
    low = pd.to_numeric(ordered.get("low", close), errors="coerce").reset_index(drop=True)
    past_high = close.rolling(lookback, min_periods=max(20, lookback // 2)).max()
    past_low = close.rolling(lookback, min_periods=max(20, lookback // 2)).min()
    future_high = _future_window_extreme(high, horizon, "max")
    future_low = _future_window_extreme(low, horizon, "min")
    threshold = float(config[f"{cycle_key}_move_threshold_pct"])
    if str(asset_type).lower() == "etf":
        threshold *= float(config["etf_threshold_scale"])
    tolerance = float(config[f"{cycle_key}_local_tolerance_pct"]) / 100.0
    future_up_pct = (future_high / close - 1.0) * 100.0
    future_down_pct = (future_low / close - 1.0) * 100.0
    near_low = close / past_low.replace(0, np.nan) - 1.0 <= tolerance
    near_high = past_high / close.replace(0, np.nan) - 1.0 <= tolerance
    features["target_bottom"] = (
        near_low
        & (future_up_pct >= threshold)
        & (future_up_pct >= future_down_pct.abs() * 0.65)
    ).astype(float)
    features["target_top"] = (
        near_high
        & (future_down_pct <= -threshold)
        & (future_down_pct.abs() >= future_up_pct.clip(lower=0) * 0.65)
    ).astype(float)
    features["future_up_pct"] = future_up_pct
    features["future_down_pct"] = future_down_pct
    features["symbol"] = str(ordered["symbol"].iloc[0])
    features["asset_type"] = str(asset_type)
    required = ["trade_date", "target_bottom", "target_top", "future_up_pct", "future_down_pct", *CYCLE_FEATURE_COLUMNS]
    features = features.dropna(subset=["trade_date", "future_up_pct", "future_down_pct"])
    usable = features[CYCLE_FEATURE_COLUMNS].notna().sum(axis=1)
    features = features[usable >= max(14, len(CYCLE_FEATURE_COLUMNS) // 2)]
    return features[required + ["symbol", "asset_type"]]


def _normalize_history_symbol(code: str) -> str:
    value = str(code).strip()
    if value.endswith((".SH", ".SZ", ".BJ")):
        return value
    code6 = value[:6].zfill(6)
    if code6.startswith(("5", "6", "9")):
        return f"{code6}.SH"
    if code6.startswith(("4", "8")):
        return f"{code6}.BJ"
    return f"{code6}.SZ"


def _select_training_symbols(conn: sqlite3.Connection, config: dict) -> dict[str, list[str]]:
    rng = np.random.default_rng(int(config["random_seed"]))
    selected: dict[str, list[str]] = {"stock": [], "etf": []}
    table_names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for asset_type, history_table, list_table, sample_key in [
        ("stock", "stock_hist", "stock_list", "stock_sample_size"),
        ("etf", "etf_hist", "etf_list", "etf_sample_size"),
    ]:
        if asset_type not in config["asset_types"] or history_table not in table_names:
            continue
        symbols = [str(row[0]) for row in conn.execute(f"SELECT DISTINCT symbol FROM {history_table} ORDER BY symbol")]
        if list_table in table_names:
            enabled_codes = {str(row[0]).zfill(6) for row in conn.execute(f"SELECT code FROM {list_table} WHERE COALESCE(enabled, 1) != 0")}
            symbols = [symbol for symbol in symbols if str(symbol)[:6] in enabled_codes]
        limit = min(len(symbols), int(config[sample_key]))
        if limit and limit < len(symbols):
            indexes = np.sort(rng.choice(len(symbols), size=limit, replace=False))
            symbols = [symbols[int(index)] for index in indexes]
        selected[asset_type] = symbols[:limit]
    return selected


def _read_history_for_symbols(conn: sqlite3.Connection, table: str, asset_type: str, symbols: list[str]) -> pd.DataFrame:
    if not symbols:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for start in range(0, len(symbols), 400):
        chunk = symbols[start:start + 400]
        placeholders = ",".join("?" for _ in chunk)
        frame = pd.read_sql_query(
            f"SELECT symbol, trade_date, open, high, low, close, volume, amount, turnover_rate FROM {table} WHERE symbol IN ({placeholders})",
            conn,
            params=chunk,
        )
        if not frame.empty:
            frame["asset_type"] = asset_type
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_cycle_history_frame(db_path: Path, config: dict) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    if not Path(db_path).exists():
        raise ValueError(f"数据库不存在：{db_path}")
    with sqlite3.connect(db_path) as conn:
        selected = _select_training_symbols(conn, config)
        frames = [
            _read_history_for_symbols(conn, "stock_hist", "stock", selected["stock"]),
            _read_history_for_symbols(conn, "etf_hist", "etf", selected["etf"]),
        ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise ValueError("数据库中没有满足当前抽样参数的历史日线")
    history = pd.concat(frames, ignore_index=True)
    history["trade_date"] = pd.to_datetime(history["trade_date"], errors="coerce")
    history = history.dropna(subset=["symbol", "trade_date", "close"])
    return history.sort_values(["asset_type", "symbol", "trade_date"]).reset_index(drop=True), selected


def build_cycle_training_dataset(history: pd.DataFrame, cycle_key: str, config: dict, progress: Callable[[dict], None] | None = None) -> pd.DataFrame:
    groups = list(history.groupby(["asset_type", "symbol"], sort=False))
    rows: list[pd.DataFrame] = []
    for index, ((asset_type, _symbol), group) in enumerate(groups, start=1):
        result = _cycle_supervised_symbol_frame(group, str(asset_type), cycle_key, config)
        if not result.empty:
            rows.append(result)
        if progress and (index % 50 == 0 or index == len(groups)):
            progress({
                "phase": "features",
                "message": f"{CYCLE_LABELS[cycle_key]}特征与顶底标签：{index}/{len(groups)} 个标的",
            })
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values("trade_date").reset_index(drop=True)


def _sample_frame(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame.copy()
    return frame.sample(n=limit, random_state=seed, replace=False).sort_values("trade_date").reset_index(drop=True)


def _walk_forward_splits(frame: pd.DataFrame, cycle_key: str, config: dict) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    dates = pd.Index(sorted(pd.to_datetime(frame["trade_date"]).dropna().unique()))
    folds = int(config["validation_folds"])
    horizon = int(config[f"{cycle_key}_horizon"])
    validation_span = max(10, int(len(dates) * float(config["validation_fraction"])))
    validation_span = min(validation_span, max(10, len(dates) // (folds + 2)))
    first_start = len(dates) - folds * validation_span
    if bool(config.get("random_validation_cutoffs", False)):
        earliest = max(horizon + 45, validation_span)
        latest = len(dates) - validation_span
        candidates = list(range(earliest, latest + 1)) if latest >= earliest else []
        rng = np.random.default_rng(int(config.get("random_seed", 20260729)))
        start_indices = sorted(
            rng.choice(candidates, size=min(folds, len(candidates)), replace=False).tolist()
        ) if candidates else []
    else:
        start_indices = [first_start + fold * validation_span for fold in range(folds)]
    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for fold, start_index in enumerate(start_indices):
        end_index = min(len(dates), start_index + validation_span)
        train_end_index = start_index - horizon - 1
        if start_index <= 0 or train_end_index < 40 or end_index <= start_index:
            continue
        train_end = pd.Timestamp(dates[train_end_index])
        validation_start = pd.Timestamp(dates[start_index])
        validation_end = pd.Timestamp(dates[end_index - 1])
        train = frame[pd.to_datetime(frame["trade_date"]) <= train_end]
        validation = frame[
            (pd.to_datetime(frame["trade_date"]) >= validation_start)
            & (pd.to_datetime(frame["trade_date"]) <= validation_end)
        ]
        if len(train) < int(config["min_training_rows"]) or len(validation) < int(config["min_validation_rows"]):
            continue
        train = _sample_frame(train, int(config["max_training_rows"]), int(config["random_seed"]) + fold)
        validation = _sample_frame(validation, int(config["max_validation_rows"]), int(config["random_seed"]) + 100 + fold)
        splits.append((train, validation))
    return splits


def _ensure_dependencies():
    try:
        import joblib
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, SGDClassifier
        from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:  # pragma: no cover - dependency failure path.
        raise RuntimeError(f"周期顶底机器学习依赖不可用：{type(exc).__name__}: {exc}") from exc
    return {
        "joblib": joblib,
        "CalibratedClassifierCV": CalibratedClassifierCV,
        "ExtraTreesClassifier": ExtraTreesClassifier,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "RandomForestClassifier": RandomForestClassifier,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "SGDClassifier": SGDClassifier,
        "average_precision_score": average_precision_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "brier_score_loss": brier_score_loss,
        "roc_auc_score": roc_auc_score,
        "Pipeline": Pipeline,
        "StandardScaler": StandardScaler,
    }


def _classifier(model_key: str, seed: int):
    lib = _ensure_dependencies()
    Pipeline = lib["Pipeline"]
    SimpleImputer = lib["SimpleImputer"]
    if model_key == "logistic_regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", lib["StandardScaler"]()),
            ("model", lib["LogisticRegression"](C=0.7, max_iter=1500, class_weight="balanced", random_state=seed)),
        ])
    if model_key == "random_forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", lib["RandomForestClassifier"](
                n_estimators=80, max_depth=11, min_samples_leaf=10, max_features=0.75,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            )),
        ])
    if model_key == "extra_trees":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", lib["ExtraTreesClassifier"](
                n_estimators=100, max_depth=13, min_samples_leaf=8, max_features=0.8,
                class_weight="balanced", n_jobs=-1, random_state=seed,
            )),
        ])
    if model_key == "gradient_boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", lib["HistGradientBoostingClassifier"](
                max_iter=150, learning_rate=0.05, max_leaf_nodes=25,
                min_samples_leaf=25, l2_regularization=1.5, random_state=seed,
            )),
        ])
    if model_key == "balanced_gradient_boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", lib["HistGradientBoostingClassifier"](
                max_iter=220, learning_rate=0.04, max_leaf_nodes=31,
                min_samples_leaf=30, l2_regularization=2.0,
                class_weight="balanced", early_stopping=True,
                validation_fraction=0.12, n_iter_no_change=20,
                random_state=seed,
            )),
        ])
    if model_key == "calibrated_sgd":
        base = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", lib["StandardScaler"]()),
            ("model", lib["SGDClassifier"](
                loss="log_loss", penalty="elasticnet", alpha=0.0006,
                l1_ratio=0.10, max_iter=3000, tol=1e-4,
                class_weight="balanced", average=True, random_state=seed,
            )),
        ])
        return lib["CalibratedClassifierCV"](
            estimator=base, method="sigmoid", cv=3, n_jobs=-1,
        )
    raise ValueError(f"unknown cycle model: {model_key}")


def _positive_probability(classifier, features: pd.DataFrame) -> np.ndarray:
    probabilities = classifier.predict_proba(features)
    classes = list(getattr(classifier, "classes_", []))
    if not classes and hasattr(classifier, "named_steps"):
        classes = list(getattr(classifier.named_steps.get("model"), "classes_", []))
    if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return probabilities[:, -1]
    return np.asarray(probabilities).reshape(-1)


def _fit_classifier(model_key: str, seed: int, features: pd.DataFrame, target: pd.Series):
    values = pd.to_numeric(target, errors="coerce").fillna(0).astype(int)
    if values.nunique() < 2:
        raise ValueError("训练标签只有一个类别")
    classifier = _classifier(model_key, seed)
    classifier.fit(features, values)
    return classifier


def _binary_metrics(actual: np.ndarray, probability: np.ndarray) -> dict:
    lib = _ensure_dependencies()
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)
    finite = np.isfinite(probability)
    actual, probability = actual[finite], probability[finite]
    if not len(actual):
        return {}
    prediction = (probability >= 0.5).astype(int)
    positive_rate = float(actual.mean())
    auc = float(lib["roc_auc_score"](actual, probability)) if len(np.unique(actual)) > 1 else 0.5
    balanced = float(lib["balanced_accuracy_score"](actual, prediction)) if len(np.unique(actual)) > 1 else 0.5
    average_precision = float(lib["average_precision_score"](actual, probability)) if actual.sum() else 0.0
    brier = float(lib["brier_score_loss"](actual, probability))
    top_n = max(1, int(len(actual) * 0.10))
    top_index = np.argsort(probability)[-top_n:]
    top_precision = float(actual[top_index].mean())
    lift = top_precision / positive_rate if positive_rate > 0 else 0.0
    auc_component = float(np.clip((auc - 0.50) / 0.12, 0.0, 1.0))
    balanced_component = float(np.clip((balanced - 0.50) / 0.10, 0.0, 1.0))
    lift_component = float(np.clip((lift - 1.0) / 2.0, 0.0, 1.0))
    quality = 0.50 * auc_component + 0.30 * balanced_component + 0.20 * lift_component
    return {
        "validation_rows": int(len(actual)),
        "positive_rate": positive_rate,
        "auc": auc,
        "balanced_accuracy": balanced,
        "average_precision": average_precision,
        "brier": brier,
        "top10_precision": top_precision,
        "top10_lift": lift,
        "quality_score": float(np.clip(quality, 0.0, 1.0)),
    }


def _evaluate_cycle_model(frame: pd.DataFrame, cycle_key: str, model_key: str, config: dict) -> tuple[dict, object, object]:
    splits = _walk_forward_splits(frame, cycle_key, config)
    if not splits:
        raise ValueError(f"{CYCLE_LABELS[cycle_key]}没有满足要求的时序训练/验证切分")
    actual_top: list[np.ndarray] = []
    actual_bottom: list[np.ndarray] = []
    predicted_top: list[np.ndarray] = []
    predicted_bottom: list[np.ndarray] = []
    for fold, (train, validation) in enumerate(splits):
        top_model = _fit_classifier(model_key, int(config["random_seed"]) + fold * 17, train[CYCLE_FEATURE_COLUMNS], train["target_top"])
        bottom_model = _fit_classifier(model_key, int(config["random_seed"]) + fold * 17 + 7, train[CYCLE_FEATURE_COLUMNS], train["target_bottom"])
        actual_top.append(validation["target_top"].to_numpy(dtype=int))
        actual_bottom.append(validation["target_bottom"].to_numpy(dtype=int))
        predicted_top.append(_positive_probability(top_model, validation[CYCLE_FEATURE_COLUMNS]))
        predicted_bottom.append(_positive_probability(bottom_model, validation[CYCLE_FEATURE_COLUMNS]))
    top_metrics = _binary_metrics(np.concatenate(actual_top), np.concatenate(predicted_top))
    bottom_metrics = _binary_metrics(np.concatenate(actual_bottom), np.concatenate(predicted_bottom))
    top_usable = bool(
        top_metrics.get("validation_rows", 0) >= int(config["min_validation_rows"])
        and top_metrics.get("auc", 0.0) >= float(config["promotion_min_auc"])
        and top_metrics.get("balanced_accuracy", 0.0) >= float(config["promotion_min_balanced_accuracy"])
    )
    bottom_usable = bool(
        bottom_metrics.get("validation_rows", 0) >= int(config["min_validation_rows"])
        and bottom_metrics.get("auc", 0.0) >= float(config["promotion_min_auc"])
        and bottom_metrics.get("balanced_accuracy", 0.0) >= float(config["promotion_min_balanced_accuracy"])
    )
    quality = float(np.mean([
        float(top_metrics.get("quality_score", 0.0)),
        float(bottom_metrics.get("quality_score", 0.0)),
    ]))
    final_frame = _sample_frame(frame, int(config["max_training_rows"]), int(config["random_seed"]) + 999)
    final_top = _fit_classifier(model_key, int(config["random_seed"]) + 2001, final_frame[CYCLE_FEATURE_COLUMNS], final_frame["target_top"])
    final_bottom = _fit_classifier(model_key, int(config["random_seed"]) + 2002, final_frame[CYCLE_FEATURE_COLUMNS], final_frame["target_bottom"])
    metrics = {
        "training_rows": int(len(final_frame)),
        "validation_rows": int(min(top_metrics.get("validation_rows", 0), bottom_metrics.get("validation_rows", 0))),
        "top": top_metrics,
        "bottom": bottom_metrics,
        "top_usable": top_usable,
        "bottom_usable": bottom_usable,
        "is_usable": bool(top_usable or bottom_usable),
        "quality_score": quality,
        "folds": len(splits),
    }
    return metrics, final_top, final_bottom


def active_cycle_manifest(root: Path) -> dict | None:
    path = Path(root) / "data" / "cycle_models" / "active_manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _promote_cycle_manifest(root: Path, candidate: dict, config: dict) -> tuple[dict, dict]:
    incumbent = active_cycle_manifest(root) or {}
    active_cycles = dict(incumbent.get("cycles") or {})
    decisions: list[dict] = []
    promoted_any = False
    improvement = float(config["promotion_min_quality_improvement"])
    for cycle_key, candidate_cycle in (candidate.get("cycles") or {}).items():
        models = list((candidate_cycle or {}).get("models") or [])
        usable = [row for row in models if row.get("is_usable")]
        usable.sort(key=_cycle_model_rank_key, reverse=True)
        challenger = usable[0] if usable else None
        current = dict(active_cycles.get(cycle_key) or {})
        current_quality = _safe_float(current.get("quality_score"), -1.0)
        challenger_quality = _safe_float((challenger or {}).get("quality_score"), -1.0)
        if challenger and (not current or challenger_quality >= current_quality + improvement):
            active_cycles[cycle_key] = {
                **challenger,
                "source_training_run_id": candidate.get("training_run_id"),
            }
            promoted_any = True
            status = "晋级上线" if current else "首次上线"
        elif challenger and current:
            status = "保留现役：挑战者质量提升不足"
        elif current:
            status = "保留现役：本轮模型未通过门槛"
        else:
            status = "未上线：本轮没有通过门槛的模型"
        decisions.append({
            "cycle_key": cycle_key,
            "cycle_label": CYCLE_LABELS.get(cycle_key, cycle_key),
            "challenger_model_key": (challenger or {}).get("model_key", ""),
            "challenger_model_label": (challenger or {}).get("model_label", ""),
            "challenger_quality": challenger_quality if challenger else None,
            "incumbent_quality": current_quality if current else None,
            "status": status,
        })
    active = {
        "training_run_id": candidate.get("training_run_id") if promoted_any or not incumbent else incumbent.get("training_run_id"),
        "last_evaluated_training_run_id": candidate.get("training_run_id"),
        "created_at": candidate.get("created_at"),
        "completed_at": candidate.get("completed_at"),
        "feature_version": CYCLE_FEATURE_VERSION,
        "model_version": CYCLE_MODEL_VERSION,
        "cycles": active_cycles,
    }
    promotion = {
        "promoted_any": promoted_any,
        "active_training_run_id": active.get("training_run_id"),
        "candidate_training_run_id": candidate.get("training_run_id"),
        "minimum_quality_improvement": improvement,
        "decisions": decisions,
    }
    active["promotion"] = promotion
    return active, promotion


def _cycle_training_report(summary: dict) -> str:
    config = summary.get("config") or {}
    lines = [
        "# 星枢量化周期顶底机器学习训练报告",
        "",
        f"- 训练编号：{summary.get('training_run_id')}",
        f"- 创建时间：{summary.get('created_at')}",
        f"- 完成时间：{summary.get('completed_at')}",
        f"- 行情范围：{summary.get('data_start')} 至 {summary.get('data_end')}",
        f"- 训练标的：{summary.get('symbol_count', 0):,} 个；历史日线 {summary.get('history_rows', 0):,} 行",
        "- 防止未来数据泄漏：每个验证区间之前按对应预测天数清除标签重叠区，训练日期严格早于验证日期。",
        "",
        "## 顶底标签口径",
        f"- 短线小周期：未来 {config.get('short_horizon')} 个交易日，回看 {config.get('short_lookback')} 日；涨跌幅阈值 {config.get('short_move_threshold_pct')}%，局部高低容差 {config.get('short_local_tolerance_pct')}%。",
        f"- 中线周周期：未来 {config.get('medium_horizon')} 个交易日，回看 {config.get('medium_lookback')} 日；涨跌幅阈值 {config.get('medium_move_threshold_pct')}%，局部高低容差 {config.get('medium_local_tolerance_pct')}%。",
        f"- 长线大周期：未来 {config.get('long_horizon')} 个交易日，回看 {config.get('long_lookback')} 日；涨跌幅阈值 {config.get('long_move_threshold_pct')}%，局部高低容差 {config.get('long_local_tolerance_pct')}%。",
        "- 顶部标签：预测日位于过去窗口相对高位，随后达到设定跌幅；底部标签反之。ETF 阈值按自身较低波动做比例调整。",
        "",
        "## 模型排名",
    ]
    for cycle in summary.get("cycles", []):
        usable_suffix = f"（可用监督样本 {cycle.get('usable_rows'):,} 行）" if cycle.get("usable_rows") is not None else ""
        lines.extend([
            "",
            f"### {cycle.get('cycle_label', cycle.get('cycle_key'))}{usable_suffix}",
            "| 排名 | 模型 | 可用方向 | 训练/验证样本 | 顶部AUC | 底部AUC | 顶部平衡准确率 | 底部平衡准确率 | 综合质量 | 本轮冠军 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for rank, row in enumerate(cycle.get("models", []), start=1):
            capabilities = "、".join([
                label for enabled, label in [(row.get("top_usable"), "顶部"), (row.get("bottom_usable"), "底部")] if enabled
            ]) or "未通过"
            lines.append(
                f"| {rank} | {row.get('model_label')} | {capabilities} | {row.get('training_rows', 0):,}/{row.get('validation_rows', 0):,} | "
                f"{_safe_float(row.get('top_auc'), .5):.4f} | {_safe_float(row.get('bottom_auc'), .5):.4f} | "
                f"{_safe_float(row.get('top_balanced_accuracy'), .5):.4f} | {_safe_float(row.get('bottom_balanced_accuracy'), .5):.4f} | "
                f"{_safe_float(row.get('quality_score'), 0):.4f} | {'是' if row.get('is_champion') else '否'} |"
            )
    promotion = summary.get("promotion") or {}
    lines.extend([
        "",
        "## 模型晋级与使用原则",
        f"- 本轮是否替换现役模型：{'是' if promotion.get('promoted_any') else '否'}",
        f"- 当前活动版本：{promotion.get('active_training_run_id') or '暂无可用机器学习模型，使用规则回退'}",
    ])
    for decision in promotion.get("decisions", []):
        lines.append(f"- {decision.get('cycle_label')} / {decision.get('challenger_model_label') or '无合格挑战者'}：{decision.get('status')}")
    lines.extend([
        "- 顶部和底部能力分别验收；只有通过样本外 AUC 与平衡准确率门槛的方向才会融合到生产信号。",
        "- 未通过门槛的模型仍保留在本地排名，方便比较和调参，但不会自动接管报告推荐。",
        "- 当前预测是概率和风险提示，不构成确定性买卖承诺；市场结构变化后应重新训练并回测。",
    ])
    return "\n".join(lines)


def _cycle_model_rank_key(row: dict) -> tuple:
    return (
        bool(row.get("is_usable")),
        _safe_float(row.get("quality_score"), 0.0),
        _safe_float(row.get("bottom_auc"), 0.0),
        _safe_float(row.get("top_auc"), 0.0),
    )


def run_cycle_training(
    root: Path,
    db_path: Path,
    overrides: dict | None = None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    root = Path(root).resolve()
    db_path = Path(db_path).resolve()
    config = load_cycle_config(root, overrides)
    training_run_id = f"cycle_{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    created_at = dt.datetime.now().isoformat(timespec="seconds")
    output_dir = root / "data" / "cycle_models" / training_run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        ensure_cycle_schema(conn)
        conn.execute(
            """
            INSERT INTO cycle_training_runs (
                training_run_id, created_at, status, config_json, output_dir
            ) VALUES (?, ?, 'running', ?, ?)
            """,
            (training_run_id, created_at, json.dumps(config, ensure_ascii=False), output_dir.relative_to(root).as_posix()),
        )
    if progress:
        progress({"phase": "loading", "message": "正在按前台参数抽样本地个股和 ETF 历史日线", "percent": 3.0, "training_run_id": training_run_id})
    try:
        history, selected = load_cycle_history_frame(db_path, config)
        symbol_count = sum(len(values) for values in selected.values())
        data_start = pd.Timestamp(history["trade_date"].min()).date().isoformat()
        data_end = pd.Timestamp(history["trade_date"].max()).date().isoformat()
        _write_json(output_dir / "config.json", config)
        _write_json(output_dir / "selected_symbols.json", selected)
        lib = _ensure_dependencies()
        candidate_cycles: dict[str, dict] = {}
        summary_cycles: list[dict] = []
        registry_rows: list[tuple] = []
        total_jobs = max(1, len(config["cycles"]) * len(config["models"]))
        completed_jobs = 0
        for cycle_index, cycle_key in enumerate(config["cycles"]):
            if progress:
                progress({
                    "phase": "features",
                    "message": f"正在构建{CYCLE_LABELS[cycle_key]}特征和未来顶底标签",
                    "percent": 8.0 + 18.0 * cycle_index / max(1, len(config["cycles"])),
                })
            dataset = build_cycle_training_dataset(history, cycle_key, config, progress=progress)
            if len(dataset) < int(config["min_training_rows"]) + int(config["min_validation_rows"]):
                raise ValueError(f"{CYCLE_LABELS[cycle_key]}可用样本不足：{len(dataset):,} 行")
            model_rows: list[dict] = []
            for model_index, model_key in enumerate(config["models"]):
                if progress:
                    progress({
                        "phase": "training",
                        "message": f"{CYCLE_LABELS[cycle_key]}：训练并验证 {CYCLE_MODEL_LABELS[model_key]}",
                        "percent": 28.0 + 62.0 * completed_jobs / total_jobs,
                    })
                try:
                    metrics, top_model, bottom_model = _evaluate_cycle_model(dataset, cycle_key, model_key, config)
                    artifact_path = output_dir / f"{cycle_key}_{model_key}.joblib"
                    lib["joblib"].dump({
                        "top_classifier": top_model,
                        "bottom_classifier": bottom_model,
                        "feature_columns": CYCLE_FEATURE_COLUMNS,
                        "cycle_key": cycle_key,
                        "cycle_label": CYCLE_LABELS[cycle_key],
                        "model_key": model_key,
                        "model_label": CYCLE_MODEL_LABELS[model_key],
                        "model_version": CYCLE_MODEL_VERSION,
                        "feature_version": CYCLE_FEATURE_VERSION,
                        "config": config,
                    }, artifact_path)
                    top = metrics["top"]
                    bottom = metrics["bottom"]
                    row = {
                        "model_id": f"{training_run_id}_{cycle_key}_{model_key}",
                        "training_run_id": training_run_id,
                        "cycle_key": cycle_key,
                        "cycle_label": CYCLE_LABELS[cycle_key],
                        "model_key": model_key,
                        "model_label": CYCLE_MODEL_LABELS[model_key],
                        "model_version": CYCLE_MODEL_VERSION,
                        "feature_version": CYCLE_FEATURE_VERSION,
                        "artifact_path": artifact_path.relative_to(root).as_posix(),
                        "training_rows": metrics["training_rows"],
                        "validation_rows": metrics["validation_rows"],
                        "top_positive_rate": top.get("positive_rate"),
                        "bottom_positive_rate": bottom.get("positive_rate"),
                        "top_auc": top.get("auc"),
                        "bottom_auc": bottom.get("auc"),
                        "top_balanced_accuracy": top.get("balanced_accuracy"),
                        "bottom_balanced_accuracy": bottom.get("balanced_accuracy"),
                        "top_average_precision": top.get("average_precision"),
                        "bottom_average_precision": bottom.get("average_precision"),
                        "top_brier": top.get("brier"),
                        "bottom_brier": bottom.get("brier"),
                        "top_quality_score": top.get("quality_score"),
                        "bottom_quality_score": bottom.get("quality_score"),
                        "quality_score": metrics.get("quality_score"),
                        "top_usable": metrics.get("top_usable"),
                        "bottom_usable": metrics.get("bottom_usable"),
                        "is_usable": metrics.get("is_usable"),
                        "is_champion": False,
                        "is_active": False,
                        "error": "",
                    }
                except Exception as exc:
                    row = {
                        "model_id": f"{training_run_id}_{cycle_key}_{model_key}",
                        "training_run_id": training_run_id,
                        "cycle_key": cycle_key,
                        "cycle_label": CYCLE_LABELS[cycle_key],
                        "model_key": model_key,
                        "model_label": CYCLE_MODEL_LABELS[model_key],
                        "model_version": CYCLE_MODEL_VERSION,
                        "feature_version": CYCLE_FEATURE_VERSION,
                        "artifact_path": "",
                        "training_rows": 0,
                        "validation_rows": 0,
                        "quality_score": 0.0,
                        "top_usable": False,
                        "bottom_usable": False,
                        "is_usable": False,
                        "is_champion": False,
                        "is_active": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                model_rows.append(row)
                completed_jobs += 1
            model_rows.sort(key=_cycle_model_rank_key, reverse=True)
            if model_rows:
                model_rows[0]["is_champion"] = True
            cycle_result = {
                "cycle_key": cycle_key,
                "cycle_label": CYCLE_LABELS[cycle_key],
                "usable_rows": int(len(dataset)),
                "models": model_rows,
            }
            candidate_cycles[cycle_key] = cycle_result
            summary_cycles.append(cycle_result)

        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        candidate_manifest = {
            "training_run_id": training_run_id,
            "created_at": created_at,
            "completed_at": completed_at,
            "data_start": data_start,
            "data_end": data_end,
            "feature_version": CYCLE_FEATURE_VERSION,
            "model_version": CYCLE_MODEL_VERSION,
            "cycles": candidate_cycles,
        }
        if config.get("evaluation_only"):
            active = active_cycle_manifest(root) or {}
            promotion = {
                "promoted_any": False,
                "evaluation_only": True,
                "candidate_training_run_id": training_run_id,
                "active_training_run_id": active.get("training_run_id"),
                "minimum_quality_improvement": config.get("promotion_min_quality_improvement"),
                "decisions": [],
            }
        else:
            active, promotion = _promote_cycle_manifest(root, candidate_manifest, config)
        active_lookup = {
            (cycle_key, str(meta.get("model_key") or ""), str(meta.get("source_training_run_id") or ""))
            for cycle_key, meta in (active.get("cycles") or {}).items()
        }
        for cycle in summary_cycles:
            for row in cycle["models"]:
                row["is_active"] = (
                    row["cycle_key"], row["model_key"], training_run_id
                ) in active_lookup
                registry_rows.append((
                    row["model_id"], row["training_run_id"], row["cycle_key"], row["cycle_label"],
                    row["model_key"], row["model_label"], row["model_version"], row["feature_version"],
                    row["artifact_path"], row.get("training_rows", 0), row.get("validation_rows", 0),
                    row.get("top_positive_rate"), row.get("bottom_positive_rate"), row.get("top_auc"), row.get("bottom_auc"),
                    row.get("top_balanced_accuracy"), row.get("bottom_balanced_accuracy"),
                    row.get("top_average_precision"), row.get("bottom_average_precision"),
                    row.get("top_brier"), row.get("bottom_brier"), row.get("top_quality_score"), row.get("bottom_quality_score"),
                    row.get("quality_score"), int(bool(row.get("top_usable"))), int(bool(row.get("bottom_usable"))),
                    int(bool(row.get("is_usable"))), int(bool(row.get("is_champion"))), int(bool(row.get("is_active"))), created_at,
                ))
        summary = {
            "ok": True,
            "training_run_id": training_run_id,
            "created_at": created_at,
            "completed_at": completed_at,
            "data_start": data_start,
            "data_end": data_end,
            "symbol_count": symbol_count,
            "history_rows": int(len(history)),
            "training_rows": int(max((row.get("training_rows", 0) for cycle in summary_cycles for row in cycle["models"]), default=0)),
            "config": config,
            "cycles": summary_cycles,
            "promotion": promotion,
            "output_dir": output_dir.relative_to(root).as_posix(),
        }
        ranking_rows = []
        for cycle in summary_cycles:
            for rank, row in enumerate(cycle["models"], start=1):
                ranking_rows.append({"rank": rank, "usable_rows": cycle["usable_rows"], **row})
        ranking_csv_path = output_dir / "model_ranking.csv"
        pd.DataFrame(ranking_rows).to_csv(ranking_csv_path, index=False, encoding="utf-8-sig")
        summary["ranking_csv_path"] = ranking_csv_path.relative_to(root).as_posix()
        _write_json(output_dir / "manifest.json", candidate_manifest)
        if not config.get("evaluation_only"):
            _write_json(root / "data" / "cycle_models" / "active_manifest.json", active)
        report_path = output_dir / "周期顶底训练报告.md"
        report_path.write_text(_cycle_training_report(summary), encoding="utf-8")
        summary["report_path"] = report_path.relative_to(root).as_posix()
        _write_json(output_dir / "summary.json", summary)
        with sqlite3.connect(db_path) as conn:
            ensure_cycle_schema(conn)
            conn.executemany(
                """
                INSERT OR REPLACE INTO cycle_model_registry (
                    model_id, training_run_id, cycle_key, cycle_label, model_key, model_label,
                    model_version, feature_version, artifact_path, training_rows, validation_rows,
                    top_positive_rate, bottom_positive_rate, top_auc, bottom_auc,
                    top_balanced_accuracy, bottom_balanced_accuracy,
                    top_average_precision, bottom_average_precision, top_brier, bottom_brier,
                    top_quality_score, bottom_quality_score, quality_score,
                    top_usable, bottom_usable, is_usable, is_champion, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                registry_rows,
            )
            conn.execute("UPDATE cycle_model_registry SET is_active = 0")
            for cycle_key, meta in (active.get("cycles") or {}).items():
                conn.execute(
                    """
                    UPDATE cycle_model_registry SET is_active = 1
                    WHERE cycle_key = ? AND model_key = ? AND training_run_id = ?
                    """,
                    (cycle_key, meta.get("model_key"), meta.get("source_training_run_id")),
                )
            conn.execute(
                """
                UPDATE cycle_training_runs SET
                    completed_at = ?, status = 'complete', data_start = ?, data_end = ?,
                    symbol_count = ?, training_rows = ?, summary_json = ?, output_dir = ?, error = NULL
                WHERE training_run_id = ?
                """,
                (completed_at, data_start, data_end, symbol_count, summary["training_rows"], json.dumps(_json_value(summary), ensure_ascii=False), summary["output_dir"], training_run_id),
            )
        if progress:
            progress({"phase": "complete", "message": "周期顶底训练、排名和模型晋级已完成", "percent": 100.0, "result": summary})
        return summary
    except Exception as exc:
        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(db_path) as conn:
            ensure_cycle_schema(conn)
            conn.execute(
                "UPDATE cycle_training_runs SET completed_at = ?, status = 'error', error = ? WHERE training_run_id = ?",
                (completed_at, f"{type(exc).__name__}: {exc}", training_run_id),
            )
        raise


def list_cycle_training_runs(db_path: Path, limit: int = 30) -> list[dict]:
    if not Path(db_path).exists():
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_cycle_schema(conn)
        rows = [dict(row) for row in conn.execute(
            "SELECT * FROM cycle_training_runs ORDER BY created_at DESC LIMIT ?", (max(1, min(int(limit), 100)),)
        )]
    for row in rows:
        try:
            row["config"] = json.loads(row.pop("config_json") or "{}")
        except Exception:
            row["config"] = {}
            row.pop("config_json", None)
        try:
            row["summary"] = json.loads(row.pop("summary_json") or "{}")
        except Exception:
            row["summary"] = {}
            row.pop("summary_json", None)
    return rows


def cycle_status_payload(root: Path, db_path: Path, registry_limit: int = 120) -> dict:
    root = Path(root).resolve()
    db_path = Path(db_path).resolve()
    config = load_cycle_config(root)
    runs = list_cycle_training_runs(db_path, 30)
    ranking: list[dict] = []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_cycle_schema(conn)
        ranking = [dict(row) for row in conn.execute(
            "SELECT * FROM cycle_model_registry ORDER BY created_at DESC, cycle_key, quality_score DESC LIMIT ?",
            (max(10, min(int(registry_limit), 500)),),
        )]
    for row in ranking:
        for key in ["top_usable", "bottom_usable", "is_usable", "is_champion", "is_active"]:
            row[key] = bool(row.get(key))
    active = active_cycle_manifest(root)
    latest_run_id = runs[0]["training_run_id"] if runs else ""
    latest_models = [row for row in ranking if row.get("training_run_id") == latest_run_id]
    return {
        "ok": True,
        "available": bool((active or {}).get("cycles")),
        "feature_version": CYCLE_FEATURE_VERSION,
        "model_version": CYCLE_MODEL_VERSION,
        "config": config,
        "model_catalog": [{"key": key, "label": label} for key, label in CYCLE_MODEL_LABELS.items()],
        "cycle_catalog": [
            {
                "key": key,
                "label": label,
                "horizon": config[f"{key}_horizon"],
                "lookback": config[f"{key}_lookback"],
            }
            for key, label in CYCLE_LABELS.items()
        ],
        "active_manifest": active,
        "latest_models": latest_models,
        "ranking": ranking,
        "training_runs": runs,
    }


def _rule_cycle_probabilities(features: pd.Series, cycle_key: str) -> tuple[float, float]:
    rsi = float(np.clip(_safe_float(features.get("rsi_14"), 0.5), 0.0, 1.0))
    volume_ratio = float(np.clip(_safe_float(features.get("volume_ratio_20"), 1.0), 0.0, 3.0))
    if cycle_key == "short":
        low_distance = float(np.clip(_safe_float(features.get("distance_low_20"), 0.10) / 0.12, 0.0, 1.0))
        high_distance = float(np.clip(abs(_safe_float(features.get("distance_high_20"), -0.10)) / 0.12, 0.0, 1.0))
        drawdown = float(np.clip(abs(min(_safe_float(features.get("drawdown_20"), 0.0), 0.0)) / 0.20, 0.0, 1.0))
        recent_loss = float(np.clip(abs(min(_safe_float(features.get("ret_5d"), 0.0), 0.0)) / 0.10, 0.0, 1.0))
        recent_gain = float(np.clip(max(_safe_float(features.get("ret_5d"), 0.0), 0.0) / 0.10, 0.0, 1.0))
    elif cycle_key == "medium":
        # 周报对应约20个交易日持有期：位置使用60日区间，动量使用20日，
        # 避免把10日噪声或60日大周期信号直接套到周报。
        low_distance = float(np.clip(_safe_float(features.get("distance_low_60"), 0.16) / 0.22, 0.0, 1.0))
        high_distance = float(np.clip(abs(_safe_float(features.get("distance_high_60"), -0.16)) / 0.22, 0.0, 1.0))
        drawdown = float(np.clip(abs(min(_safe_float(features.get("drawdown_60"), 0.0), 0.0)) / 0.28, 0.0, 1.0))
        recent_loss = float(np.clip(abs(min(_safe_float(features.get("ret_20d"), 0.0), 0.0)) / 0.18, 0.0, 1.0))
        recent_gain = float(np.clip(max(_safe_float(features.get("ret_20d"), 0.0), 0.0) / 0.18, 0.0, 1.0))
    else:
        low_distance = float(np.clip(_safe_float(features.get("distance_low_60"), 0.20) / 0.28, 0.0, 1.0))
        high_distance = float(np.clip(abs(_safe_float(features.get("distance_high_60"), -0.20)) / 0.28, 0.0, 1.0))
        drawdown = float(np.clip(abs(min(_safe_float(features.get("drawdown_60"), 0.0), 0.0)) / 0.35, 0.0, 1.0))
        recent_loss = float(np.clip(abs(min(_safe_float(features.get("ret_60d"), 0.0), 0.0)) / 0.30, 0.0, 1.0))
        recent_gain = float(np.clip(max(_safe_float(features.get("ret_60d"), 0.0), 0.0) / 0.30, 0.0, 1.0))
    near_low = 1.0 - low_distance
    near_high = 1.0 - high_distance
    volume_exhaustion = float(np.clip(abs(volume_ratio - 1.0), 0.0, 1.0))
    bottom = 0.04 + 0.24 * (1.0 - rsi) + 0.25 * near_low + 0.20 * drawdown + 0.17 * recent_loss + 0.10 * volume_exhaustion
    top = 0.04 + 0.24 * rsi + 0.25 * near_high + 0.20 * recent_gain + 0.08 * (1.0 - drawdown) + 0.10 * volume_exhaustion
    return float(np.clip(top, 0.03, 0.97)), float(np.clip(bottom, 0.03, 0.97))


class CyclePredictor:
    def __init__(self, root: Path, db_path: Path | None = None) -> None:
        self.root = Path(root).resolve()
        self.db_path = Path(db_path).resolve() if db_path else self.root / "data" / "quant_data.sqlite"
        self.config = load_cycle_config(self.root)
        self.manifest = active_cycle_manifest(self.root) or {}
        self._artifacts: dict[str, dict | None] = {}
        self._latest_feature_cache: dict[tuple[int, str], tuple[pd.DataFrame, pd.Series | None]] = {}

    @property
    def available(self) -> bool:
        return bool(self.manifest.get("cycles"))

    @property
    def training_run_id(self) -> str:
        return str(self.manifest.get("training_run_id") or "")

    def _artifact(self, cycle_key: str) -> tuple[dict | None, dict]:
        meta = dict((self.manifest.get("cycles") or {}).get(cycle_key) or {})
        if cycle_key in self._artifacts:
            return self._artifacts[cycle_key], meta
        artifact_path = str(meta.get("artifact_path") or "")
        if not artifact_path:
            self._artifacts[cycle_key] = None
            return None, meta
        path = (self.root / artifact_path).resolve()
        try:
            path.relative_to(self.root)
        except ValueError:
            self._artifacts[cycle_key] = None
            return None, meta
        if not path.exists():
            self._artifacts[cycle_key] = None
            return None, meta
        try:
            artifact = _ensure_dependencies()["joblib"].load(path)
        except Exception:
            artifact = None
        self._artifacts[cycle_key] = artifact
        return artifact, meta

    def _latest_cycle_feature(self, history: pd.DataFrame, asset_type: str) -> pd.Series | None:
        feature_key = (id(history), str(asset_type))
        cached = self._latest_feature_cache.get(feature_key)
        if cached is not None and cached[0] is history:
            return cached[1]
        features = cycle_feature_frame(history, asset_type)
        latest = features.iloc[-1].copy() if not features.empty else None
        self._latest_feature_cache[feature_key] = (history, latest)
        return latest

    def predict_many(
        self,
        items: list[tuple[pd.DataFrame, str]],
        cycle_key: str,
    ) -> list[dict]:
        if cycle_key not in CYCLE_LABELS:
            return [{"available": False, "reason": "unknown cycle"} for _ in items]
        artifact, meta = self._artifact(cycle_key)
        trained_config = artifact.get("config", {}) if isinstance(artifact, dict) else {}
        effective_config = {**self.config, **(trained_config if isinstance(trained_config, dict) else {})}
        blend = float(effective_config.get("ml_blend_weight", 0.70))
        results: list[dict | None] = [None] * len(items)
        prepared: list[tuple[int, pd.Series, float, float]] = []
        for index, (history, asset_type) in enumerate(items):
            latest = self._latest_cycle_feature(history, asset_type)
            if latest is None:
                results[index] = {"available": False, "reason": "历史行情不足"}
                continue
            usable_count = int(latest[CYCLE_FEATURE_COLUMNS].notna().sum())
            if usable_count < max(14, len(CYCLE_FEATURE_COLUMNS) // 2):
                results[index] = {"available": False, "reason": "周期特征不足"}
                continue
            rule_top, rule_bottom = _rule_cycle_probabilities(latest, cycle_key)
            prepared.append((index, latest, rule_top, rule_bottom))

        rows = pd.DataFrame([latest[CYCLE_FEATURE_COLUMNS].to_dict() for _, latest, _, _ in prepared])
        ml_top_values: list[float | None] = [None] * len(prepared)
        ml_bottom_values: list[float | None] = [None] * len(prepared)
        if artifact and meta.get("top_usable") and not rows.empty:
            try:
                ml_top_values = [float(value) for value in _positive_probability(artifact["top_classifier"], rows)]
            except Exception:
                pass
        if artifact and meta.get("bottom_usable") and not rows.empty:
            try:
                ml_bottom_values = [float(value) for value in _positive_probability(artifact["bottom_classifier"], rows)]
            except Exception:
                pass

        for prepared_index, (result_index, latest, rule_top, rule_bottom) in enumerate(prepared):
            ml_top = ml_top_values[prepared_index] if prepared_index < len(ml_top_values) else None
            ml_bottom = ml_bottom_values[prepared_index] if prepared_index < len(ml_bottom_values) else None
            source_parts: list[str] = []
            top_probability = rule_top
            bottom_probability = rule_bottom
            if ml_top is not None:
                top_probability = (1.0 - blend) * rule_top + blend * ml_top
                source_parts.append("顶部ML")
            if ml_bottom is not None:
                bottom_probability = (1.0 - blend) * rule_bottom + blend * ml_bottom
                source_parts.append("底部ML")
            top_probability = float(np.clip(top_probability, 0.0, 1.0))
            bottom_probability = float(np.clip(bottom_probability, 0.0, 1.0))
            direction = "top" if top_probability >= bottom_probability else "bottom"
            confidence = float(np.clip(abs(top_probability - bottom_probability) * (0.55 + _safe_float(meta.get("quality_score"), 0.0) * 0.45), 0.0, 1.0))
            trade_date = latest.get("trade_date")
            if hasattr(trade_date, "date"):
                trade_date = trade_date.date().isoformat()
            results[result_index] = {
                "available": True,
                "cycle_key": cycle_key,
                "cycle_label": CYCLE_LABELS[cycle_key],
                "horizon": int(effective_config[f"{cycle_key}_horizon"]),
                "lookback": int(effective_config[f"{cycle_key}_lookback"]),
                "trade_date": str(trade_date or ""),
                "top_probability": top_probability,
                "bottom_probability": bottom_probability,
                "rule_top_probability": rule_top,
                "rule_bottom_probability": rule_bottom,
                "ml_top_probability": ml_top,
                "ml_bottom_probability": ml_bottom,
                "dominant_signal": direction,
                "confidence": confidence,
                "ml_used": bool(source_parts),
                "model_key": str(meta.get("model_key") or "rule_fallback"),
                "model_label": str(meta.get("model_label") or "周期规则回退"),
                "training_run_id": str(meta.get("source_training_run_id") or ""),
                "quality_score": _safe_float(meta.get("quality_score"), 0.0),
                "top_usable": bool(meta.get("top_usable")),
                "bottom_usable": bool(meta.get("bottom_usable")),
                "source": "、".join(source_parts) if source_parts else "周期规则回退",
                "explanation": (
                    f"{CYCLE_LABELS[cycle_key]}：顶部概率 {top_probability:.1%}，底部概率 {bottom_probability:.1%}；"
                    f"{('已融合' + '、'.join(source_parts)) if source_parts else '尚无通过门槛的对应机器学习能力，使用规则回退'}。"
                ),
                "features": {key: _json_value(latest.get(key)) for key in CYCLE_FEATURE_COLUMNS},
            }
        return [result or {"available": False, "reason": "周期预测失败"} for result in results]

    def predict(self, history: pd.DataFrame, asset_type: str, cycle_key: str) -> dict:
        return self.predict_many([(history, asset_type)], cycle_key)[0]

    def predict_all(self, history: pd.DataFrame, asset_type: str) -> dict[str, dict]:
        return {cycle_key: self.predict(history, asset_type, cycle_key) for cycle_key in CYCLE_LABELS}


def _scope_matches(code: str, scope: str) -> bool:
    scope_key = str(scope or "all").lower()
    code6 = str(code)[:6]
    if scope_key == "all":
        return True
    if scope_key == "cyb":
        return code6.startswith(("300", "301"))
    if scope_key == "kcb":
        return code6.startswith(("688", "689"))
    if scope_key == "sh":
        return not code6.startswith(("300", "301", "688", "689"))
    return True


def scan_cycle_predictions(
    root: Path,
    db_path: Path,
    scope: str = "all",
    asset_type: str = "all",
    limit: int | None = None,
) -> dict:
    root = Path(root).resolve()
    db_path = Path(db_path).resolve()
    predictor = CyclePredictor(root, db_path)
    scan_limit = max(10, min(int(limit or predictor.config.get("scan_limit", 120)), 1100))
    selected_asset = str(asset_type or "all").lower()
    if selected_asset not in {"all", "stock", "etf"}:
        raise ValueError("标的类型只支持 all、stock 或 etf")
    candidates: list[dict] = []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if selected_asset in {"all", "stock"}:
            rows = conn.execute(
                "SELECT code, name, COALESCE(amount, 0) AS amount FROM stock_list WHERE COALESCE(enabled, 1) != 0 ORDER BY amount DESC, market_cap DESC"
            ).fetchall()
            candidates.extend({"asset_type": "stock", "code": str(row["code"]).zfill(6), "name": str(row["name"]), "amount": row["amount"]} for row in rows if _scope_matches(str(row["code"]), scope))
        if selected_asset in {"all", "etf"}:
            rows = conn.execute(
                "SELECT code, name, COALESCE(amount, 0) AS amount FROM etf_list WHERE COALESCE(enabled, 1) != 0 ORDER BY amount DESC, scale DESC"
            ).fetchall()
            candidates.extend({"asset_type": "etf", "code": str(row["code"]).zfill(6), "name": str(row["name"]), "amount": row["amount"]} for row in rows)
        candidates.sort(key=lambda row: _safe_float(row.get("amount"), 0.0), reverse=True)
        candidates = candidates[:scan_limit]
        by_asset = {
            key: [item for item in candidates if item["asset_type"] == key]
            for key in ["stock", "etf"]
        }
        history_frames = {
            "stock": _read_history_for_symbols(conn, "stock_hist", "stock", [_normalize_history_symbol(item["code"]) for item in by_asset["stock"]]),
            "etf": _read_history_for_symbols(conn, "etf_hist", "etf", [_normalize_history_symbol(item["code"]) for item in by_asset["etf"]]),
        }
    rows: list[dict] = []
    for current_asset, items in by_asset.items():
        history = history_frames[current_asset]
        grouped = {str(symbol): group for symbol, group in history.groupby("symbol", sort=False)} if not history.empty else {}
        for item in items:
            symbol = _normalize_history_symbol(item["code"])
            group = grouped.get(symbol)
            if group is None or group.empty:
                continue
            predictions = predictor.predict_all(group, current_asset)
            if not all(predictions[key].get("available") for key in CYCLE_LABELS):
                continue
            values = {
                "short_top": predictions["short"]["top_probability"],
                "short_bottom": predictions["short"]["bottom_probability"],
                "medium_top": predictions["medium"]["top_probability"],
                "medium_bottom": predictions["medium"]["bottom_probability"],
                "long_top": predictions["long"]["top_probability"],
                "long_bottom": predictions["long"]["bottom_probability"],
            }
            dominant_key = max(values, key=values.get)
            dominant_label = {
                "short_top": "短周期顶部风险",
                "short_bottom": "短周期底部机会",
                "medium_top": "中线周周期顶部风险",
                "medium_bottom": "中线周周期底部机会",
                "long_top": "长周期顶部风险",
                "long_bottom": "长周期底部机会",
            }[dominant_key]
            rows.append({
                "symbol": symbol,
                "name": item["name"],
                "asset_type": current_asset,
                "asset_type_label": "ETF" if current_asset == "etf" else "个股",
                "trade_date": predictions["short"].get("trade_date") or predictions["long"].get("trade_date"),
                "short_top_probability": values["short_top"],
                "short_bottom_probability": values["short_bottom"],
                "medium_top_probability": values["medium_top"],
                "medium_bottom_probability": values["medium_bottom"],
                "long_top_probability": values["long_top"],
                "long_bottom_probability": values["long_bottom"],
                "short_model_label": predictions["short"].get("model_label"),
                "medium_model_label": predictions["medium"].get("model_label"),
                "long_model_label": predictions["long"].get("model_label"),
                "short_ml_used": predictions["short"].get("ml_used"),
                "medium_ml_used": predictions["medium"].get("ml_used"),
                "long_ml_used": predictions["long"].get("ml_used"),
                "dominant_signal": dominant_key,
                "dominant_signal_label": dominant_label,
                "signal_score": values[dominant_key],
            })
    rows.sort(key=lambda row: (row["signal_score"], row["symbol"]), reverse=True)
    return {
        "ok": True,
        "scope": scope,
        "asset_type": selected_asset,
        "requested_limit": scan_limit,
        "scanned_count": len(candidates),
        "result_count": len(rows),
        "active_training_run_id": predictor.training_run_id,
        "active": predictor.available,
        "rows": rows,
    }
