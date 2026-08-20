from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Callable, Iterable

from .runtime_paths import configure_cpu_runtime, cpu_thread_count

configure_cpu_runtime()

import numpy as np
import pandas as pd
import yaml

joblib = None
clone = None
ColumnTransformer = None
ExtraTreesClassifier = ExtraTreesRegressor = None
HistGradientBoostingClassifier = HistGradientBoostingRegressor = None
RandomForestClassifier = RandomForestRegressor = None
VotingClassifier = VotingRegressor = None
SimpleImputer = None
ElasticNet = LogisticRegression = SGDClassifier = SGDRegressor = None
XGBClassifier = XGBRegressor = None
LGBMClassifier = LGBMRegressor = None
CatBoostClassifier = CatBoostRegressor = None
accuracy_score = mean_absolute_error = mean_squared_error = roc_auc_score = None
binary_brier_score_loss = None
IsotonicRegression = None
Pipeline = None
OneHotEncoder = StandardScaler = None
ML_LIBRARY_AVAILABLE = bool(importlib.util.find_spec("sklearn") and importlib.util.find_spec("joblib"))
ML_LIBRARY_ERROR = "" if ML_LIBRARY_AVAILABLE else "未安装 scikit-learn 或 joblib"


def _ensure_ml_imports() -> None:
    """延迟加载 sklearn，避免只使用规则模型或打开控制台时等待大型科学计算库初始化。"""
    global joblib, clone, ColumnTransformer
    global ExtraTreesClassifier, ExtraTreesRegressor
    global HistGradientBoostingClassifier, HistGradientBoostingRegressor
    global RandomForestClassifier, RandomForestRegressor, VotingClassifier, VotingRegressor
    global SimpleImputer, ElasticNet, LogisticRegression, SGDClassifier, SGDRegressor
    global XGBClassifier, XGBRegressor, LGBMClassifier, LGBMRegressor
    global CatBoostClassifier, CatBoostRegressor
    global accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score, binary_brier_score_loss
    global IsotonicRegression
    global Pipeline, OneHotEncoder, StandardScaler, ML_LIBRARY_AVAILABLE, ML_LIBRARY_ERROR
    if Pipeline is not None and joblib is not None:
        return
    try:
        import joblib as loaded_joblib
        from sklearn.base import clone as loaded_clone
        from sklearn.compose import ColumnTransformer as loaded_column_transformer
        from sklearn.ensemble import (
            ExtraTreesClassifier as loaded_extra_trees_classifier,
            ExtraTreesRegressor as loaded_extra_trees_regressor,
            HistGradientBoostingClassifier as loaded_hist_classifier,
            HistGradientBoostingRegressor as loaded_hist_regressor,
            RandomForestClassifier as loaded_random_forest_classifier,
            RandomForestRegressor as loaded_random_forest_regressor,
            VotingClassifier as loaded_voting_classifier,
            VotingRegressor as loaded_voting_regressor,
        )
        from sklearn.impute import SimpleImputer as loaded_imputer
        from sklearn.linear_model import (
            ElasticNet as loaded_elastic_net,
            LogisticRegression as loaded_logistic,
            SGDClassifier as loaded_sgd_classifier,
            SGDRegressor as loaded_sgd_regressor,
        )
        from sklearn.metrics import (
            accuracy_score as loaded_accuracy,
            brier_score_loss as loaded_brier,
            mean_absolute_error as loaded_mae,
            mean_squared_error as loaded_mse,
            roc_auc_score as loaded_auc,
        )
        from sklearn.isotonic import IsotonicRegression as loaded_isotonic
        from sklearn.pipeline import Pipeline as loaded_pipeline
        from sklearn.preprocessing import OneHotEncoder as loaded_one_hot, StandardScaler as loaded_scaler
        from xgboost import XGBClassifier as loaded_xgb_classifier, XGBRegressor as loaded_xgb_regressor
        from lightgbm import LGBMClassifier as loaded_lgbm_classifier, LGBMRegressor as loaded_lgbm_regressor
        from catboost import CatBoostClassifier as loaded_catboost_classifier, CatBoostRegressor as loaded_catboost_regressor

        joblib = loaded_joblib
        clone = loaded_clone
        ColumnTransformer = loaded_column_transformer
        ExtraTreesClassifier = loaded_extra_trees_classifier
        ExtraTreesRegressor = loaded_extra_trees_regressor
        HistGradientBoostingClassifier = loaded_hist_classifier
        HistGradientBoostingRegressor = loaded_hist_regressor
        RandomForestClassifier = loaded_random_forest_classifier
        RandomForestRegressor = loaded_random_forest_regressor
        VotingClassifier = loaded_voting_classifier
        VotingRegressor = loaded_voting_regressor
        SimpleImputer = loaded_imputer
        ElasticNet = loaded_elastic_net
        LogisticRegression = loaded_logistic
        SGDClassifier = loaded_sgd_classifier
        SGDRegressor = loaded_sgd_regressor
        accuracy_score = loaded_accuracy
        mean_absolute_error = loaded_mae
        mean_squared_error = loaded_mse
        roc_auc_score = loaded_auc
        binary_brier_score_loss = loaded_brier
        IsotonicRegression = loaded_isotonic
        Pipeline = loaded_pipeline
        OneHotEncoder = loaded_one_hot
        StandardScaler = loaded_scaler
        XGBClassifier = loaded_xgb_classifier
        XGBRegressor = loaded_xgb_regressor
        LGBMClassifier = loaded_lgbm_classifier
        LGBMRegressor = loaded_lgbm_regressor
        CatBoostClassifier = loaded_catboost_classifier
        CatBoostRegressor = loaded_catboost_regressor
        ML_LIBRARY_AVAILABLE = True
        ML_LIBRARY_ERROR = ""
    except Exception as exc:  # pragma: no cover - dependency failure path.
        ML_LIBRARY_AVAILABLE = False
        ML_LIBRARY_ERROR = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(f"机器学习依赖不可用：{ML_LIBRARY_ERROR}") from exc


FEATURE_VERSION = "3.0"
MODEL_VERSION = "3.0"
PERIOD_HORIZONS = {"daily": 5, "weekly": 20, "monthly": 60}
PERIOD_LABELS = {"daily": "日报", "weekly": "周报", "monthly": "月报"}
MODEL_LABELS = {
    "random_forest": "随机森林",
    "extra_trees": "极端随机树",
    "gradient_boosting": "直方图梯度提升",
    "xgboost": "XGBoost 正则提升",
}
DEFAULT_MODEL_KEYS = list(MODEL_LABELS)

FEATURE_COLUMNS = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "close_ma5_gap",
    "close_ma20_gap",
    "close_ma60_gap",
    "close_ma120_gap",
    "ma5_ma20_gap",
    "ma20_ma60_gap",
    "ma60_ma120_gap",
    "rsi_14",
    "atr_pct",
    "volatility_5",
    "volatility_20",
    "volatility_60",
    "drawdown_20",
    "drawdown_60",
    "distance_high_20",
    "distance_low_20",
    "distance_high_60",
    "distance_low_60",
    "intraday_range_pct",
    "gap_open_pct",
    "volume_change_1d",
    "volume_ratio_5",
    "volume_ratio_20",
    "volume_trend_5_20",
    "amount_change_1d",
    "amount_ratio_5",
    "amount_ratio_20",
    "amount_trend_5_20",
    "price_volume_corr_10",
    "turnover_rate",
    "asset_is_etf",
]

DEFAULT_ML_CONFIG = {
    "enabled": True,
    "models": DEFAULT_MODEL_KEYS,
    "retired_models": ["elastic_net", "online_sgd", "lightgbm", "catboost", "robust_hist_gradient_boosting", "voting_ensemble"],
    "periods": ["weekly"],
    "validation_folds": 2,
    "validation_fraction": 0.15,
    "random_validation_cutoffs": False,
    "evaluation_only": False,
    "max_training_rows": 90000,
    "max_validation_rows": 30000,
    "min_training_rows": 5000,
    "min_outcome_samples": 500,
    "random_seed": 20260729,
    "auto_retrain_after_backtest": True,
    "retrain_min_new_results": 30,
    "retrain_max_age_days": 7,
    # 收益回归和涨跌分类是两种独立能力。任一能力通过样本外门槛即可作为
    # 规则模型的一个受限信息源，预测端只使用已经通过验证的那一部分。
    "promotion_min_rank_ic": 0.02,
    "promotion_min_auc": 0.515,
    "promotion_min_directional_accuracy": 0.49,
    "promotion_min_long_short_spread_pct": 0.50,
    "promotion_max_mae_ratio": 1.10,
    "promotion_min_composite_score": 0.0,
    "promotion_min_top_quantile_return_pct": 0.0,
    # 新训练的挑战者至少比同周期、同模型的现役版本高出该质量分才替换。
    "promotion_min_quality_improvement": 0.01,
    "cross_sectional_enabled": True,
    "cross_sectional_score_weight": 8.0,
    "cross_sectional_min_percentile": 0.55,
    "meta_label_enabled": True,
    "meta_label_min_probability": 0.52,
    "meta_label_min_samples": 100,
    "uncertainty_rejection_enabled": True,
    "uncertainty_max_pct": 8.0,
    "uncertainty_min_confidence": 0.35,
    "shadow_min_completed": 100,
    "shadow_min_days": 20,
    "shadow_min_excess_return_pct": 0.15,
    "shadow_min_win_rate_improvement": 0.0,
}


def _safe_float(value, default: float = float("nan")) -> float:
    try:
        number = float(value)
        return number if np.isfinite(number) else default
    except Exception:
        return default


def _model_sort_key(item: dict) -> tuple:
    """统一用经济有效性优先排序，避免勉强过单项门槛的负分模型成为冠军。"""
    return (
        bool(item.get("is_usable")),
        _safe_float(item.get("composite_score"), -999.0),
        _safe_float(item.get("activation_quality_score"), 0.0),
        _safe_float(item.get("top_quantile_return"), -999.0),
        str(item.get("model_key") or ""),
    )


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


def load_ml_config(root: Path, overrides: dict | None = None) -> dict:
    path = root / "configs" / "strategy.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        raw = {}
    supplied = raw.get("machine_learning", {}) if isinstance(raw, dict) else {}
    config = {**DEFAULT_ML_CONFIG, **(supplied if isinstance(supplied, dict) else {})}
    if isinstance(overrides, dict):
        config.update(overrides)
    return validate_ml_training_config(config)


def validate_ml_training_config(raw: dict | None) -> dict:
    supplied = raw if isinstance(raw, dict) else {}
    config = {**DEFAULT_ML_CONFIG, **supplied}
    models = [str(value).strip() for value in config.get("models", DEFAULT_MODEL_KEYS)]
    unknown_models = [value for value in models if value not in MODEL_LABELS]
    if unknown_models:
        raise ValueError(f"不支持的机器学习模型：{', '.join(unknown_models)}")
    if not models:
        raise ValueError("至少选择一种机器学习模型")
    periods = [str(value).strip().lower() for value in config.get("periods", PERIOD_HORIZONS)]
    unknown_periods = [value for value in periods if value not in PERIOD_HORIZONS]
    if unknown_periods:
        raise ValueError(f"不支持的训练周期：{', '.join(unknown_periods)}")
    if not periods:
        raise ValueError("至少选择一个训练周期")
    config["models"] = list(dict.fromkeys(models))
    config["periods"] = list(dict.fromkeys(periods))
    config["validation_folds"] = max(1, min(int(config.get("validation_folds", 2)), 5))
    config["validation_fraction"] = min(max(float(config.get("validation_fraction", 0.15)), 0.05), 0.30)
    config["random_validation_cutoffs"] = bool(config.get("random_validation_cutoffs", False))
    config["evaluation_only"] = bool(config.get("evaluation_only", False))
    config["max_training_rows"] = max(5000, min(int(config.get("max_training_rows", 90000)), 500000))
    config["max_validation_rows"] = max(1000, min(int(config.get("max_validation_rows", 30000)), 200000))
    config["min_training_rows"] = max(500, min(int(config.get("min_training_rows", 5000)), config["max_training_rows"]))
    config["min_outcome_samples"] = max(100, int(config.get("min_outcome_samples", 500)))
    config["random_seed"] = int(config.get("random_seed", 20260729))
    config["retrain_min_new_results"] = max(1, int(config.get("retrain_min_new_results", 30)))
    config["retrain_max_age_days"] = max(1, int(config.get("retrain_max_age_days", 7)))
    config["promotion_min_rank_ic"] = float(config.get("promotion_min_rank_ic", 0.0))
    config["promotion_min_auc"] = float(config.get("promotion_min_auc", 0.50))
    config["promotion_min_directional_accuracy"] = float(config.get("promotion_min_directional_accuracy", 0.49))
    config["promotion_min_long_short_spread_pct"] = float(config.get("promotion_min_long_short_spread_pct", 0.50))
    config["promotion_max_mae_ratio"] = max(1.0, float(config.get("promotion_max_mae_ratio", 1.10)))
    config["promotion_min_composite_score"] = float(config.get("promotion_min_composite_score", 0.0))
    config["promotion_min_top_quantile_return_pct"] = float(config.get("promotion_min_top_quantile_return_pct", 0.0))
    config["promotion_min_quality_improvement"] = max(0.0, float(config.get("promotion_min_quality_improvement", 0.01)))
    config["cross_sectional_enabled"] = bool(config.get("cross_sectional_enabled", True))
    config["cross_sectional_score_weight"] = max(0.0, min(50.0, float(config.get("cross_sectional_score_weight", 8.0))))
    config["cross_sectional_min_percentile"] = min(1.0, max(0.0, float(config.get("cross_sectional_min_percentile", 0.55))))
    config["meta_label_enabled"] = bool(config.get("meta_label_enabled", True))
    config["meta_label_min_probability"] = min(1.0, max(0.0, float(config.get("meta_label_min_probability", 0.52))))
    config["meta_label_min_samples"] = max(30, int(config.get("meta_label_min_samples", 100)))
    config["uncertainty_rejection_enabled"] = bool(config.get("uncertainty_rejection_enabled", True))
    config["uncertainty_max_pct"] = max(0.1, float(config.get("uncertainty_max_pct", 8.0)))
    config["uncertainty_min_confidence"] = min(1.0, max(0.0, float(config.get("uncertainty_min_confidence", 0.35))))
    config["shadow_min_completed"] = max(30, int(config.get("shadow_min_completed", 100)))
    config["shadow_min_days"] = max(5, int(config.get("shadow_min_days", 20)))
    config["shadow_min_excess_return_pct"] = float(config.get("shadow_min_excess_return_pct", 0.15))
    config["shadow_min_win_rate_improvement"] = float(config.get("shadow_min_win_rate_improvement", 0.0))
    config["enabled"] = bool(config.get("enabled", True))
    config["auto_retrain_after_backtest"] = bool(config.get("auto_retrain_after_backtest", True))
    return config


def ensure_ml_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS ml_training_runs (
            training_run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            status TEXT NOT NULL,
            data_start TEXT,
            data_end TEXT,
            training_rows INTEGER NOT NULL DEFAULT 0,
            outcome_rows INTEGER NOT NULL DEFAULT 0,
            config_json TEXT NOT NULL,
            summary_json TEXT,
            output_dir TEXT,
            error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_ml_training_runs_created
            ON ml_training_runs(created_at DESC);

        CREATE TABLE IF NOT EXISTS ml_model_registry (
            model_id TEXT PRIMARY KEY,
            training_run_id TEXT NOT NULL,
            period TEXT NOT NULL,
            model_key TEXT NOT NULL,
            model_label TEXT NOT NULL,
            model_version TEXT NOT NULL,
            artifact_path TEXT NOT NULL,
            training_rows INTEGER NOT NULL,
            validation_rows INTEGER NOT NULL,
            mae REAL,
            rmse REAL,
            baseline_mae REAL,
            rank_ic REAL,
            directional_accuracy REAL,
            auc REAL,
            top_quantile_return REAL,
            long_short_spread REAL,
            composite_score REAL,
            quality_score REAL,
            is_champion INTEGER NOT NULL DEFAULT 0,
            is_usable INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (training_run_id) REFERENCES ml_training_runs(training_run_id)
        );
        CREATE INDEX IF NOT EXISTS idx_ml_model_registry_lookup
            ON ml_model_registry(period, is_champion, created_at DESC);

        CREATE TABLE IF NOT EXISTS ml_prediction_log (
            recommendation_run_id TEXT NOT NULL,
            rank INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            report_date TEXT NOT NULL,
            period TEXT NOT NULL,
            asset_type TEXT NOT NULL,
            strategy_name TEXT,
            model_key TEXT,
            model_version TEXT,
            feature_version TEXT,
            features_json TEXT,
            expected_return_pct REAL,
            win_probability REAL,
            expected_upside_pct REAL,
            expected_drawdown_pct REAL,
            uncertainty_pct REAL,
            confidence REAL,
            actual_return_pct REAL,
            outcome_status TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT,
            PRIMARY KEY (recommendation_run_id, rank)
        );
        CREATE INDEX IF NOT EXISTS idx_ml_prediction_log_training
            ON ml_prediction_log(outcome_status, report_date, period);
        CREATE TABLE IF NOT EXISTS ml_shadow_predictions (
            recommendation_run_id TEXT NOT NULL,
            rank INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            report_date TEXT NOT NULL,
            period TEXT NOT NULL,
            challenger_training_run_id TEXT NOT NULL,
            model_key TEXT,
            expected_return_pct REAL,
            win_probability REAL,
            meta_trade_probability REAL,
            uncertainty_pct REAL,
            confidence REAL,
            would_trade INTEGER NOT NULL DEFAULT 0,
            actual_return_pct REAL,
            outcome_status TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT,
            PRIMARY KEY (recommendation_run_id, rank, challenger_training_run_id)
        );
        CREATE INDEX IF NOT EXISTS idx_ml_shadow_outcomes
            ON ml_shadow_predictions(challenger_training_run_id, outcome_status, report_date);
        """
    )


def sync_ml_prediction_outcomes(conn: sqlite3.Connection) -> int:
    ensure_ml_schema(conn)
    before = conn.total_changes
    conn.execute(
        """
        UPDATE ml_prediction_log
        SET actual_return_pct = (
                SELECT i.return_pct FROM recommendation_items i
                WHERE i.run_id = ml_prediction_log.recommendation_run_id
                  AND i.rank = ml_prediction_log.rank
            ),
            outcome_status = (
                SELECT i.outcome_status FROM recommendation_items i
                WHERE i.run_id = ml_prediction_log.recommendation_run_id
                  AND i.rank = ml_prediction_log.rank
            ),
            updated_at = ?
        WHERE EXISTS (
            SELECT 1 FROM recommendation_items i
            WHERE i.run_id = ml_prediction_log.recommendation_run_id
              AND i.rank = ml_prediction_log.rank
              AND (
                  COALESCE(i.return_pct, 9.9e99) != COALESCE(ml_prediction_log.actual_return_pct, 9.9e99)
                  OR COALESCE(i.outcome_status, '') != COALESCE(ml_prediction_log.outcome_status, '')
              )
        )
        """,
        (dt.datetime.now().isoformat(timespec="seconds"),),
    )
    conn.execute(
        """
        UPDATE ml_shadow_predictions
        SET actual_return_pct = (
                SELECT i.return_pct FROM recommendation_items i
                WHERE i.run_id = ml_shadow_predictions.recommendation_run_id
                  AND i.rank = ml_shadow_predictions.rank
            ),
            outcome_status = (
                SELECT i.outcome_status FROM recommendation_items i
                WHERE i.run_id = ml_shadow_predictions.recommendation_run_id
                  AND i.rank = ml_shadow_predictions.rank
            ),
            updated_at = ?
        WHERE EXISTS (
            SELECT 1 FROM recommendation_items i
            WHERE i.run_id = ml_shadow_predictions.recommendation_run_id
              AND i.rank = ml_shadow_predictions.rank
              AND (
                  COALESCE(i.return_pct, 9.9e99) != COALESCE(ml_shadow_predictions.actual_return_pct, 9.9e99)
                  OR COALESCE(i.outcome_status, '') != COALESCE(ml_shadow_predictions.outcome_status, '')
              )
        )
        """,
        (dt.datetime.now().isoformat(timespec="seconds"),),
    )
    return conn.total_changes - before


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = -delta.clip(upper=0).rolling(period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(period, min_periods=period).mean()


def _drawdown(close: pd.Series, window: int) -> pd.Series:
    rolling_high = close.rolling(window, min_periods=max(5, window // 3)).max()
    return close / rolling_high - 1.0


def technical_feature_frame(history: pd.DataFrame, asset_type: str) -> pd.DataFrame:
    if history is None or history.empty:
        return pd.DataFrame(columns=["trade_date", *FEATURE_COLUMNS])
    frame = history.copy().sort_values("trade_date").reset_index(drop=True)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    for column in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["trade_date", "close"])
    close = frame["close"].replace(0, np.nan)
    returns = close.pct_change()
    ma5 = close.rolling(5, min_periods=5).mean()
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    ma120 = close.rolling(120, min_periods=80).mean()
    high20 = close.rolling(20, min_periods=20).max()
    low20 = close.rolling(20, min_periods=20).min()
    high60 = close.rolling(60, min_periods=40).max()
    low60 = close.rolling(60, min_periods=40).min()
    atr = _atr(frame, 14)
    volume_change = frame["volume"].pct_change()
    amount_change = frame["amount"].pct_change()
    volume_ma5 = frame["volume"].rolling(5, min_periods=3).mean()
    volume_ma20 = frame["volume"].rolling(20, min_periods=10).mean()
    amount_ma5 = frame["amount"].rolling(5, min_periods=3).mean()
    amount_ma20 = frame["amount"].rolling(20, min_periods=10).mean()

    features = pd.DataFrame(index=frame.index)
    for days in [1, 3, 5, 10, 20, 60]:
        features[f"ret_{days}d"] = close.pct_change(days)
    features["close_ma5_gap"] = close / ma5 - 1.0
    features["close_ma20_gap"] = close / ma20 - 1.0
    features["close_ma60_gap"] = close / ma60 - 1.0
    features["close_ma120_gap"] = close / ma120 - 1.0
    features["ma5_ma20_gap"] = ma5 / ma20 - 1.0
    features["ma20_ma60_gap"] = ma20 / ma60 - 1.0
    features["ma60_ma120_gap"] = ma60 / ma120 - 1.0
    features["rsi_14"] = _rsi(close, 14) / 100.0
    features["atr_pct"] = atr / close
    features["volatility_5"] = returns.rolling(5, min_periods=5).std(ddof=0)
    features["volatility_20"] = returns.rolling(20, min_periods=15).std(ddof=0)
    features["volatility_60"] = returns.rolling(60, min_periods=40).std(ddof=0)
    features["drawdown_20"] = _drawdown(close, 20)
    features["drawdown_60"] = _drawdown(close, 60)
    features["distance_high_20"] = close / high20 - 1.0
    features["distance_low_20"] = close / low20 - 1.0
    features["distance_high_60"] = close / high60 - 1.0
    features["distance_low_60"] = close / low60 - 1.0
    features["intraday_range_pct"] = (frame["high"] - frame["low"]) / close
    features["gap_open_pct"] = frame["open"] / close.shift(1) - 1.0
    features["volume_change_1d"] = volume_change
    features["volume_ratio_5"] = frame["volume"] / volume_ma5
    features["volume_ratio_20"] = frame["volume"] / volume_ma20
    features["volume_trend_5_20"] = volume_ma5 / volume_ma20 - 1.0
    features["amount_change_1d"] = amount_change
    features["amount_ratio_5"] = frame["amount"] / amount_ma5
    features["amount_ratio_20"] = frame["amount"] / amount_ma20
    features["amount_trend_5_20"] = amount_ma5 / amount_ma20 - 1.0
    features["price_volume_corr_10"] = returns.rolling(10, min_periods=6).corr(volume_change)
    features["turnover_rate"] = frame["turnover_rate"] / 100.0
    features["asset_is_etf"] = 1.0 if str(asset_type).lower() == "etf" else 0.0
    features.insert(0, "trade_date", frame["trade_date"].values)
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    return features


def _supervised_symbol_frame(
    group: pd.DataFrame,
    asset_type: str,
    horizon: int,
    transaction_cost_pct: float,
    cached_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ordered = group.sort_values("trade_date").reset_index(drop=True)
    features = cached_features.copy() if cached_features is not None else technical_feature_frame(ordered, asset_type)
    if features.empty:
        return features
    close = pd.to_numeric(ordered["close"], errors="coerce").reset_index(drop=True)
    high = pd.to_numeric(ordered["high"], errors="coerce").reset_index(drop=True)
    low = pd.to_numeric(ordered["low"], errors="coerce").reset_index(drop=True)
    future_close = close.shift(-horizon)
    future_high = high.rolling(horizon, min_periods=horizon).max().shift(-horizon)
    future_low = low.rolling(horizon, min_periods=horizon).min().shift(-horizon)
    features["target_return_pct"] = ((future_close / close - 1.0) * 100.0 - transaction_cost_pct).clip(-50, 100)
    features["target_upside_pct"] = ((future_high / close - 1.0) * 100.0).clip(-30, 150)
    features["target_drawdown_pct"] = ((future_low / close - 1.0) * 100.0).clip(-80, 30)
    features["target_win"] = (features["target_return_pct"] > 0).astype(float)
    features["symbol"] = str(ordered["symbol"].iloc[0])
    features["asset_type"] = str(asset_type)
    return features


def load_history_frame(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        raise ValueError(f"数据库不存在：{db_path}")
    frames: list[pd.DataFrame] = []
    with sqlite3.connect(db_path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table, asset_type in [("stock_hist", "stock"), ("etf_hist", "etf")]:
            if table not in tables:
                continue
            frame = pd.read_sql_query(
                f"SELECT symbol, trade_date, open, high, low, close, volume, amount, turnover_rate FROM {table}",
                conn,
            )
            if not frame.empty:
                frame["asset_type"] = asset_type
                frames.append(frame)
    if not frames:
        raise ValueError("数据库中没有可训练的个股或 ETF 历史日线")
    data = pd.concat(frames, ignore_index=True)
    data["trade_date"] = pd.to_datetime(data["trade_date"], errors="coerce")
    data = data.dropna(subset=["symbol", "trade_date", "close"])
    return data.sort_values(["asset_type", "symbol", "trade_date"]).reset_index(drop=True)


def build_training_dataset(
    history: pd.DataFrame,
    period: str,
    progress: Callable[[dict], None] | None = None,
    feature_cache: dict[tuple[str, str], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    horizon = PERIOD_HORIZONS[period]
    groups = list(history.groupby(["asset_type", "symbol"], sort=False))
    rows: list[pd.DataFrame] = []
    for index, ((asset_type, symbol), group) in enumerate(groups, start=1):
        if len(group) < max(130, horizon + 70):
            continue
        cost = 0.16 if asset_type == "etf" else 0.21
        cache_key = (str(asset_type), str(symbol))
        cached = feature_cache.get(cache_key) if feature_cache is not None else None
        if cached is None:
            cached = technical_feature_frame(group.sort_values("trade_date").reset_index(drop=True), asset_type)
            if feature_cache is not None:
                feature_cache[cache_key] = cached
        result = _supervised_symbol_frame(group, asset_type, horizon, cost, cached_features=cached)
        if not result.empty:
            rows.append(result)
        if progress and index % 100 == 0:
            progress({"phase": "features", "message": f"{PERIOD_LABELS[period]}特征工程：{index}/{len(groups)} 个标的"})
    if not rows:
        return pd.DataFrame()
    frame = pd.concat(rows, ignore_index=True)
    required = ["trade_date", "target_return_pct", "target_upside_pct", "target_drawdown_pct", *FEATURE_COLUMNS]
    frame = frame.dropna(subset=["trade_date", "target_return_pct"])
    usable_feature_count = frame[FEATURE_COLUMNS].notna().sum(axis=1)
    frame = frame[usable_feature_count >= max(12, len(FEATURE_COLUMNS) // 2)]
    return frame[required + ["target_win", "symbol", "asset_type"]].sort_values("trade_date").reset_index(drop=True)


def _sample_frame(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame.copy()
    sampled = frame.sample(n=limit, random_state=seed, replace=False)
    return sampled.sort_values("trade_date").reset_index(drop=True)


def _walk_forward_splits(frame: pd.DataFrame, horizon: int, config: dict) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    dates = pd.Index(sorted(pd.to_datetime(frame["trade_date"]).dropna().unique()))
    folds = int(config["validation_folds"])
    validation_span = max(15, int(len(dates) * float(config["validation_fraction"])))
    validation_span = min(validation_span, max(15, len(dates) // (folds + 2)))
    first_start = len(dates) - folds * validation_span
    if bool(config.get("random_validation_cutoffs", False)):
        earliest = max(horizon + 45, validation_span)
        latest = len(dates) - validation_span
        candidates = list(range(earliest, max(earliest, latest) + 1))
        rng = np.random.default_rng(int(config.get("random_seed", 20260729)))
        start_indices = sorted(rng.choice(candidates, size=min(folds, len(candidates)), replace=False).tolist())
    else:
        start_indices = [first_start + fold * validation_span for fold in range(folds)]
    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for fold, start_index in enumerate(start_indices):
        end_index = min(len(dates), start_index + validation_span)
        train_end_index = start_index - horizon - 1
        if start_index <= 0 or train_end_index < 40:
            continue
        train_end = pd.Timestamp(dates[train_end_index])
        validation_start = pd.Timestamp(dates[start_index])
        validation_end = pd.Timestamp(dates[end_index - 1])
        train = frame[pd.to_datetime(frame["trade_date"]) <= train_end]
        validation = frame[
            (pd.to_datetime(frame["trade_date"]) >= validation_start)
            & (pd.to_datetime(frame["trade_date"]) <= validation_end)
        ]
        if len(train) < config["min_training_rows"] or len(validation) < 500:
            continue
        train = _sample_frame(train, config["max_training_rows"], config["random_seed"] + fold)
        validation = _sample_frame(validation, config["max_validation_rows"], config["random_seed"] + 100 + fold)
        splits.append((train, validation))
    return splits


def _model_bundle(model_key: str, seed: int):
    _ensure_ml_imports()
    if model_key == "elastic_net":
        regressor = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(alpha=0.02, l1_ratio=0.20, max_iter=4000, random_state=seed)),
            ]
        )
        classifier = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=0.7, max_iter=1500, class_weight="balanced", random_state=seed)),
            ]
        )
    elif model_key == "random_forest":
        regressor = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(
                    n_estimators=24, max_depth=8, min_samples_leaf=30,
                    max_features=0.50, max_samples=0.18, bootstrap=True,
                    n_jobs=cpu_thread_count(), random_state=seed,
                )),
            ]
        )
        classifier = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(
                    n_estimators=24, max_depth=8, min_samples_leaf=30,
                    max_features=0.50, max_samples=0.18, bootstrap=True,
                    class_weight="balanced_subsample", n_jobs=cpu_thread_count(), random_state=seed,
                )),
            ]
        )
    elif model_key == "extra_trees":
        regressor = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesRegressor(
                    n_estimators=30, max_depth=10, min_samples_leaf=25,
                    max_features=0.55, max_samples=0.20, bootstrap=True,
                    n_jobs=cpu_thread_count(), random_state=seed,
                )),
            ]
        )
        classifier = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesClassifier(
                    n_estimators=30, max_depth=10, min_samples_leaf=25,
                    max_features=0.55, max_samples=0.20, bootstrap=True,
                    class_weight="balanced", n_jobs=cpu_thread_count(), random_state=seed,
                )),
            ]
        )
    elif model_key == "gradient_boosting":
        regressor = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingRegressor(max_iter=80, learning_rate=0.07, max_leaf_nodes=25, min_samples_leaf=35, l2_regularization=2.0, random_state=seed)),
            ]
        )
        classifier = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(max_iter=80, learning_rate=0.07, max_leaf_nodes=25, min_samples_leaf=35, l2_regularization=2.0, random_state=seed)),
            ]
        )
    elif model_key == "xgboost":
        common = {
            "n_estimators": 100, "max_depth": 5, "learning_rate": 0.07,
            "subsample": 0.82, "colsample_bytree": 0.82, "min_child_weight": 8,
            "reg_alpha": 0.10, "reg_lambda": 3.0, "tree_method": "hist", "device": "cpu",
            "n_jobs": cpu_thread_count(), "random_state": seed,
        }
        regressor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(objective="reg:squarederror", **common)),
        ])
        classifier = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)),
        ])
    elif model_key == "lightgbm":
        common = {
            "n_estimators": 120, "num_leaves": 31, "max_depth": -1,
            "learning_rate": 0.06, "subsample": 0.82, "colsample_bytree": 0.82,
            "min_child_samples": 40, "reg_alpha": 0.10, "reg_lambda": 3.0,
            "verbosity": -1, "n_jobs": cpu_thread_count(), "random_state": seed, "device_type": "cpu",
        }
        regressor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LGBMRegressor(objective="regression_l1", **common)),
        ])
        classifier = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LGBMClassifier(objective="binary", class_weight="balanced", **common)),
        ])
    elif model_key == "catboost":
        common = {
            "iterations": 120, "depth": 7, "learning_rate": 0.06,
            "l2_leaf_reg": 5.0, "random_strength": 0.6, "random_seed": seed,
            "verbose": False, "allow_writing_files": False, "thread_count": cpu_thread_count(), "task_type": "CPU",
        }
        regressor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", CatBoostRegressor(loss_function="MAE", **common)),
        ])
        classifier = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", CatBoostClassifier(loss_function="Logloss", auto_class_weights="Balanced", **common)),
        ])
    elif model_key == "robust_hist_gradient_boosting":
        regressor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=100, learning_rate=0.06,
                max_leaf_nodes=23, min_samples_leaf=45, l2_regularization=4.0,
                early_stopping=True, random_state=seed,
            )),
        ])
        classifier = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.06, max_leaf_nodes=23,
                min_samples_leaf=45, l2_regularization=4.0,
                class_weight="balanced", early_stopping=True, random_state=seed,
            )),
        ])
    elif model_key == "voting_ensemble":
        xgb_common = {
            "n_estimators": 70, "max_depth": 4, "learning_rate": 0.07,
            "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 10,
            "reg_alpha": 0.1, "reg_lambda": 3.5, "tree_method": "hist", "device": "cpu",
            "n_jobs": cpu_thread_count(), "random_state": seed,
        }
        lgb_common = {
            "n_estimators": 80, "num_leaves": 25, "learning_rate": 0.065,
            "min_child_samples": 50, "reg_alpha": 0.1, "reg_lambda": 3.5,
            "verbosity": -1, "n_jobs": cpu_thread_count(), "random_state": seed + 17, "device_type": "cpu",
        }
        regressor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", VotingRegressor([
                ("xgb", XGBRegressor(objective="reg:squarederror", **xgb_common)),
                ("lgb", LGBMRegressor(objective="regression_l1", **lgb_common)),
            ], weights=[0.5, 0.5], n_jobs=cpu_thread_count())),
        ])
        classifier = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", VotingClassifier([
                ("xgb", XGBClassifier(objective="binary:logistic", eval_metric="logloss", **xgb_common)),
                ("lgb", LGBMClassifier(objective="binary", class_weight="balanced", **lgb_common)),
            ], voting="soft", weights=[0.5, 0.5], n_jobs=cpu_thread_count())),
        ])
    elif model_key == "online_sgd":
        regressor = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SGDRegressor(loss="huber", penalty="elasticnet", alpha=0.0008, l1_ratio=0.12, max_iter=2500, tol=1e-4, average=True, random_state=seed)),
            ]
        )
        classifier = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=0.0008, l1_ratio=0.12, max_iter=2500, tol=1e-4, class_weight="balanced", average=True, random_state=seed)),
            ]
        )
    else:
        raise ValueError(f"unknown model: {model_key}")
    return regressor, classifier


def _positive_probability(classifier, features: pd.DataFrame) -> np.ndarray:
    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(features)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
    if hasattr(classifier, "decision_function"):
        raw = np.asarray(classifier.decision_function(features), dtype=float)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
    return np.asarray(classifier.predict(features), dtype=float)


def _prediction_metrics(actual: np.ndarray, predicted: np.ndarray, probability: np.ndarray) -> dict:
    _ensure_ml_imports()
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    probability = np.asarray(probability, dtype=float)
    finite = np.isfinite(actual) & np.isfinite(predicted) & np.isfinite(probability)
    actual, predicted, probability = actual[finite], predicted[finite], probability[finite]
    if not len(actual):
        return {}
    binary = (actual > 0).astype(int)
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(mean_squared_error(actual, predicted) ** 0.5)
    baseline = np.full_like(actual, np.nanmean(actual))
    baseline_mae = float(mean_absolute_error(actual, baseline))
    rank_ic = float(pd.Series(actual).corr(pd.Series(predicted), method="spearman")) if len(actual) > 2 else 0.0
    if not np.isfinite(rank_ic):
        rank_ic = 0.0
    directional = float(accuracy_score(binary, probability >= 0.5))
    auc = float(roc_auc_score(binary, probability)) if len(np.unique(binary)) > 1 else 0.5
    quantile = max(1, int(len(actual) * 0.10))
    order = np.argsort(predicted)
    top_return = float(np.mean(actual[order[-quantile:]]))
    bottom_return = float(np.mean(actual[order[:quantile]]))
    spread = top_return - bottom_return
    improvement = (baseline_mae - mae) / baseline_mae if baseline_mae > 0 else 0.0
    composite = (
        0.30 * rank_ic
        + 0.20 * ((auc - 0.5) * 2.0)
        + 0.15 * ((directional - 0.5) * 2.0)
        + 0.15 * math.tanh(spread / 5.0)
        + 0.10 * math.tanh(top_return / 5.0)
        + 0.10 * np.clip(improvement, -1.0, 1.0)
    )
    quality = float(np.clip((composite + 0.15) / 0.65, 0.0, 1.0))
    return {
        "validation_rows": int(len(actual)),
        "mae": mae,
        "rmse": rmse,
        "baseline_mae": baseline_mae,
        "mae_improvement_pct": improvement * 100.0,
        "rank_ic": rank_ic,
        "directional_accuracy": directional,
        "auc": auc,
        "top_quantile_return": top_return,
        "bottom_quantile_return": bottom_return,
        "long_short_spread": spread,
        "composite_score": float(composite),
        "quality_score": quality,
    }


def _probability_reliability(actual_win: np.ndarray, probability: np.ndarray, bins: int = 10) -> dict:
    """返回 Brier 分数、ECE 和可直接在前端展示的概率分箱。"""
    actual = np.asarray(actual_win, dtype=float)
    predicted = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {"brier_score": None, "expected_calibration_error": None, "calibration_bins": []}
    rows = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, max(2, int(bins)) + 1)
    for index in range(len(edges) - 1):
        lower, upper = edges[index], edges[index + 1]
        mask = (predicted >= lower) & (predicted <= upper if index == len(edges) - 2 else predicted < upper)
        count = int(mask.sum())
        if not count:
            continue
        forecast = float(predicted[mask].mean())
        observed = float(actual[mask].mean())
        ece += count / len(actual) * abs(forecast - observed)
        rows.append({
            "range": f"{lower:.1f}-{upper:.1f}", "count": count,
            "predicted_probability": forecast, "observed_frequency": observed,
            "absolute_gap": abs(forecast - observed),
        })
    return {
        "brier_score": float(binary_brier_score_loss(actual, predicted)),
        "expected_calibration_error": float(ece),
        "calibration_bins": rows,
    }


def _model_capability_metrics(metrics: dict, config: dict) -> dict:
    """把回归排序能力和涨跌分类能力分开验收。

    A 股模型经常出现“收益排序有效、方向概率一般”或相反的情况。如果强制两种
    能力同时通过，会丢弃有用信息；如果整包放行，又会把未验证的输出带入报告。
    因此模型可以只贡献已经通过样本外验证的那一个预测分量。
    """
    validation_rows = int(metrics.get("validation_rows") or 0)
    mae = _safe_float(metrics.get("mae"), float("inf"))
    baseline_mae = _safe_float(metrics.get("baseline_mae"), 0.0)
    mae_ratio = mae / baseline_mae if baseline_mae > 0 else float("inf")
    rank_ic = _safe_float(metrics.get("rank_ic"), -1.0)
    auc = _safe_float(metrics.get("auc"), 0.0)
    directional = _safe_float(metrics.get("directional_accuracy"), 0.0)
    spread = _safe_float(metrics.get("long_short_spread"), -999.0)
    top_return = _safe_float(metrics.get("top_quantile_return"), -999.0)
    composite = _safe_float(metrics.get("composite_score"), -999.0)
    economic_floor = float(config.get("promotion_min_composite_score", 0.0))

    return_usable = bool(
        validation_rows >= 500
        and rank_ic >= float(config["promotion_min_rank_ic"])
        and spread >= float(config["promotion_min_long_short_spread_pct"])
        and top_return >= float(config.get("promotion_min_top_quantile_return_pct", 0.0))
        and mae_ratio <= float(config["promotion_max_mae_ratio"])
        and composite >= economic_floor
    )
    probability_usable = bool(
        validation_rows >= 500
        and auc >= float(config["promotion_min_auc"])
        and directional >= float(config["promotion_min_directional_accuracy"])
        and composite >= economic_floor
    )

    return_quality = float(np.clip(
        0.45 * np.clip(rank_ic / 0.10, 0.0, 1.0)
        + 0.35 * np.clip(spread / 5.0, 0.0, 1.0)
        + 0.20 * np.clip(
            (float(config["promotion_max_mae_ratio"]) - mae_ratio)
            / max(float(config["promotion_max_mae_ratio"]) - 1.0, 1e-9),
            0.0,
            1.0,
        ),
        0.0,
        1.0,
    ))
    probability_quality = float(np.clip(
        0.65 * np.clip((auc - 0.50) / 0.05, 0.0, 1.0)
        + 0.35 * np.clip((directional - 0.49) / 0.06, 0.0, 1.0),
        0.0,
        1.0,
    ))
    if not return_usable:
        return_quality *= 0.25
    if not probability_usable:
        probability_quality *= 0.25
    activation_quality = max(return_quality, probability_quality)
    capability_labels = []
    if return_usable:
        capability_labels.append("收益排序")
    if probability_usable:
        capability_labels.append("涨跌概率")
    return {
        "mae_ratio": mae_ratio,
        "return_usable": return_usable,
        "probability_usable": probability_usable,
        "is_usable": bool(return_usable or probability_usable),
        "return_quality_score": return_quality,
        "probability_quality_score": probability_quality,
        "activation_quality_score": activation_quality,
        "usable_capabilities": capability_labels,
    }


def _evaluate_model(frame: pd.DataFrame, period: str, model_key: str, config: dict) -> tuple[dict, object, object]:
    horizon = PERIOD_HORIZONS[period]
    splits = _walk_forward_splits(frame, horizon, config)
    if not splits:
        raise ValueError(f"{PERIOD_LABELS[period]}缺少足够的时序验证样本")
    actual_parts: list[np.ndarray] = []
    prediction_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    for fold_index, (train, validation) in enumerate(splits):
        regressor, classifier = _model_bundle(model_key, config["random_seed"] + fold_index)
        train_x = train[FEATURE_COLUMNS]
        validation_x = validation[FEATURE_COLUMNS]
        train_y = train["target_return_pct"].to_numpy(dtype=float)
        train_class = train["target_win"].to_numpy(dtype=int)
        regressor.fit(train_x, train_y)
        classifier.fit(train_x, train_class)
        actual_parts.append(validation["target_return_pct"].to_numpy(dtype=float))
        prediction_parts.append(np.asarray(regressor.predict(validation_x), dtype=float))
        probability_parts.append(_positive_probability(classifier, validation_x))
    metrics = _prediction_metrics(
        np.concatenate(actual_parts),
        np.concatenate(prediction_parts),
        np.concatenate(probability_parts),
    )
    metrics.update(_model_capability_metrics(metrics, config))
    final_frame = _sample_frame(frame, config["max_training_rows"], config["random_seed"] + 999)
    final_regressor, final_classifier = _model_bundle(model_key, config["random_seed"] + 999)
    final_regressor.fit(final_frame[FEATURE_COLUMNS], final_frame["target_return_pct"].to_numpy(dtype=float))
    final_classifier.fit(final_frame[FEATURE_COLUMNS], final_frame["target_win"].to_numpy(dtype=int))
    metrics["training_rows"] = int(len(final_frame))
    metrics["fold_count"] = int(len(splits))
    return metrics, final_regressor, final_classifier


def _fit_risk_models(frame: pd.DataFrame, config: dict) -> dict:
    _ensure_ml_imports()
    sampled = _sample_frame(frame, config["max_training_rows"], config["random_seed"] + 1777)
    input_pipeline = [("imputer", SimpleImputer(strategy="median"))]
    upside = Pipeline(
        input_pipeline
        + [("model", HistGradientBoostingRegressor(loss="quantile", quantile=0.65, max_iter=160, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.5, random_state=config["random_seed"] + 1777))]
    )
    drawdown = Pipeline(
        [("imputer", SimpleImputer(strategy="median")),
         ("model", HistGradientBoostingRegressor(loss="quantile", quantile=0.25, max_iter=160, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.5, random_state=config["random_seed"] + 1888))]
    )
    upside.fit(sampled[FEATURE_COLUMNS], sampled["target_upside_pct"].to_numpy(dtype=float))
    drawdown.fit(sampled[FEATURE_COLUMNS], sampled["target_drawdown_pct"].to_numpy(dtype=float))
    return {"upside_model": upside, "drawdown_model": drawdown, "training_rows": int(len(sampled))}


def _outcome_rows_from_experiments(root: Path) -> pd.DataFrame:
    frames = []
    for path in sorted((root / "data" / "historical_experiments").glob("*/trade_results.csv"))[-30:]:
        try:
            frame = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        if frame.empty or "return_pct" not in frame.columns:
            continue
        frame = frame[frame.get("outcome_status", "") == "evaluated"].copy()
        frame["event_date"] = frame.get("cutoff_date")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _outcome_rows_from_database(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"recommendation_items", "recommendation_runs"}.issubset(tables):
            return pd.DataFrame()
        return pd.read_sql_query(
            """
            SELECT i.*, r.report_date AS event_date, r.period, r.algorithm_key
            FROM recommendation_items i
            JOIN recommendation_runs r ON r.run_id = i.run_id
            WHERE i.return_pct IS NOT NULL AND i.outcome_status = 'evaluated'
            """,
            conn,
        )


def load_outcome_training_frame(root: Path, db_path: Path) -> pd.DataFrame:
    frames = [_outcome_rows_from_experiments(root), _outcome_rows_from_database(db_path)]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True, sort=False)
    for column in ["base_score", "algorithm_score", "entry_price", "predicted_sell_price", "stop_loss", "max_position_pct", "return_pct"]:
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    entry = frame["entry_price"].replace(0, np.nan)
    risk = (entry - frame["stop_loss"]) / entry
    reward = (frame["predicted_sell_price"] - entry) / entry
    frame["risk_pct"] = risk.clip(0, 1)
    frame["target_pct"] = reward.clip(-1, 2)
    frame["reward_risk"] = (reward / risk.replace(0, np.nan)).clip(-10, 20)
    frame["max_position_pct"] = frame["max_position_pct"].fillna(0.0)
    frame["period"] = frame.get("period", "daily").fillna("daily").astype(str)
    frame["asset_type"] = frame.get("asset_type", "stock").fillna("stock").astype(str)
    frame["strategy_name"] = frame.get("strategy_name", "unknown").fillna("unknown").astype(str)
    frame["event_date"] = pd.to_datetime(frame.get("event_date"), errors="coerce")
    frame["target_win"] = (frame["return_pct"] > 0).astype(int)
    dedupe = [column for column in ["event_date", "period", "symbol", "strategy_name", "entry_price"] if column in frame.columns]
    if dedupe:
        frame = frame.drop_duplicates(dedupe, keep="last")
    columns = [
        "event_date", "base_score", "algorithm_score", "risk_pct", "target_pct", "reward_risk",
        "max_position_pct", "period", "asset_type", "strategy_name", "return_pct", "target_win",
    ]
    return frame[columns].dropna(subset=["event_date", "return_pct"]).sort_values("event_date").reset_index(drop=True)


def _fit_outcome_calibrator(frame: pd.DataFrame, config: dict) -> tuple[dict | None, dict]:
    _ensure_ml_imports()
    if frame.empty or len(frame) < config["min_outcome_samples"]:
        return None, {"available": False, "sample_count": int(len(frame)), "reason": "已完成推荐结果样本不足"}
    numerical = ["base_score", "algorithm_score", "risk_pct", "target_pct", "reward_risk", "max_position_pct"]
    categorical = ["period", "asset_type", "strategy_name"]
    preprocessor = ColumnTransformer(
        [
            ("number", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numerical),
            ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=3))]), categorical),
        ],
        remainder="drop",
    )
    # 严格按时间切成训练、概率校准、最终评估三段，避免用同一段数据既校准又验收。
    split_index = max(config["min_outcome_samples"] // 2, int(len(frame) * 0.70))
    train = frame.iloc[:split_index]
    holdout = frame.iloc[split_index:]
    calibration_size = max(20, len(holdout) // 2)
    calibration = holdout.iloc[:calibration_size]
    validation = holdout.iloc[calibration_size:]
    if validation.empty:
        validation = calibration
    regressor = Pipeline(
        [
            ("preprocess", clone(preprocessor)),
            ("model", HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=21, min_samples_leaf=20, l2_regularization=2.0, random_state=config["random_seed"] + 2222)),
        ]
    )
    classifier = Pipeline(
        [
            ("preprocess", clone(preprocessor)),
            ("model", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=21, min_samples_leaf=20, l2_regularization=2.0, random_state=config["random_seed"] + 2333)),
        ]
    )
    regressor.fit(train[numerical + categorical], train["return_pct"])
    classifier.fit(train[numerical + categorical], train["target_win"])
    calibration_probability = _positive_probability(classifier, calibration[numerical + categorical])
    probability_calibrator = None
    if len(calibration) >= 30 and calibration["target_win"].nunique() > 1:
        probability_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        probability_calibrator.fit(calibration_probability, calibration["target_win"].to_numpy(dtype=float))
    predicted = regressor.predict(validation[numerical + categorical])
    raw_probability = _positive_probability(classifier, validation[numerical + categorical])
    probability = (
        np.asarray(probability_calibrator.predict(raw_probability), dtype=float)
        if probability_calibrator is not None else raw_probability
    )
    metrics = _prediction_metrics(validation["return_pct"].to_numpy(), predicted, probability)
    raw_reliability = _probability_reliability(validation["target_win"].to_numpy(), raw_probability)
    calibrated_reliability = _probability_reliability(validation["target_win"].to_numpy(), probability)
    calibrator_return_usable = bool(
        metrics.get("rank_ic", -1) >= 0.0
        and metrics.get("mae", float("inf")) <= metrics.get("baseline_mae", 0.0) * 1.05
    )
    calibrator_probability_usable = bool(
        metrics.get("auc", 0.0) >= 0.52
        and metrics.get("directional_accuracy", 0.0) >= 0.52
        and calibrated_reliability.get("brier_score", 1.0) <= raw_reliability.get("brier_score", 1.0) + 0.005
        and calibrated_reliability.get("expected_calibration_error", 1.0) <= 0.15
    )
    final_regressor = clone(regressor).fit(frame[numerical + categorical], frame["return_pct"])
    final_classifier = clone(classifier).fit(frame[numerical + categorical], frame["target_win"])
    artifact = {
        "regressor": final_regressor,
        "classifier": final_classifier,
        "probability_calibrator": probability_calibrator,
        "numerical_columns": numerical,
        "categorical_columns": categorical,
        "sample_count": int(len(frame)),
    }
    metrics.update({
        "available": bool(calibrator_return_usable or calibrator_probability_usable),
        "return_usable": calibrator_return_usable,
        "probability_usable": calibrator_probability_usable,
        "sample_count": int(len(frame)),
        "calibration_sample_count": int(len(calibration)),
        "evaluation_sample_count": int(len(validation)),
        "raw_brier_score": raw_reliability.get("brier_score"),
        "brier_score": calibrated_reliability.get("brier_score"),
        "expected_calibration_error": calibrated_reliability.get("expected_calibration_error"),
        "calibration_bins": calibrated_reliability.get("calibration_bins", []),
        "reason": (
            "真实结果校准仅启用已通过样本外验证的输出分量"
            if calibrator_return_usable or calibrator_probability_usable
            else "真实结果校准模型未通过收益回归或方向分类质量门槛"
        ),
    })
    return artifact, metrics


def _ensemble_weights(model_rows: list[dict], capability: str = "activation") -> dict[str, float]:
    flag_name = {
        "return": "return_usable",
        "probability": "probability_usable",
        "activation": "is_usable",
    }.get(capability, "is_usable")
    quality_name = {
        "return": "return_quality_score",
        "probability": "probability_quality_score",
        "activation": "activation_quality_score",
    }.get(capability, "activation_quality_score")
    selected = [row for row in model_rows if bool(row.get(flag_name))]
    if not selected:
        return {}
    scores = np.array([_safe_float(row.get(quality_name), 0.0) for row in selected], dtype=float)
    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    shifted = scores - np.max(scores)
    raw = np.exp(np.clip(shifted * 4.0, -20, 20))
    raw = raw / raw.sum() if raw.sum() else np.full_like(raw, 1.0 / len(raw))
    return {row["model_key"]: round(float(weight), 8) for row, weight in zip(selected, raw)}


def _training_report(summary: dict) -> str:
    lines = [
        "# 星枢量化机器学习训练报告",
        "",
        f"- 训练编号：{summary.get('training_run_id')}",
        f"- 创建时间：{summary.get('created_at')}",
        f"- 行情范围：{summary.get('data_start')} 至 {summary.get('data_end')}",
        f"- 历史行情行数：{summary.get('history_rows', 0):,}",
        f"- 已完成推荐结果样本：{summary.get('outcome_rows', 0):,}",
        "- 防泄漏：技术特征只使用预测日及以前数据；验证集前按持有周期清除标签重叠区间。",
        "",
        "## 各周期模型排名",
    ]
    for period in summary.get("periods", []):
        lines.extend(["", f"### {period.get('period_label', period.get('period'))}"])
        lines.append("| 排名 | 模型 | 可用能力 | 验证样本 | MAE | Rank IC | AUC | Top10%收益 | 多空差 | 激活质量 | 是否冠军 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for rank, row in enumerate(period.get("models", []), start=1):
            lines.append(
                f"| {rank} | {row.get('model_label')} | {', '.join(row.get('usable_capabilities') or []) or '未通过'} | {row.get('validation_rows', 0):,} | "
                f"{_safe_float(row.get('mae'), 0):.4f} | {_safe_float(row.get('rank_ic'), 0):.4f} | "
                f"{_safe_float(row.get('auc'), .5):.4f} | {_safe_float(row.get('top_quantile_return'), 0):.4f}% | "
                f"{_safe_float(row.get('long_short_spread'), 0):.4f}% | {_safe_float(row.get('activation_quality_score'), 0):.4f} | "
                f"{'是' if row.get('is_champion') else '否'} |"
            )
    calibrator = summary.get("outcome_calibrator", {})
    lines.extend(
        [
            "",
            "## 推荐结果校准模型",
            f"- 状态：{'已训练' if calibrator.get('available') else '未启用'}",
            f"- 样本数：{int(calibrator.get('sample_count', 0)):,}",
            f"- 已验证能力：{'、'.join([label for enabled, label in [(calibrator.get('return_usable'), '收益校准'), (calibrator.get('probability_usable'), '胜率校准')] if enabled]) or '未通过'}",
            f"- 说明：{calibrator.get('reason', '结合历史盲测和真实回填收益，对规则信号进行二次校准。')}",
            "",
        ]
    )
    promotion = summary.get("promotion") or {}
    lines.extend([
        "## 模型晋级结果",
        f"- 活动版本：{promotion.get('active_training_run_id') or summary.get('training_run_id')}",
        f"- 本轮是否替换现役：{'是' if promotion.get('promoted_any') else '否'}",
        f"- 最低质量提升要求：{_safe_float(promotion.get('minimum_quality_improvement'), 0):.4f}",
    ])
    for decision in promotion.get("decisions", []):
        lines.append(
            f"- {PERIOD_LABELS.get(decision.get('period'), decision.get('period'))} / "
            f"{decision.get('model_label', decision.get('model_key'))}：{decision.get('status')}"
        )
    lines.extend([
        "",
        "## 使用原则",
        "- 规则模型继续作为安全基线；机器学习模型不可用或质量不足时自动回退。",
        "- 收益排序与涨跌概率分别验收，预测时只调用已经通过样本外验证的能力。",
        "- 新训练版本作为挑战者；质量分未超过现役版本时不会自动替换。",
        "- 机器学习预测不构成收益保证，实际使用仍受交易成本、停牌、涨跌停和行情结构变化影响。",
    ])
    return "\n".join(lines)


def _decorate_candidate_manifest(candidate_manifest: dict, config: dict) -> dict:
    """补齐能力门槛、分能力权重和候选冠军，兼容旧训练产物。"""
    manifest = json.loads(json.dumps(candidate_manifest, ensure_ascii=False, default=str))
    for period, period_meta in (manifest.get("periods") or {}).items():
        raw_models = period_meta.get("models") or {}
        rows = []
        for model_key, raw_row in raw_models.items():
            row = dict(raw_row or {})
            row["model_key"] = str(row.get("model_key") or model_key)
            row["model_label"] = str(row.get("model_label") or MODEL_LABELS.get(row["model_key"], row["model_key"]))
            row.update(_model_capability_metrics(row, config))
            row["source_training_run_id"] = str(
                row.get("source_training_run_id") or manifest.get("training_run_id") or ""
            )
            rows.append(row)
        rows.sort(key=_model_sort_key, reverse=True)
        champion = rows[0] if rows and rows[0].get("is_usable") else None
        for row in rows:
            row["is_champion"] = bool(champion and row["model_key"] == champion["model_key"])
        period_meta["period"] = period
        period_meta["models"] = {row["model_key"]: row for row in rows}
        period_meta["champion_model_key"] = champion.get("model_key") if champion else ""
        period_meta["champion_model_label"] = champion.get("model_label") if champion else ""
        period_meta["ensemble_return_weights"] = _ensemble_weights(rows, "return")
        period_meta["ensemble_probability_weights"] = _ensemble_weights(rows, "probability")
        period_meta["ensemble_weights"] = _ensemble_weights(rows, "activation")
    return manifest


def _calibrator_capabilities(meta: dict | None) -> dict | None:
    if not isinstance(meta, dict):
        return None
    output = dict(meta)
    metrics = dict(output.get("metrics") or {})
    return_usable = bool(metrics.get("return_usable")) if "return_usable" in metrics else bool(
        metrics.get("rank_ic", -1) >= 0.0
        and metrics.get("mae", float("inf")) <= metrics.get("baseline_mae", 0.0) * 1.05
    )
    probability_usable = bool(metrics.get("probability_usable")) if "probability_usable" in metrics else bool(
        metrics.get("auc", 0.0) >= 0.52
        and metrics.get("directional_accuracy", 0.0) >= 0.52
    )
    metrics["return_usable"] = return_usable
    metrics["probability_usable"] = probability_usable
    metrics["available"] = bool(return_usable or probability_usable)
    output["metrics"] = metrics
    return output


def promote_ml_manifest(root: Path, candidate_manifest: dict, config: dict) -> tuple[dict, dict]:
    """把通过验证且优于现役的挑战者写入活动模型清单。

    活动清单可以混合多个训练版本：未参与本轮训练或本轮表现退化的模型继续保留，
    新版本只有在相同周期、相同模型的激活质量分提升后才替换。
    """
    root = Path(root).resolve()
    candidate = _decorate_candidate_manifest(candidate_manifest, config)
    # 旧活动模型也必须重新按本轮门槛验收；否则旧版本可能凭历史 is_usable 标记永久占位。
    incumbent_raw = active_ml_manifest(root) or {}
    incumbent = _decorate_candidate_manifest(incumbent_raw, config) if incumbent_raw else {}
    improvement = float(config.get("promotion_min_quality_improvement", 0.01))
    retired_models = {str(key) for key in config.get("retired_models", [])}
    decisions: list[dict] = []
    active_periods: dict[str, dict] = {}
    promoted_any = False

    all_periods = list(dict.fromkeys([
        *(incumbent.get("periods") or {}).keys(),
        *(candidate.get("periods") or {}).keys(),
    ]))
    for period in all_periods:
        incumbent_period = dict((incumbent.get("periods") or {}).get(period) or {})
        candidate_period = dict((candidate.get("periods") or {}).get(period) or {})
        incumbent_models = dict(incumbent_period.get("models") or {})
        candidate_models = dict(candidate_period.get("models") or {})
        selected_models: dict[str, dict] = {}
        period_promoted = False

        for model_key, candidate_row_raw in candidate_models.items():
            if model_key in retired_models:
                continue
            candidate_row = dict(candidate_row_raw)
            incumbent_row = dict(incumbent_models.get(model_key) or {})
            candidate_quality = _safe_float(candidate_row.get("activation_quality_score"), 0.0)
            incumbent_quality = _safe_float(incumbent_row.get("activation_quality_score"), -1.0)
            same_active_source = bool(
                incumbent_row
                and str(incumbent_row.get("source_training_run_id") or "")
                == str(candidate_row.get("source_training_run_id") or "")
            )
            if candidate_row.get("is_usable") and same_active_source:
                candidate_row["promotion_status"] = "already_active"
                selected_models[model_key] = candidate_row
                period_promoted = True
                promoted_any = True
                status = "已是现役版本"
            elif not candidate_row.get("is_usable"):
                if incumbent_row.get("is_usable"):
                    incumbent_row["promotion_status"] = "retained_after_rejected_challenger"
                    selected_models[model_key] = incumbent_row
                    status = "保留现役：挑战者未通过能力门槛"
                else:
                    status = "拒绝上线：未通过能力门槛"
            elif incumbent_row.get("is_usable") and candidate_quality < incumbent_quality + improvement:
                incumbent_row["promotion_status"] = "retained_better_incumbent"
                selected_models[model_key] = incumbent_row
                status = "保留现役：挑战者提升不足"
            else:
                candidate_row["promotion_status"] = "promoted"
                selected_models[model_key] = candidate_row
                period_promoted = True
                promoted_any = True
                status = "晋级上线"
            decisions.append({
                "period": period,
                "model_key": model_key,
                "model_label": candidate_row.get("model_label", MODEL_LABELS.get(model_key, model_key)),
                "status": status,
                "candidate_quality": candidate_quality,
                "incumbent_quality": incumbent_quality if incumbent_row else None,
                "return_usable": bool(candidate_row.get("return_usable")),
                "probability_usable": bool(candidate_row.get("probability_usable")),
            })

        for model_key, incumbent_row_raw in incumbent_models.items():
            if model_key in retired_models or model_key in candidate_models or not bool(incumbent_row_raw.get("is_usable")):
                continue
            incumbent_row = dict(incumbent_row_raw)
            incumbent_row["promotion_status"] = "retained_not_retrained"
            selected_models[model_key] = incumbent_row
            decisions.append({
                "period": period,
                "model_key": model_key,
                "model_label": incumbent_row.get("model_label", MODEL_LABELS.get(model_key, model_key)),
                "status": "保留现役：本轮未训练",
                "candidate_quality": None,
                "incumbent_quality": _safe_float(incumbent_row.get("activation_quality_score"), 0.0),
                "return_usable": bool(incumbent_row.get("return_usable")),
                "probability_usable": bool(incumbent_row.get("probability_usable")),
            })

        rows = list(selected_models.values())
        if not rows:
            continue
        rows.sort(key=_model_sort_key, reverse=True)
        champion = rows[0]
        for row in rows:
            row["is_champion"] = row["model_key"] == champion["model_key"]
        base_period = candidate_period if period_promoted or not incumbent_period else incumbent_period
        risk_path = (
            candidate_period.get("risk_artifact_path")
            if period_promoted or not incumbent_period
            else incumbent_period.get("risk_artifact_path")
        )
        active_periods[period] = {
            **{key: value for key, value in base_period.items() if key not in {
                "models", "ensemble_weights", "ensemble_return_weights", "ensemble_probability_weights",
                "champion_model_key", "champion_model_label", "risk_artifact_path",
            }},
            "period": period,
            "champion_model_key": champion["model_key"],
            "champion_model_label": champion.get("model_label", champion["model_key"]),
            "ensemble_weights": _ensemble_weights(rows, "activation"),
            "ensemble_return_weights": _ensemble_weights(rows, "return"),
            "ensemble_probability_weights": _ensemble_weights(rows, "probability"),
            "risk_artifact_path": risk_path,
            "models": {row["model_key"]: row for row in rows},
        }

    candidate_calibrator = _calibrator_capabilities(candidate.get("outcome_calibrator"))
    incumbent_calibrator = _calibrator_capabilities(incumbent.get("outcome_calibrator"))
    candidate_calibrator_quality = _safe_float(((candidate_calibrator or {}).get("metrics") or {}).get("quality_score"), -1.0)
    incumbent_calibrator_quality = _safe_float(((incumbent_calibrator or {}).get("metrics") or {}).get("quality_score"), -1.0)
    same_calibrator = bool(
        candidate_calibrator
        and incumbent_calibrator
        and candidate_calibrator.get("artifact_path") == incumbent_calibrator.get("artifact_path")
    )
    if candidate_calibrator and (candidate_calibrator.get("metrics") or {}).get("available") and (
        same_calibrator
        or
        not incumbent_calibrator
        or not (incumbent_calibrator.get("metrics") or {}).get("available")
        or candidate_calibrator_quality >= incumbent_calibrator_quality + improvement
    ):
        active_calibrator = candidate_calibrator
        calibrator_status = "已是现役版本" if same_calibrator else "晋级上线"
        promoted_any = True
    else:
        active_calibrator = incumbent_calibrator
        calibrator_status = "保留现役" if incumbent_calibrator else "未启用"

    source_run_ids = sorted({
        str(row.get("source_training_run_id") or "")
        for period_meta in active_periods.values()
        for row in (period_meta.get("models") or {}).values()
        if str(row.get("source_training_run_id") or "")
    })
    active = {
        "training_run_id": (
            str(candidate.get("training_run_id") or "")
            if promoted_any or not incumbent
            else str(incumbent.get("training_run_id") or "")
        ),
        "last_evaluated_training_run_id": str(candidate.get("training_run_id") or ""),
        "active_training_run_ids": source_run_ids,
        "created_at": candidate.get("created_at"),
        "completed_at": candidate.get("completed_at"),
        "data_start": candidate.get("data_start"),
        "data_end": candidate.get("data_end"),
        "feature_version": candidate.get("feature_version", FEATURE_VERSION),
        "model_version": candidate.get("model_version", MODEL_VERSION),
        "periods": active_periods,
        "outcome_calibrator": active_calibrator,
    }
    promotion = {
        "promoted_any": promoted_any,
        "candidate_training_run_id": candidate.get("training_run_id"),
        "active_training_run_id": active.get("training_run_id"),
        "active_training_run_ids": source_run_ids,
        "minimum_quality_improvement": improvement,
        "calibrator_status": calibrator_status,
        "decisions": decisions,
    }
    active["promotion"] = promotion
    return active, promotion


def promote_ml_training_run(root: Path, training_run_id: str, db_path: Path | None = None) -> dict:
    """重新评估已完成训练并应用当前晋级规则，供迁移和故障恢复使用。"""
    root = Path(root).resolve()
    run_dir = root / "data" / "ml_models" / str(training_run_id)
    manifest_path = run_dir / "manifest.json"
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"
    if not manifest_path.exists() or not config_path.exists():
        raise ValueError(f"训练产物不完整：{training_run_id}")
    config = validate_ml_training_config(json.loads(config_path.read_text(encoding="utf-8")))
    current_policy = load_ml_config(root)
    for key, value in current_policy.items():
        if key.startswith("promotion_"):
            config[key] = value
    candidate = _decorate_candidate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")), config)
    active, promotion = promote_ml_manifest(root, candidate, config)
    candidate["promotion"] = promotion
    _write_json(manifest_path, candidate)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["promotion"] = promotion
        for period_summary in summary.get("periods", []):
            period_meta = (candidate.get("periods") or {}).get(period_summary.get("period")) or {}
            period_summary.update({
                "champion_model_key": period_meta.get("champion_model_key"),
                "champion_model_label": period_meta.get("champion_model_label"),
                "ensemble_weights": period_meta.get("ensemble_weights", {}),
                "ensemble_return_weights": period_meta.get("ensemble_return_weights", {}),
                "ensemble_probability_weights": period_meta.get("ensemble_probability_weights", {}),
                "models": list((period_meta.get("models") or {}).values()),
            })
        calibrator_meta = _calibrator_capabilities(candidate.get("outcome_calibrator"))
        if calibrator_meta:
            summary["outcome_calibrator"] = calibrator_meta.get("metrics", {})
        _write_json(summary_path, summary)
        (run_dir / "机器学习训练报告.md").write_text(_training_report(summary), encoding="utf-8")
        selected_db = Path(db_path or root / "data" / "quant_data.sqlite")
        if selected_db.exists():
            with sqlite3.connect(selected_db) as conn:
                ensure_ml_schema(conn)
                conn.execute(
                    "UPDATE ml_training_runs SET summary_json = ? WHERE training_run_id = ?",
                    (json.dumps(_json_value(summary), ensure_ascii=False), training_run_id),
                )
                for period_summary in summary.get("periods", []):
                    for row in period_summary.get("models", []):
                        conn.execute(
                            "UPDATE ml_model_registry SET is_champion = ?, is_usable = ?, quality_score = ? WHERE model_id = ?",
                            (
                                int(bool(row.get("is_champion"))),
                                int(bool(row.get("is_usable"))),
                                row.get("activation_quality_score", row.get("quality_score")),
                                f"{training_run_id}:{period_summary.get('period')}:{row.get('model_key')}",
                            ),
                        )
    active_path = root / "data" / "ml_models" / "active_manifest.json"
    temporary_active = active_path.with_suffix(".tmp")
    _write_json(temporary_active, active)
    os.replace(temporary_active, active_path)
    return {"ok": True, "training_run_id": training_run_id, "active_manifest": active, "promotion": promotion}


def run_ml_training(
    root: Path,
    db_path: Path | None = None,
    raw_config: dict | None = None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    _ensure_ml_imports()
    root = Path(root).resolve()
    selected_db = Path(db_path or root / "data" / "quant_data.sqlite").resolve()
    config = load_ml_config(root, raw_config)
    if not config.get("enabled", True):
        raise ValueError("machine_learning.enabled 当前为 false")

    training_run_id = f"ml_{dt.datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    created_at = dt.datetime.now().isoformat(timespec="seconds")
    output_dir = root / "data" / "ml_models" / training_run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    relative_output = output_dir.relative_to(root).as_posix()

    with sqlite3.connect(selected_db) as conn:
        ensure_ml_schema(conn)
        conn.execute(
            """
            INSERT INTO ml_training_runs (
                training_run_id, created_at, status, config_json, output_dir
            ) VALUES (?, ?, 'running', ?, ?)
            """,
            (training_run_id, created_at, json.dumps(config, ensure_ascii=False, sort_keys=True), relative_output),
        )

    def update(values: dict) -> None:
        if progress:
            progress({"training_run_id": training_run_id, **values})

    try:
        update({"phase": "loading", "message": "正在读取个股和 ETF 历史日线", "percent": 2.0})
        history = load_history_frame(selected_db)
        data_start = pd.Timestamp(history["trade_date"].min()).date().isoformat()
        data_end = pd.Timestamp(history["trade_date"].max()).date().isoformat()
        outcome_frame = load_outcome_training_frame(root, selected_db)
        summary = {
            "ok": True,
            "status": "complete",
            "training_run_id": training_run_id,
            "created_at": created_at,
            "completed_at": None,
            "data_start": data_start,
            "data_end": data_end,
            "history_rows": int(len(history)),
            "outcome_rows": int(len(outcome_frame)),
            "feature_version": FEATURE_VERSION,
            "model_version": MODEL_VERSION,
            "config": config,
            "periods": [],
            "output_dir": str(output_dir),
            "output_dir_relative": relative_output,
        }
        manifest = {
            "training_run_id": training_run_id,
            "created_at": created_at,
            "data_start": data_start,
            "data_end": data_end,
            "feature_version": FEATURE_VERSION,
            "model_version": MODEL_VERSION,
            "periods": {},
            "outcome_calibrator": None,
        }
        registry_rows: list[tuple] = []
        total_periods = len(config["periods"])
        feature_cache: dict[tuple[str, str], pd.DataFrame] = {}
        for period_index, period in enumerate(config["periods"]):
            base_percent = 5.0 + period_index * (75.0 / max(total_periods, 1))
            update({"phase": "features", "message": f"正在生成{PERIOD_LABELS[period]}训练特征和未来标签", "percent": base_percent})
            dataset = build_training_dataset(history, period, progress=update, feature_cache=feature_cache)
            if len(dataset) < config["min_training_rows"]:
                raise ValueError(f"{PERIOD_LABELS[period]}可用训练样本只有 {len(dataset)} 条，低于最低要求 {config['min_training_rows']} 条")
            model_rows = []
            for model_index, model_key in enumerate(config["models"]):
                percent = base_percent + (model_index + 0.2) / max(len(config["models"]), 1) * (60.0 / max(total_periods, 1))
                update({"phase": "training", "message": f"{PERIOD_LABELS[period]}正在训练 {MODEL_LABELS[model_key]}", "percent": min(percent, 88.0)})
                metrics, regressor, classifier = _evaluate_model(dataset, period, model_key, config)
                artifact_name = f"{period}_{model_key}.joblib"
                artifact_path = output_dir / artifact_name
                joblib.dump(
                    {
                        "training_run_id": training_run_id,
                        "period": period,
                        "horizon": PERIOD_HORIZONS[period],
                        "model_key": model_key,
                        "model_label": MODEL_LABELS[model_key],
                        "model_version": MODEL_VERSION,
                        "feature_version": FEATURE_VERSION,
                        "feature_columns": FEATURE_COLUMNS,
                        "regressor": regressor,
                        "classifier": classifier,
                        "metrics": metrics,
                    },
                    artifact_path,
                    compress=3,
                )
                row = {
                    "model_key": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "artifact_path": artifact_path.relative_to(root).as_posix(),
                    "source_training_run_id": training_run_id,
                    **metrics,
                }
                model_rows.append(row)
            model_rows.sort(key=_model_sort_key, reverse=True)
            champion = model_rows[0] if model_rows and model_rows[0].get("is_usable") else None
            for row in model_rows:
                row["is_champion"] = bool(champion and row["model_key"] == champion["model_key"])
            weights = _ensemble_weights(model_rows, "activation")
            return_weights = _ensemble_weights(model_rows, "return")
            probability_weights = _ensemble_weights(model_rows, "probability")
            risk_artifact = _fit_risk_models(dataset, config)
            risk_name = f"{period}_risk_quantiles.joblib"
            joblib.dump(
                {
                    "training_run_id": training_run_id,
                    "period": period,
                    "feature_columns": FEATURE_COLUMNS,
                    "feature_version": FEATURE_VERSION,
                    **risk_artifact,
                },
                output_dir / risk_name,
                compress=3,
            )
            period_summary = {
                "period": period,
                "period_label": PERIOD_LABELS[period],
                "horizon_trade_days": PERIOD_HORIZONS[period],
                "dataset_rows": int(len(dataset)),
                "dataset_start": pd.Timestamp(dataset["trade_date"].min()).date().isoformat(),
                "dataset_end": pd.Timestamp(dataset["trade_date"].max()).date().isoformat(),
                "champion_model_key": champion["model_key"] if champion else "",
                "champion_model_label": champion["model_label"] if champion else "暂无通过门槛的模型",
                "ensemble_weights": weights,
                "ensemble_return_weights": return_weights,
                "ensemble_probability_weights": probability_weights,
                "models": model_rows,
            }
            summary["periods"].append(period_summary)
            manifest["periods"][period] = {
                **{key: value for key, value in period_summary.items() if key != "models"},
                "risk_artifact_path": (output_dir / risk_name).relative_to(root).as_posix(),
                "models": {row["model_key"]: row for row in model_rows},
            }
            for row in model_rows:
                registry_rows.append(
                    (
                        f"{training_run_id}:{period}:{row['model_key']}", training_run_id, period,
                        row["model_key"], row["model_label"], MODEL_VERSION, row["artifact_path"],
                        int(row.get("training_rows", 0)), int(row.get("validation_rows", 0)),
                        row.get("mae"), row.get("rmse"), row.get("baseline_mae"), row.get("rank_ic"),
                        row.get("directional_accuracy"), row.get("auc"), row.get("top_quantile_return"),
                        row.get("long_short_spread"), row.get("composite_score"), row.get("activation_quality_score"),
                        int(bool(row.get("is_champion"))), int(bool(row.get("is_usable"))), created_at,
                    )
                )

        update({"phase": "calibration", "message": "正在用历史盲测和真实收益训练推荐结果校准模型", "percent": 90.0})
        calibrator, calibrator_metrics = _fit_outcome_calibrator(outcome_frame, config)
        if calibrator is not None:
            calibrator_path = output_dir / "outcome_calibrator.joblib"
            joblib.dump(
                {
                    "training_run_id": training_run_id,
                    "model_version": MODEL_VERSION,
                    "artifact": calibrator,
                    "metrics": calibrator_metrics,
                },
                calibrator_path,
                compress=3,
            )
            manifest["outcome_calibrator"] = _calibrator_capabilities({
                "artifact_path": calibrator_path.relative_to(root).as_posix(),
                "metrics": calibrator_metrics,
            })
        summary["outcome_calibrator"] = calibrator_metrics

        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        summary["completed_at"] = completed_at
        manifest["completed_at"] = completed_at
        manifest = _decorate_candidate_manifest(manifest, config)
        if config.get("evaluation_only"):
            active_manifest = active_ml_manifest(root) or {}
            promotion = {
                "promoted_any": False,
                "evaluation_only": True,
                "candidate_training_run_id": training_run_id,
                "active_training_run_id": active_manifest.get("training_run_id"),
                "minimum_quality_improvement": config.get("promotion_min_quality_improvement"),
                "calibrator_status": "仅盲测评估，未改变现役模型",
                "decisions": [],
            }
        else:
            incumbent_manifest = active_ml_manifest(root) or {}
            proposed_manifest, proposed_promotion = promote_ml_manifest(root, manifest, config)
            if incumbent_manifest:
                # 新版本先进入影子组合，不再因一次训练分数较高就直接接管生产。
                challenger_path = root / "data" / "ml_models" / "challenger_manifest.json"
                proposed_manifest["deployment"] = {
                    "status": "shadow",
                    "staged_at": completed_at,
                    "challenger_training_run_id": training_run_id,
                    "incumbent_training_run_id": incumbent_manifest.get("training_run_id"),
                }
                _write_json(challenger_path, proposed_manifest)
                active_manifest = incumbent_manifest
                promotion = {
                    "promoted_any": False,
                    "shadow_staged": True,
                    "candidate_training_run_id": training_run_id,
                    "active_training_run_id": incumbent_manifest.get("training_run_id"),
                    "minimum_quality_improvement": config.get("promotion_min_quality_improvement"),
                    "calibrator_status": "挑战者影子运行中",
                    "decisions": proposed_promotion.get("decisions", []),
                    "reason": "训练门槛通过，已进入影子组合；达到真实完成样本和稳定性门槛前不替换现役。",
                }
            else:
                active_manifest, promotion = proposed_manifest, proposed_promotion
        manifest["promotion"] = promotion
        summary["promotion"] = promotion
        for period_summary in summary["periods"]:
            period_meta = manifest["periods"].get(period_summary["period"], {})
            period_summary.update({
                "champion_model_key": period_meta.get("champion_model_key"),
                "champion_model_label": period_meta.get("champion_model_label"),
                "ensemble_weights": period_meta.get("ensemble_weights", {}),
                "ensemble_return_weights": period_meta.get("ensemble_return_weights", {}),
                "ensemble_probability_weights": period_meta.get("ensemble_probability_weights", {}),
                "models": list((period_meta.get("models") or {}).values()),
            })
        if manifest.get("outcome_calibrator"):
            summary["outcome_calibrator"] = manifest["outcome_calibrator"].get("metrics", {})
        _write_json(output_dir / "config.json", config)
        _write_json(output_dir / "summary.json", summary)
        _write_json(output_dir / "manifest.json", manifest)
        pd.DataFrame(
            [
                {"period": period["period"], **row}
                for period in summary["periods"]
                for row in period["models"]
            ]
        ).to_csv(output_dir / "model_ranking.csv", index=False, encoding="utf-8-sig")
        (output_dir / "机器学习训练报告.md").write_text(_training_report(summary), encoding="utf-8")
        if not config.get("evaluation_only"):
            active_path = root / "data" / "ml_models" / "active_manifest.json"
            temporary_active = active_path.with_suffix(".tmp")
            _write_json(temporary_active, active_manifest)
            os.replace(temporary_active, active_path)

        with sqlite3.connect(selected_db) as conn:
            ensure_ml_schema(conn)
            conn.executemany(
                """
                INSERT OR REPLACE INTO ml_model_registry (
                    model_id, training_run_id, period, model_key, model_label, model_version,
                    artifact_path, training_rows, validation_rows, mae, rmse, baseline_mae,
                    rank_ic, directional_accuracy, auc, top_quantile_return, long_short_spread,
                    composite_score, quality_score, is_champion, is_usable, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                registry_rows,
            )
            conn.execute(
                """
                UPDATE ml_training_runs SET
                    completed_at = ?, status = 'complete', data_start = ?, data_end = ?,
                    training_rows = ?, outcome_rows = ?, summary_json = ?, output_dir = ?, error = NULL
                WHERE training_run_id = ?
                """,
                (
                    completed_at, data_start, data_end, int(len(history)), int(len(outcome_frame)),
                    json.dumps(_json_value(summary), ensure_ascii=False), relative_output, training_run_id,
                ),
            )
        update({"phase": "complete", "message": "机器学习训练、验证和模型注册已完成", "percent": 100.0, "result": summary})
        return summary
    except Exception as exc:
        completed_at = dt.datetime.now().isoformat(timespec="seconds")
        with sqlite3.connect(selected_db) as conn:
            ensure_ml_schema(conn)
            conn.execute(
                "UPDATE ml_training_runs SET completed_at = ?, status = 'error', error = ? WHERE training_run_id = ?",
                (completed_at, f"{type(exc).__name__}: {exc}", training_run_id),
            )
        update({"phase": "error", "message": "机器学习训练失败", "percent": 100.0, "error": f"{type(exc).__name__}: {exc}"})
        raise


def active_ml_manifest(root: Path) -> dict | None:
    path = Path(root) / "data" / "ml_models" / "active_manifest.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def list_ml_training_runs(root: Path, db_path: Path | None = None, limit: int = 30) -> list[dict]:
    selected_db = Path(db_path or Path(root) / "data" / "quant_data.sqlite")
    if not selected_db.exists():
        return []
    with sqlite3.connect(selected_db) as conn:
        ensure_ml_schema(conn)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM ml_training_runs ORDER BY created_at DESC LIMIT ?",
            (max(1, min(int(limit), 100)),),
        ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        try:
            item["summary"] = json.loads(item.get("summary_json") or "{}")
        except Exception:
            item["summary"] = {}
        item.pop("summary_json", None)
        item.pop("config_json", None)
        output.append(item)
    return output


def ml_status_payload(root: Path, db_path: Path | None = None) -> dict:
    root = Path(root)
    config = load_ml_config(root)
    allowed_models = set(config["models"])
    allowed_periods = set(config["periods"])
    manifest = active_ml_manifest(root)
    runs = list_ml_training_runs(root, db_path, limit=30)
    periods = []
    if manifest:
        for period, data in (manifest.get("periods") or {}).items():
            if period not in allowed_periods:
                continue
            models = [
                row for key, row in (data.get("models") or {}).items()
                if key in allowed_models
            ]
            models.sort(
                key=lambda item: (
                    item.get("activation_quality_score", 0.0),
                    item.get("composite_score", -999),
                ),
                reverse=True,
            )
            periods.append(
                {
                    "period": period,
                    "period_label": PERIOD_LABELS.get(period, period),
                    "horizon_trade_days": data.get("horizon_trade_days"),
                    "dataset_rows": data.get("dataset_rows"),
                    "champion_model_key": data.get("champion_model_key"),
                    "champion_model_label": data.get("champion_model_label"),
                    "ensemble_weights": data.get("ensemble_weights", {}),
                    "models": models,
                }
            )
    latest_periods = []
    if runs:
        latest_summary = runs[0].get("summary") or {}
        for period in latest_summary.get("periods", []):
            if period.get("period") not in allowed_periods:
                continue
            latest_periods.append({
                **period,
                "models": [
                    row for row in (period.get("models") or [])
                    if row.get("model_key") in allowed_models
                ],
            })
    for run in runs:
        summary = run.get("summary") or {}
        summary["periods"] = [
            {
                **period,
                "models": [
                    row for row in (period.get("models") or [])
                    if row.get("model_key") in allowed_models
                ],
            }
            for period in (summary.get("periods") or [])
            if period.get("period") in allowed_periods
        ]
        run["summary"] = summary
    return {
        "ok": True,
        "library_available": ML_LIBRARY_AVAILABLE,
        "library_error": ML_LIBRARY_ERROR,
        "active": bool(manifest and manifest.get("periods")),
        "manifest": manifest,
        "periods": periods,
        "latest_periods": latest_periods,
        "training_runs": runs,
        "model_catalog": [{"key": key, "label": MODEL_LABELS[key]} for key in config["models"]],
        "period_catalog": [{"key": key, "label": PERIOD_LABELS[key], "horizon": PERIOD_HORIZONS[key]} for key in config["periods"]],
    }


class MLPredictor:
    def __init__(self, root: Path, db_path: Path | None = None) -> None:
        self.root = Path(root).resolve()
        self.db_path = Path(db_path or self.root / "data" / "quant_data.sqlite").resolve()
        self.manifest_path = self.root / "data" / "ml_models" / "active_manifest.json"
        self._manifest: dict | None = None
        self._manifest_mtime_ns = -1
        self._artifact_cache: dict[str, object] = {}
        self._latest_feature_cache: dict[tuple[int, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    def _reload(self) -> None:
        if not self.manifest_path.exists():
            self._manifest = None
            self._manifest_mtime_ns = -1
            return
        mtime = self.manifest_path.stat().st_mtime_ns
        if self._manifest is not None and mtime == self._manifest_mtime_ns:
            return
        self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._manifest_mtime_ns = mtime
        self._artifact_cache.clear()

    @property
    def available(self) -> bool:
        self._reload()
        return ML_LIBRARY_AVAILABLE and bool(self._manifest and self._manifest.get("periods"))

    @property
    def training_run_id(self) -> str:
        self._reload()
        return str((self._manifest or {}).get("training_run_id") or "")

    def _load_artifact(self, relative_path: str):
        if relative_path not in self._artifact_cache:
            _ensure_ml_imports()
            path = (self.root / relative_path).resolve()
            path.relative_to(self.root)
            self._artifact_cache[relative_path] = joblib.load(path)
        return self._artifact_cache[relative_path]

    def _latest_features(self, history: pd.DataFrame, asset_type: str) -> pd.DataFrame:
        cache_key = (id(history), str(asset_type))
        cached = self._latest_feature_cache.get(cache_key)
        if cached is not None and cached[0] is history:
            return cached[1]
        features = technical_feature_frame(history, asset_type)
        latest = features.dropna(subset=["trade_date"]).tail(1) if not features.empty else pd.DataFrame()
        self._latest_feature_cache[cache_key] = (history, latest)
        return latest

    def _calibrate(self, prediction: dict, signal, period: str) -> dict:
        self._reload()
        calibrator_meta = (self._manifest or {}).get("outcome_calibrator")
        if not calibrator_meta or not signal:
            return prediction
        try:
            loaded = self._load_artifact(calibrator_meta["artifact_path"])
            artifact = loaded["artifact"]
            entry = _safe_float(getattr(signal, "entry_price", np.nan))
            stop = _safe_float(getattr(signal, "stop_loss", np.nan))
            target = _safe_float(getattr(signal, "predicted_sell_price", np.nan))
            risk = (entry - stop) / entry if entry > 0 and 0 < stop < entry else 0.03
            reward = (target - entry) / entry if entry > 0 and target > entry else 0.0
            row = pd.DataFrame(
                [
                    {
                        "base_score": _safe_float(getattr(signal, "base_score", 0), _safe_float(getattr(signal, "score", 0), 0)),
                        "algorithm_score": _safe_float(getattr(signal, "score", 0), 0),
                        "risk_pct": risk,
                        "target_pct": reward,
                        "reward_risk": reward / risk if risk > 0 else 0.0,
                        "max_position_pct": _safe_float(getattr(signal, "max_position_pct", 0), 0),
                        "period": period,
                        "asset_type": str(getattr(signal, "asset_type", "stock")),
                        "strategy_name": str(getattr(signal, "strategy_name", "unknown")),
                    }
                ]
            )
            columns = artifact["numerical_columns"] + artifact["categorical_columns"]
            metrics = (calibrator_meta.get("metrics") or {})
            return_usable = bool(metrics.get("return_usable"))
            probability_usable = bool(metrics.get("probability_usable"))
            calibration_quality = _safe_float(metrics.get("quality_score"), 0.5)
            blend = float(np.clip(0.15 + calibration_quality * 0.25, 0.15, 0.40))
            calibrated_components = []
            if return_usable:
                calibrated_return = float(artifact["regressor"].predict(row[columns])[0])
                existing_weight = 1.0 - blend if prediction.get("return_signal_available") else 0.0
                prediction["expected_return_pct"] = (
                    existing_weight * prediction["expected_return_pct"] + blend * calibrated_return
                ) / max(existing_weight + blend, 1e-9)
                prediction["return_signal_available"] = True
                calibrated_components.append("收益")
            if probability_usable:
                raw_meta_probability = float(_positive_probability(artifact["classifier"], row[columns])[0])
                probability_calibrator = artifact.get("probability_calibrator")
                calibrated_probability = float(
                    probability_calibrator.predict([raw_meta_probability])[0]
                    if probability_calibrator is not None else raw_meta_probability
                )
                existing_weight = 1.0 - blend if prediction.get("probability_signal_available") else 0.0
                prediction["win_probability"] = (
                    existing_weight * prediction["win_probability"] + blend * calibrated_probability
                ) / max(existing_weight + blend, 1e-9)
                prediction["probability_signal_available"] = True
                prediction["meta_label_available"] = True
                prediction["meta_trade_probability"] = float(np.clip(calibrated_probability, 0.0, 1.0))
                prediction["probability_calibration_sample_count"] = int(metrics.get("sample_count") or 0)
                calibrated_components.append("胜率")
            prediction["calibrated"] = bool(calibrated_components)
            prediction["calibrated_components"] = calibrated_components
            prediction["calibration_weight"] = blend if calibrated_components else 0.0
        except Exception as exc:
            prediction["calibration_error"] = f"{type(exc).__name__}: {exc}"
        return prediction

    def predict(
        self,
        history: pd.DataFrame,
        period: str,
        asset_type: str,
        signal=None,
        model_key: str = "ensemble",
    ) -> dict:
        self._reload()
        if not self.available:
            return {"available": False, "reason": "尚未训练可用机器学习模型"}
        period_meta = ((self._manifest or {}).get("periods") or {}).get(period)
        if not period_meta:
            return {"available": False, "reason": f"尚未训练{PERIOD_LABELS.get(period, period)}模型"}
        latest = self._latest_features(history, asset_type)
        if latest.empty:
            return {"available": False, "reason": "历史行情不足，无法生成机器学习特征"}
        if latest[FEATURE_COLUMNS].notna().sum(axis=1).iloc[0] < max(12, len(FEATURE_COLUMNS) // 2):
            return {"available": False, "reason": "有效机器学习特征不足"}
        models = period_meta.get("models") or {}
        requested = str(model_key or "ensemble")
        if requested == "champion":
            requested = str(period_meta.get("champion_model_key") or "ensemble")
        if requested != "ensemble" and requested not in models:
            requested = "ensemble"
        if requested != "ensemble" and not bool((models.get(requested) or {}).get("is_usable")):
            return {"available": False, "reason": f"{MODEL_LABELS.get(requested, requested)}未通过时间序列质量门槛"}
        if requested == "ensemble":
            return_weights = {
                key: float(weight)
                for key, weight in (period_meta.get("ensemble_return_weights") or {}).items()
                if key in models and bool(models[key].get("return_usable")) and float(weight) > 0
            }
            probability_weights = {
                key: float(weight)
                for key, weight in (period_meta.get("ensemble_probability_weights") or {}).items()
                if key in models and bool(models[key].get("probability_usable")) and float(weight) > 0
            }
        else:
            meta = models[requested]
            return_weights = {requested: 1.0} if bool(meta.get("return_usable")) else {}
            probability_weights = {requested: 1.0} if bool(meta.get("probability_usable")) else {}
        if not return_weights and not probability_weights:
            return {"available": False, "reason": "模型清单为空"}
        if return_weights:
            total = sum(return_weights.values())
            return_weights = {key: weight / total for key, weight in return_weights.items()}
        if probability_weights:
            total = sum(probability_weights.values())
            probability_weights = {key: weight / total for key, weight in probability_weights.items()}
        selected_keys = list(dict.fromkeys([*return_weights.keys(), *probability_weights.keys()]))
        return_predictions = []
        probability_predictions = []
        model_details = []
        loaded_predictions: dict[str, tuple[float, float]] = {}
        used_feature_versions: set[str] = set()
        for key in selected_keys:
            meta = models[key]
            artifact = self._load_artifact(meta["artifact_path"])
            artifact_feature_version = str(
                artifact.get("feature_version")
                or meta.get("feature_version")
                or (self._manifest or {}).get("feature_version")
                or FEATURE_VERSION
            )
            used_feature_versions.add(artifact_feature_version)
            x = latest[artifact.get("feature_columns", FEATURE_COLUMNS)]
            predicted_return = float(artifact["regressor"].predict(x)[0])
            probability = float(_positive_probability(artifact["classifier"], x)[0])
            loaded_predictions[key] = (predicted_return, probability)
            if key in return_weights:
                return_predictions.append((predicted_return, return_weights[key]))
            if key in probability_weights:
                probability_predictions.append((probability, probability_weights[key]))
            model_details.append(
                {
                    "model_key": key,
                    "model_label": meta.get("model_label", MODEL_LABELS.get(key, key)),
                    "return_weight": return_weights.get(key, 0.0),
                    "probability_weight": probability_weights.get(key, 0.0),
                    "expected_return_pct": predicted_return,
                    "win_probability": probability,
                    "return_usable": bool(meta.get("return_usable")),
                    "probability_usable": bool(meta.get("probability_usable")),
                    "quality_score": _safe_float(meta.get("activation_quality_score"), 0.0),
                    "feature_version": artifact_feature_version,
                }
            )
        return_signal_available = bool(return_predictions)
        probability_signal_available = bool(probability_predictions)
        expected_return = float(sum(value * weight for value, weight in return_predictions)) if return_predictions else 0.0
        win_probability = float(sum(value * weight for value, weight in probability_predictions)) if probability_predictions else 0.5
        component_qualities = []
        if return_weights:
            component_qualities.append(sum(
                _safe_float(models[key].get("return_quality_score"), 0.0) * weight
                for key, weight in return_weights.items()
            ))
        if probability_weights:
            component_qualities.append(sum(
                _safe_float(models[key].get("probability_quality_score"), 0.0) * weight
                for key, weight in probability_weights.items()
            ))
        quality = float(np.mean(component_qualities)) if component_qualities else 0.0
        if len(return_predictions) > 1:
            return_values = np.array([value for value, _ in return_predictions], dtype=float)
            return_weight_values = np.array([weight for _, weight in return_predictions], dtype=float)
            uncertainty = float(np.sqrt(np.average((return_values - expected_return) ** 2, weights=return_weight_values)))
        else:
            uncertainty = float(sum(
                _safe_float(models[key].get("rmse"), 0.0) * weight
                for key, weight in (return_weights or probability_weights).items()
            ))
        risk_artifact = self._load_artifact(period_meta["risk_artifact_path"])
        used_feature_versions.add(str(
            risk_artifact.get("feature_version")
            or (self._manifest or {}).get("feature_version")
            or FEATURE_VERSION
        ))
        risk_x = latest[risk_artifact.get("feature_columns", FEATURE_COLUMNS)]
        expected_upside = float(risk_artifact["upside_model"].predict(risk_x)[0])
        expected_drawdown = float(risk_artifact["drawdown_model"].predict(risk_x)[0])
        confidence = float(
            np.clip(
                0.35 * win_probability
                + 0.30 * quality
                + 0.20 * (1.0 / (1.0 + max(0.0, uncertainty) / 5.0))
                + 0.15 * np.clip((expected_return + 2.0) / 8.0, 0.0, 1.0),
                0.0,
                1.0,
            )
        )
        prediction = {
            "available": True,
            "training_run_id": self.training_run_id,
            "model_key": requested,
            "model_label": "验证加权集成" if requested == "ensemble" else MODEL_LABELS.get(requested, requested),
            "model_version": str((self._manifest or {}).get("model_version") or MODEL_VERSION),
            "feature_version": "+".join(sorted(used_feature_versions)) if used_feature_versions else FEATURE_VERSION,
            "feature_date": pd.Timestamp(latest["trade_date"].iloc[0]).date().isoformat(),
            "expected_return_pct": float(np.clip(expected_return, -50, 100)),
            "win_probability": float(np.clip(win_probability, 0, 1)),
            "return_signal_available": return_signal_available,
            "probability_signal_available": probability_signal_available,
            "expected_upside_pct": float(np.clip(expected_upside, -20, 120)),
            "expected_drawdown_pct": float(np.clip(expected_drawdown, -80, 20)),
            "uncertainty_pct": float(np.clip(uncertainty, 0, 100)),
            "quality_score": float(np.clip(quality, 0, 1)),
            "confidence": confidence,
            "models": model_details,
            "features": {column: _json_value(latest[column].iloc[0]) for column in FEATURE_COLUMNS},
            "calibrated": False,
        }
        return self._calibrate(prediction, signal, period)
