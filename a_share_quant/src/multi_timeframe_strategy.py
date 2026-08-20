from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.incremental_update import read_json, write_json


ALGORITHM_KEY = "multi_timeframe_rotation"
ENGINE_VERSION = "multi_timeframe_rotation_v5"

STOCK_STRATEGIES = {
    "daily": "mtf_stock_daily_setup",
    "weekly": "mtf_stock_weekly_rank",
    "monthly": "mtf_stock_monthly_core",
}
ETF_STRATEGIES = {
    "daily": "mtf_etf_daily_execution",
    "weekly": "mtf_etf_weekly_rotation",
    "monthly": "mtf_etf_monthly_allocation",
}

DEFAULT_CONFIG = {
    "stock": {
        "minimum_price": 5.0,
        "minimum_average_amount": 100_000_000.0,
        "monthly_pool_size": 50,
        "daily_target_size": 15,
        "weekly_target_size": 15,
        "weekly_keep_rank": 30,
        "weekly_exit_rank": 40,
        "minimum_total_position": 0.10,
        "maximum_position": 0.10,
        "maximum_industry_weight": 0.25,
        "stop_loss_pct": 0.07,
        "stop_loss_pct_by_period": {"daily": 0.05, "weekly": 0.07, "monthly": 0.07},
        "profit_target_pct": {"daily": 0.03, "weekly": 0.05, "monthly": 0.03},
        "minimum_composite_score": {"daily": 69.5, "weekly": 69.5, "monthly": 70.0},
        "entry_filters": {
            "daily": {
                "min_ret60": 0.05,
                "max_ret60": 0.45,
                "min_ret120": 0.10,
                "max_ret120": 0.60,
                "max_ret5": 0.01,
                "min_r2_60": 0.50,
            },
            "weekly": {
                "min_ret60": 0.05,
                "max_ret60": 0.45,
                "min_ret120": 0.10,
                "max_ret120": 0.60,
            },
            "monthly": {
                "min_ret60": 0.05,
                "max_ret60": 0.45,
                "min_ret120": 0.10,
                "max_ret120": 0.60,
            },
        },
        "minimum_hold_days": 8,
        "trailing_atr_multiple": 3.0,
        "daily_pullback_return_min": -0.05,
        "daily_pullback_return_max": 0.03,
        "daily_max_ma20_atr": 2.0,
        "breakout_volume_ratio_min": 1.2,
        "breakout_volume_ratio_max": 2.5,
        "factor_weights": {
            "quality": 0.30,
            "momentum": 0.35,
            "low_risk": 0.20,
            "value": 0.15,
        },
    },
    "etf": {
        "offensive_pool": [
            "510300", "510500", "159915", "510880", "513100", "513500", "159920",
        ],
        "defensive_pool": ["518880", "511010", "511880"],
        "cash_code": "511880",
        "maximum_assets": 2,
        "maximum_position": 0.60,
        "maximum_correlation": 0.85,
        "premium_buy_limit_pct": 1.5,
        "premium_exit_limit_pct": 3.0,
        "weekly_keep_rank": 4,
        "weekly_exit_rank": 5,
        "minimum_hold_days": 10,
        "replacement_score_gap": 0.15,
        "trailing_stop_pct": 0.08,
        "portfolio_reduce_drawdown_pct": 0.06,
        "portfolio_cash_drawdown_pct": 0.10,
        "cooldown_days": 10,
        "profit_target_pct": {"daily": 0.02, "weekly": 0.02},
        "cash_signal_periods": ["monthly"],
        "entry_filters": {
            "daily": {
                "min_ret120": 0.0,
                "max_ret5": 0.01,
                "max_ma20_atr": 1.5,
                "max_volatility60": 0.012,
                "min_composite_score": 55.0,
            },
            "weekly": {"min_ret120": 0.10, "max_ret5": 0.01, "max_ma20_atr": 1.0},
            "monthly": {"min_ret20": 0.0, "max_ma20_atr": 2.0, "max_volatility60": 0.012},
        },
    },
}


def merged_config(raw: dict | None) -> dict:
    def merge(base: dict, override: dict) -> dict:
        result = dict(base)
        for key, value in (override or {}).items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = merge(result[key], value)
            else:
                result[key] = value
        return result

    return merge(DEFAULT_CONFIG, raw if isinstance(raw, dict) else {})


def normalize_code(value: str) -> str:
    digits = "".join(character for character in str(value) if character.isdigit())[:6]
    return digits.zfill(6) if digits else ""


def _number(value, default: float = np.nan) -> float:
    try:
        if value is None:
            return float(default)
        if isinstance(value, str):
            value = value.replace(",", "").replace("%", "").strip()
        result = float(value)
        return result if np.isfinite(result) else float(default)
    except Exception:
        return float(default)


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _return(close: pd.Series, days: int, skip: int = 0) -> float:
    required = days + skip + 1
    if len(close) < required:
        return np.nan
    end = close.iloc[-1 - skip]
    start = close.iloc[-1 - skip - days]
    if not np.isfinite(end) or not np.isfinite(start) or start <= 0:
        return np.nan
    return float(end / start - 1.0)


def _trend(close: pd.Series, window: int) -> tuple[float, float]:
    values = close.tail(window).dropna().to_numpy(dtype=float)
    if len(values) < window or np.any(values <= 0):
        return np.nan, np.nan
    y = np.log(values)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    residual = float(np.square(y - fitted).sum())
    total = float(np.square(y - y.mean()).sum())
    r2 = 1.0 - residual / total if total > 0 else 0.0
    return float(slope), float(np.clip(r2, 0.0, 1.0))


def _strong_pullback_metrics(
    close: pd.Series,
    open_price: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    ma20: float,
    atr14: float,
) -> dict:
    """识别“突破后首次有序回踩，再启动确认”的截点特征。

    所有计算只使用当前截点及以前的数据。这里不直接决定是否交易，只把
    突破年龄、回踩幅度、量能收缩和再启动状态交给单吊裁决器统一判断。
    """
    empty = {
        "strong_pullback_available": False,
        "breakout_age": np.nan,
        "breakout_level": np.nan,
        "breakout_volume_ratio": np.nan,
        "breakout_peak_gain": np.nan,
        "pullback_days": np.nan,
        "pullback_retracement": np.nan,
        "pullback_volume_ratio": np.nan,
        "pullback_low": np.nan,
        "pullback_support_ok": False,
        "restart_confirmed": False,
        "restart_volume_ratio": np.nan,
        "restart_body_pct": np.nan,
    }
    if len(close) < 80:
        return empty

    current_index = len(close) - 1
    latest = float(close.iloc[-1])
    latest_open = _number(open_price.iloc[-1], latest)
    latest_high = _number(high.iloc[-1], latest)
    previous_high = _number(high.iloc[-2], latest)
    previous_close = _number(close.iloc[-2], latest)
    current_volume = _number(volume.iloc[-1])
    if not np.isfinite(latest) or latest <= 0:
        return empty

    # 最近一次符合条件的突破优先；至少留一天形成回踩，最多追溯18天。
    # 12天以内在震荡市会漏掉大量“先横盘、后再启动”的有效首回。
    for breakout_index in range(current_index - 2, max(60, current_index - 19), -1):
        prior_high = _number(high.iloc[breakout_index - 60:breakout_index].max())
        breakout_close = _number(close.iloc[breakout_index])
        breakout_volume = _number(volume.iloc[breakout_index])
        prior_volume = _number(volume.iloc[max(0, breakout_index - 20):breakout_index].mean())
        if not np.isfinite(prior_high) or prior_high <= 0 or breakout_close < prior_high * 1.001:
            continue
        breakout_volume_ratio = (
            breakout_volume / prior_volume
            if np.isfinite(breakout_volume) and np.isfinite(prior_volume) and prior_volume > 0
            else np.nan
        )
        if np.isfinite(breakout_volume_ratio) and breakout_volume_ratio < 1.02:
            continue

        pre_trigger_high = high.iloc[breakout_index:current_index]
        if pre_trigger_high.empty:
            continue
        peak_position = breakout_index + int(np.nanargmax(pre_trigger_high.to_numpy(dtype=float)))
        pullback_start = peak_position + 1
        if pullback_start >= current_index:
            continue
        pullback_low_series = low.iloc[pullback_start:current_index]
        if pullback_low_series.empty:
            continue
        peak = _number(high.iloc[peak_position])
        pullback_low = _number(pullback_low_series.min())
        swing_low = _number(low.iloc[max(0, breakout_index - 20):breakout_index].min())
        leg = peak - swing_low
        if not np.isfinite(peak) or not np.isfinite(pullback_low) or leg <= max(1e-12, atr14 * 0.20):
            continue
        retracement = (peak - pullback_low) / leg
        pullback_volume = _number(volume.iloc[pullback_start:current_index].mean())
        base_volume = _number(volume.iloc[max(0, breakout_index - 20):breakout_index].mean())
        pullback_volume_ratio = (
            pullback_volume / base_volume
            if np.isfinite(pullback_volume) and np.isfinite(base_volume) and base_volume > 0
            else np.nan
        )
        restart_volume_ratio = (
            current_volume / pullback_volume
            if np.isfinite(current_volume) and np.isfinite(pullback_volume) and pullback_volume > 0
            else np.nan
        )
        # 首回允许小幅回到突破平台下方，但必须重新站回关键支撑。
        support_floor = max(prior_high * 0.96, ma20 * 0.96 if np.isfinite(ma20) else 0.0)
        support_ok = pullback_low >= support_floor and latest >= max(prior_high * 0.98, ma20 if np.isfinite(ma20) else 0.0)
        restart_confirmed = bool(
            latest > previous_close
            and latest >= prior_high * 0.98
            and latest > latest_open
            and latest_high >= latest
            and support_ok
        )
        return {
            "strong_pullback_available": True,
            "breakout_age": int(current_index - breakout_index),
            "breakout_level": float(prior_high),
            "breakout_volume_ratio": float(breakout_volume_ratio) if np.isfinite(breakout_volume_ratio) else np.nan,
            "breakout_peak_gain": float(peak / prior_high - 1.0),
            "pullback_days": int(current_index - peak_position - 1),
            "pullback_retracement": float(retracement),
            "pullback_volume_ratio": float(pullback_volume_ratio) if np.isfinite(pullback_volume_ratio) else np.nan,
            "pullback_low": float(pullback_low),
            "pullback_support_ok": bool(support_ok),
            "restart_confirmed": restart_confirmed,
            "restart_volume_ratio": float(restart_volume_ratio) if np.isfinite(restart_volume_ratio) else np.nan,
            "restart_body_pct": float(latest / latest_open - 1.0) if latest_open > 0 else np.nan,
        }

    return empty


def technical_snapshot(history: pd.DataFrame, *, include_strong_pullback: bool = True) -> dict | None:
    if history is None or history.empty:
        return None
    frame = history.copy().sort_values("trade_date") if "trade_date" in history.columns else history.copy()
    close = _series(frame, "close").dropna()
    if len(close) < 125:
        return None
    current = _number(close.iloc[-1])
    if not np.isfinite(current) or current <= 0:
        return None

    open_price = _series(frame, "open").reindex(close.index).fillna(close)
    high = _series(frame, "high").reindex(close.index).fillna(close)
    low = _series(frame, "low").reindex(close.index).fillna(close)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low).abs(), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = _number(true_range.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1], current * 0.03)
    returns = close.pct_change()
    rolling_volatility = returns.rolling(60).std(ddof=0)
    current_volatility = _number(rolling_volatility.iloc[-1])
    volatility_history = rolling_volatility.tail(250).dropna()
    volatility_percentile = (
        float((volatility_history <= current_volatility).mean())
        if np.isfinite(current_volatility) and not volatility_history.empty
        else np.nan
    )
    slope25, r2_25 = _trend(close, 25)
    slope60, r2_60 = _trend(close, 60)
    slope120, r2_120 = _trend(close, 120)
    volume = _series(frame, "volume").reindex(close.index)
    amount = _series(frame, "amount").reindex(close.index)
    volume_ma20 = _number(volume.tail(20).mean())
    amount_ma20 = _number(amount.tail(20).mean())
    volume_ratio = _number(volume.iloc[-1] / volume_ma20) if np.isfinite(volume_ma20) and volume_ma20 > 0 else np.nan
    prior_high20 = _number(high.iloc[-21:-1].max()) if len(high) >= 21 else np.nan
    ma20 = _number(close.tail(20).mean())
    ma60 = _number(close.tail(60).mean())
    ma60_series = close.rolling(60).mean()
    ma100 = _number(close.tail(100).mean())
    ma120 = _number(close.tail(120).mean())
    ma200 = _number(close.tail(200).mean()) if len(close) >= 200 else np.nan
    peak120 = _number(close.tail(120).max())
    drawdown120 = current / peak120 - 1.0 if np.isfinite(peak120) and peak120 > 0 else np.nan
    trade_date = frame.iloc[-1].get("trade_date", "")
    if hasattr(trade_date, "isoformat"):
        trade_date = trade_date.isoformat()

    strong_pullback = _strong_pullback_metrics(
        close,
        open_price,
        high,
        low,
        volume,
        ma20,
        atr14,
    ) if include_strong_pullback else {
        "strong_pullback_available": False,
        "breakout_age": np.nan,
        "breakout_level": np.nan,
        "breakout_volume_ratio": np.nan,
        "breakout_peak_gain": np.nan,
        "pullback_days": np.nan,
        "pullback_retracement": np.nan,
        "pullback_volume_ratio": np.nan,
        "pullback_low": np.nan,
        "pullback_support_ok": False,
        "restart_confirmed": False,
        "restart_volume_ratio": np.nan,
        "restart_body_pct": np.nan,
    }

    return {
        "close": current,
        "ma20": ma20,
        "ma60": ma60,
        "ma100": ma100,
        "ma120": ma120,
        "ma200": ma200,
        "ret1": _return(close, 1),
        "ret5": _return(close, 5),
        "ret20": _return(close, 20),
        "ret60": _return(close, 60),
        "ret120": _return(close, 120),
        "ret250": _return(close, 250),
        "ret20_skip5": _return(close, 20, 5),
        "ret60_skip5": _return(close, 60, 5),
        "ret120_skip5": _return(close, 120, 5),
        "slope25": slope25,
        "slope60": slope60,
        "slope120": slope120,
        "r2_25": r2_25,
        "r2_60": r2_60,
        "r2_120": r2_120,
        "trend25": slope25 * r2_25 if np.isfinite(slope25) and np.isfinite(r2_25) else np.nan,
        "trend60": slope60 * r2_60 if np.isfinite(slope60) and np.isfinite(r2_60) else np.nan,
        "trend120": slope120 * r2_120 if np.isfinite(slope120) and np.isfinite(r2_120) else np.nan,
        "volatility20": _number(returns.tail(20).std(ddof=0)),
        "volatility60": current_volatility,
        "volatility_percentile": volatility_percentile,
        "drawdown120": drawdown120,
        "atr14": atr14,
        "ma20_atr": (current - ma20) / atr14 if np.isfinite(ma20) and atr14 > 0 else np.nan,
        "prior_high20": prior_high20,
        "breakout20": bool(np.isfinite(prior_high20) and current > prior_high20),
        "touch_ma20": bool(np.isfinite(ma20) and _number(low.tail(3).min()) <= ma20 * 1.015),
        "below_ma60_two_days": bool(
            len(close) >= 61
            and (close.tail(2).to_numpy(dtype=float) < ma60_series.tail(2).to_numpy(dtype=float)).all()
        ),
        "volume_ratio20": volume_ratio,
        "average_amount20": amount_ma20,
        "daily_volume": _number(volume.iloc[-1]) if not volume.empty else np.nan,
        "daily_amount": _number(amount.iloc[-1]) if not amount.empty else np.nan,
        "turnover_rate": _number(frame.iloc[-1].get("turnover_rate")),
        "trade_date": str(trade_date),
        "returns60": returns.tail(60).reset_index(drop=True),
        **strong_pullback,
    }


def _percentile(series: pd.Series, higher_is_better: bool = True, neutral: float = 50.0) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.notna()
    result = pd.Series(float(neutral), index=series.index, dtype=float)
    if valid.sum() == 1:
        result.loc[valid] = neutral
    elif valid.sum() > 1:
        result.loc[valid] = numeric.loc[valid].rank(method="average", pct=True, ascending=higher_is_better) * 100
    return result


def _industry_blended_percentile(frame: pd.DataFrame, column: str, higher_is_better: bool = True) -> pd.Series:
    global_rank = _percentile(frame[column], higher_is_better)
    if "industry" not in frame.columns:
        return global_rank
    industry_rank = pd.Series(50.0, index=frame.index, dtype=float)
    for _, indexes in frame.groupby(frame["industry"].fillna("未分类")).groups.items():
        index = list(indexes)
        if len(index) >= 5:
            industry_rank.loc[index] = _percentile(frame.loc[index, column], higher_is_better)
        else:
            industry_rank.loc[index] = global_rank.loc[index]
    return global_rank * 0.5 + industry_rank * 0.5


def _factor_average(frame: pd.DataFrame, definitions: Iterable[tuple[str, bool, float]]) -> pd.Series:
    total = pd.Series(0.0, index=frame.index)
    used_weight = pd.Series(0.0, index=frame.index)
    for column, higher_is_better, weight in definitions:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        available = values.notna()
        if not available.any():
            continue
        ranked = _industry_blended_percentile(frame, column, higher_is_better)
        total.loc[available] += ranked.loc[available] * weight
        used_weight.loc[available] += weight
    return (total / used_weight.replace(0, np.nan)).fillna(50.0)


def rank_stock_records(records: list[dict], config: dict | None = None) -> pd.DataFrame:
    cfg = merged_config(config)["stock"]
    rows = []
    for record in records:
        metrics = record.get("metrics") or technical_snapshot(
            record.get("history"),
            include_strong_pullback=bool(record.get("include_strong_pullback", True)),
        )
        if not metrics:
            continue
        row = {key: value for key, value in record.items() if key not in {"history", "metrics"}}
        row.update(metrics)
        row["symbol"] = str(record.get("symbol") or "")
        row["name"] = str(record.get("name") or row["symbol"])
        row["industry"] = str(record.get("industry") or "未分类")
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    frame["quality_score"] = _factor_average(frame, [
        ("roe", True, 0.35),
        ("operating_cashflow_per_share", True, 0.20),
        ("gross_margin", True, 0.15),
        ("revenue_growth", True, 0.15),
        ("profit_growth", True, 0.15),
    ])
    frame["fundamental_available"] = frame[
        [column for column in ["roe", "operating_cashflow_per_share", "gross_margin", "revenue_growth", "profit_growth"] if column in frame.columns]
    ].notna().any(axis=1) if any(column in frame.columns for column in ["roe", "operating_cashflow_per_share", "gross_margin", "revenue_growth", "profit_growth"]) else False
    frame["value_score"] = _factor_average(frame, [
        ("pe_ttm", False, 0.60),
        ("pb", False, 0.40),
    ])
    positive_valuation = pd.Series(False, index=frame.index)
    for column in ["pe_ttm", "pb"]:
        if column in frame.columns:
            positive_valuation |= pd.to_numeric(frame[column], errors="coerce") > 0
    frame.loc[~positive_valuation, "value_score"] = 50.0

    frame["momentum_raw"] = (
        frame["ret20_skip5"] * 0.25
        + frame["ret60_skip5"] * 0.45
        + frame["ret120_skip5"] * 0.30
    )
    frame["trend_quality_raw"] = (
        frame["trend25"] * 0.25 + frame["trend60"] * 0.45 + frame["trend120"] * 0.30
    )
    frame["momentum_score"] = (
        _industry_blended_percentile(frame, "momentum_raw", True) * 0.75
        + _industry_blended_percentile(frame, "trend_quality_raw", True) * 0.25
    )
    frame["low_risk_score"] = (
        _industry_blended_percentile(frame, "volatility20", False) * 0.40
        + _industry_blended_percentile(frame, "volatility60", False) * 0.30
        + _industry_blended_percentile(frame, "drawdown120", True) * 0.30
    )
    weights = cfg.get("factor_weights", {})
    frame["composite_score"] = (
        frame["quality_score"] * float(weights.get("quality", 0.30))
        + frame["momentum_score"] * float(weights.get("momentum", 0.35))
        + frame["low_risk_score"] * float(weights.get("low_risk", 0.20))
        + frame["value_score"] * float(weights.get("value", 0.15))
    )
    frame["liquid"] = (
        (frame["close"] >= float(cfg.get("minimum_price", 5.0)))
        & (
            frame["average_amount20"].isna()
            | (frame["average_amount20"] >= float(cfg.get("minimum_average_amount", 100_000_000.0)))
        )
    )
    frame["trend_qualified"] = (
        frame["liquid"]
        & (frame["close"] > frame["ma120"])
        & (frame["ret60"] > 0)
        & (frame["slope60"] > 0)
    )
    frame["limit_blocked"] = frame.apply(
        lambda row: row["ret1"] >= (0.19 if normalize_code(row["symbol"]).startswith(("300", "301", "688", "689")) else 0.095),
        axis=1,
    )
    frame = frame.sort_values(["composite_score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame


def stock_entry_mask(frame: pd.DataFrame, period: str, stock_config: dict | None = None) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    config = stock_config if isinstance(stock_config, dict) else {}
    filters = dict((config.get("entry_filters") or {}).get(period) or {})
    mask = pd.Series(True, index=frame.index, dtype=bool)
    bounds = (
        ("ret5", "min_ret5", "max_ret5"),
        ("ret60", "min_ret60", "max_ret60"),
        ("ret120", "min_ret120", "max_ret120"),
        ("r2_60", "min_r2_60", "max_r2_60"),
    )
    for column, minimum_key, maximum_key in bounds:
        if minimum_key not in filters and maximum_key not in filters:
            continue
        values = pd.to_numeric(frame.get(column), errors="coerce")
        if minimum_key in filters:
            mask &= values >= float(filters[minimum_key])
        if maximum_key in filters:
            mask &= values <= float(filters[maximum_key])
    return mask.fillna(False)


def rank_etf_records(records: list[dict], config: dict | None = None) -> pd.DataFrame:
    cfg = merged_config(config)["etf"]
    rows = []
    for record in records:
        metrics = record.get("metrics") or technical_snapshot(record.get("history"))
        if not metrics:
            continue
        row = {key: value for key, value in record.items() if key not in {"history", "metrics"}}
        row.update(metrics)
        row["symbol"] = str(record.get("symbol") or "")
        row["name"] = str(record.get("name") or row["symbol"])
        row["is_defensive"] = bool(record.get("is_defensive"))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["low_volatility_score"] = _percentile(frame["volatility60"], False)
    frame["monthly_score"] = (
        _percentile(frame["ret120"], True) * 0.40
        + _percentile(frame["ret250"], True) * 0.30
        + _percentile(frame["trend120"], True) * 0.20
        + frame["low_volatility_score"] * 0.10
    )
    frame["weekly_score"] = (
        _percentile(frame["trend25"], True) * 0.35
        + _percentile(frame["trend60"], True) * 0.35
        + _percentile(frame["trend120"], True) * 0.20
        + frame["low_volatility_score"] * 0.10
    )
    frame["composite_score"] = frame["monthly_score"] * 0.40 + frame["weekly_score"] * 0.60
    frame["monthly_qualified"] = (
        frame["ma200"].notna()
        & (frame["close"] > frame["ma200"])
        & (frame["ret120"] > 0)
        & (frame["slope120"] > 0)
    )
    frame["weekly_qualified"] = (
        (frame["close"] > frame["ma100"])
        & (frame["ret60"] > 0)
        & (frame["slope25"] > 0)
        & (frame["volatility_percentile"].isna() | (frame["volatility_percentile"] < 0.90))
    )
    daily_filter = dict((cfg.get("entry_filters") or {}).get("daily") or {})
    weekly_filter = dict((cfg.get("entry_filters") or {}).get("weekly") or {})
    monthly_filter = dict((cfg.get("entry_filters") or {}).get("monthly") or {})
    frame["daily_entry_qualified"] = (
        frame["weekly_qualified"]
        & (frame["ret120"] > float(daily_filter.get("min_ret120", 0.0)))
        & (frame["ret5"] <= float(daily_filter.get("max_ret5", 0.01)))
        & (frame["ma20_atr"] <= float(daily_filter.get("max_ma20_atr", 1.5)))
    )
    frame["weekly_entry_qualified"] = (
        frame["weekly_qualified"]
        & (frame["ret120"] >= float(weekly_filter.get("min_ret120", 0.10)))
        & (frame["ret5"] <= float(weekly_filter.get("max_ret5", 0.01)))
        & (frame["ma20_atr"] <= float(weekly_filter.get("max_ma20_atr", 1.0)))
    )
    frame["monthly_entry_qualified"] = (
        frame["monthly_qualified"]
        & (frame["ret20"] > float(monthly_filter.get("min_ret20", 0.0)))
        & (frame["ma20_atr"] <= float(monthly_filter.get("max_ma20_atr", 2.0)))
        & (frame["volatility60"] <= float(monthly_filter.get("max_volatility60", 0.012)))
    )
    frame["premium_buy_allowed"] = (
        frame["premium_pct"].isna()
        | (frame["premium_pct"] <= float(cfg.get("premium_buy_limit_pct", 1.5)))
    )
    frame = frame.sort_values(["composite_score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame


def correlation(left: pd.Series, right: pd.Series) -> float | None:
    aligned = pd.concat([left, right], axis=1).dropna().tail(60)
    if len(aligned) < 20:
        return None
    value = _number(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
    return float(value) if np.isfinite(value) else None


def select_etfs(
    frame: pd.DataFrame,
    period: str,
    config: dict | None = None,
    held_symbols: set[str] | None = None,
    holding_states: dict[str, dict] | None = None,
    force_defensive: bool = False,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    cfg = merged_config(config)["etf"]
    preferred_columns = {
        "daily": "daily_entry_qualified",
        "weekly": "weekly_entry_qualified",
        "monthly": "monthly_entry_qualified",
    }
    preferred_column = preferred_columns.get(period, "weekly_entry_qualified")
    fallback_column = "monthly_qualified" if period == "monthly" else "weekly_qualified"
    qualified_column = preferred_column if preferred_column in frame.columns else fallback_column
    held_codes = {normalize_code(symbol) for symbol in (held_symbols or set())}
    normalized_states = {
        normalize_code(symbol): dict(state or {})
        for symbol, state in (holding_states or {}).items()
        if normalize_code(symbol)
    }
    normalized_symbols = frame["symbol"].map(normalize_code)
    premium_allowed = (
        frame["premium_buy_allowed"].fillna(True).astype(bool)
        if "premium_buy_allowed" in frame.columns
        else pd.Series(True, index=frame.index)
    )

    def eligible_pool(defensive: bool) -> pd.DataFrame:
        asset_filter = frame["is_defensive"] if defensive else ~frame["is_defensive"]
        buy_or_hold = premium_allowed | normalized_symbols.isin(held_codes)
        return frame[asset_filter & frame[qualified_column].fillna(False).astype(bool) & buy_or_hold].copy()

    candidates = eligible_pool(True) if force_defensive else eligible_pool(False)
    if candidates.empty and not force_defensive:
        candidates = eligible_pool(True)
    if candidates.empty:
        cash_code = normalize_code(cfg.get("cash_code", "511880"))
        candidates = frame[normalized_symbols == cash_code].copy()
    if candidates.empty:
        return candidates

    candidates = candidates.sort_values(["rank", "symbol"], ascending=[True, True])
    selected_indexes: list[int] = []
    keep_rank = int(cfg.get("weekly_keep_rank", 4))
    exit_rank = int(cfg.get("weekly_exit_rank", 5))
    minimum_hold_days = int(cfg.get("minimum_hold_days", 10))
    replacement_gap = float(cfg.get("replacement_score_gap", 0.15))
    score_std = _number(pd.to_numeric(candidates["composite_score"], errors="coerce").std(ddof=0), 0.0)
    nonheld = candidates[~candidates["symbol"].map(normalize_code).isin(held_codes)]
    best_challenger_score = _number(nonheld["composite_score"].max()) if not nonheld.empty else np.nan
    preserved_indexes = []
    for index, row in candidates[candidates["symbol"].map(normalize_code).isin(held_codes)].iterrows():
        code = normalize_code(row["symbol"])
        rank = int(_number(row.get("rank"), 10**6))
        holding_days = int(_number(normalized_states.get(code, {}).get("holding_trade_days"), 0))
        within_keep_band = rank <= keep_rank
        minimum_hold_active = period != "monthly" and holding_days < minimum_hold_days
        challenger_advantage = (
            (best_challenger_score - _number(row.get("composite_score"))) / score_std
            if np.isfinite(best_challenger_score) and score_std > 0
            else 0.0
        )
        score_gap_not_met = period != "monthly" and challenger_advantage < replacement_gap
        if rank <= exit_rank and (within_keep_band or minimum_hold_active or score_gap_not_met):
            preserved_indexes.append(index)

    ordered_indexes = [
        *preserved_indexes,
        *[index for index in candidates.index if index not in preserved_indexes],
    ]
    for index in ordered_indexes:
        row = frame.loc[index]
        if len(selected_indexes) >= int(cfg.get("maximum_assets", 2)):
            break
        acceptable = True
        for selected_index in selected_indexes:
            corr = correlation(row["returns60"], frame.loc[selected_index, "returns60"])
            if corr is not None and corr > float(cfg.get("maximum_correlation", 0.85)):
                acceptable = False
                break
        if acceptable:
            selected_indexes.append(index)
    if selected_indexes:
        return frame.loc[selected_indexes].copy()
    return candidates.head(1).copy()


def inverse_volatility_weights(frame: pd.DataFrame, maximum_position: float) -> dict[str, float]:
    if frame.empty:
        return {}
    volatility = (
        pd.to_numeric(frame["volatility60"], errors="coerce")
        if "volatility60" in frame.columns
        else pd.Series(np.nan, index=frame.index, dtype=float)
    )
    inverse = 1.0 / volatility.replace(0, np.nan)
    if inverse.notna().sum() == 0:
        inverse = pd.Series(1.0, index=frame.index)
    else:
        inverse = inverse.fillna(inverse.dropna().median())
    raw = inverse / inverse.sum()
    capped = raw.clip(upper=float(maximum_position))
    remaining = 1.0 - capped.sum()
    uncapped = capped < float(maximum_position) - 1e-12
    if remaining > 0 and uncapped.any():
        refill = raw.loc[uncapped] / raw.loc[uncapped].sum() * remaining
        capped.loc[uncapped] = (capped.loc[uncapped] + refill).clip(upper=float(maximum_position))
    return {str(frame.loc[index, "symbol"]): float(weight) for index, weight in capped.items()}


def etf_premium_map(spot: pd.DataFrame) -> dict[str, float]:
    if spot is None or spot.empty:
        return {}
    code_column = next((column for column in spot.columns if column in {"代码", "code", "symbol"}), None)
    price_column = next((column for column in spot.columns if column in {"最新价", "最新", "price"}), None)
    iopv_column = next((column for column in spot.columns if "IOPV" in str(column).upper()), None)
    if code_column is None:
        return {}
    result: dict[str, float] = {}
    for _, row in spot.iterrows():
        code = normalize_code(row.get(code_column))
        price = _number(row.get(price_column)) if price_column else np.nan
        iopv = _number(row.get(iopv_column)) if iopv_column else np.nan
        if code and np.isfinite(price) and np.isfinite(iopv) and iopv > 0:
            result[code] = float((price / iopv - 1.0) * 100.0)
    return result


def _report_periods(as_of: dt.date, count: int = 4) -> list[str]:
    quarter_ends = [(3, 31), (6, 30), (9, 30), (12, 31)]
    candidates = []
    for year in range(as_of.year, as_of.year - 3, -1):
        for month, day in quarter_ends:
            value = dt.date(year, month, day)
            if value <= as_of:
                candidates.append(value)
    return [value.strftime("%Y%m%d") for value in sorted(candidates, reverse=True)[:count]]


def _report_period_refresh_deadline(report_period: str) -> dt.date:
    value = dt.datetime.strptime(report_period, "%Y%m%d").date()
    if value.month == 3:
        return dt.date(value.year, 4, 30)
    if value.month == 6:
        return dt.date(value.year, 8, 31)
    if value.month == 9:
        return dt.date(value.year, 10, 31)
    return dt.date(value.year + 1, 4, 30)


def refresh_fundamental_cache(
    ak,
    root: Path,
    as_of: dt.date | None = None,
    periods: int = 4,
    *,
    retry_cooldown_minutes: int = 30,
    now: dt.datetime | None = None,
) -> dict:
    """只抓缺失报告期；披露期内每天最多检查一次，失败后先冷却。"""
    current = (now or dt.datetime.now()).replace(tzinfo=None)
    selected_date = as_of or current.date()
    target_dir = Path(root) / "data" / "cache" / "fundamentals"
    target_dir.mkdir(parents=True, exist_ok=True)
    state_path = target_dir / "refresh_state.json"
    state = read_json(state_path)
    period_state = state.get("periods") if isinstance(state.get("periods"), dict) else {}
    updated: list[dict] = []
    checked: list[dict] = []
    skipped: list[dict] = []
    cooldown_skips: list[dict] = []
    errors: list[str] = []
    planned = 0
    cooldown = dt.timedelta(minutes=max(0, int(retry_cooldown_minutes)))

    for report_period in _report_periods(selected_date, periods):
        target = target_dir / f"stock_yjbb_{report_period}.csv"
        cached_rows = 0
        if target.exists():
            try:
                cached_rows = int(len(pd.read_csv(target)))
            except Exception:
                cached_rows = 0
        item_state = period_state.get(report_period) if isinstance(period_state.get(report_period), dict) else {}
        disclosure_open = selected_date <= _report_period_refresh_deadline(report_period)
        closed_period_confirmed = (
            not disclosure_open
            and (
                cached_rows > 0
                or (
                    str(item_state.get("last_status") or "") == "checked_no_rows"
                    and not str(item_state.get("last_error") or "")
                )
            )
        )
        if closed_period_confirmed:
            skipped.append({
                "report_period": report_period,
                "reason": "closed_period_cached" if cached_rows > 0 else "closed_period_checked_no_rows",
                "rows": cached_rows,
            })
            continue

        checked_today = str(item_state.get("last_checked_date") or "") == selected_date.isoformat()
        if checked_today and str(item_state.get("last_error") or "") in {"", "empty"}:
            skipped.append({"report_period": report_period, "reason": "already_checked_today", "rows": cached_rows})
            continue

        attempted_date = str(item_state.get("last_attempted_date") or "")
        attempted_at = pd.to_datetime(item_state.get("last_attempted_at"), errors="coerce")
        if (
            item_state.get("last_error")
            and str(item_state.get("last_error")) != "empty"
            and attempted_date == selected_date.isoformat()
            and not pd.isna(attempted_at)
            and current - attempted_at.to_pydatetime().replace(tzinfo=None) < cooldown
        ):
            cooldown_item = {
                "report_period": report_period,
                "reason": "retry_cooldown",
                "rows": cached_rows,
                "error": str(item_state.get("last_error") or ""),
            }
            skipped.append(cooldown_item)
            cooldown_skips.append(cooldown_item)
            continue

        planned += 1
        now_text = current.isoformat(timespec="seconds")
        item_state.update({
            "last_attempted_at": now_text,
            "last_attempted_date": selected_date.isoformat(),
            "disclosure_open": disclosure_open,
        })
        try:
            if ak is None or not hasattr(ak, "stock_yjbb_em"):
                raise RuntimeError("AkShare.stock_yjbb_em unavailable")
            frame = ak.stock_yjbb_em(date=report_period)
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"invalid response type {type(frame).__name__}")
            if frame.empty:
                checked.append({"report_period": report_period, "rows": 0, "status": "checked_no_rows"})
                item_state.update({
                    "last_checked_at": now_text,
                    "last_checked_date": selected_date.isoformat(),
                    "last_result_rows": 0,
                    "last_status": "checked_no_rows",
                    "last_error": "",
                })
                period_state[report_period] = item_state
                continue
            frame = frame.copy()
            frame["报告期"] = report_period
            frame.to_csv(target, index=False, encoding="utf-8-sig")
            updated.append({"report_period": report_period, "rows": int(len(frame))})
            item_state.update({
                "last_checked_at": now_text,
                "last_checked_date": selected_date.isoformat(),
                "last_result_rows": int(len(frame)),
                "last_status": "updated",
                "last_error": "",
            })
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            errors.append(f"{report_period}: {error}")
            item_state.update({"last_result_rows": 0, "last_status": "failed", "last_error": error})
        period_state[report_period] = item_state

    state.update({
        "updated_at": current.isoformat(timespec="seconds"),
        "as_of": selected_date.isoformat(),
        "periods": period_state,
    })
    write_json(state_path, state)
    return {
        "updated": updated,
        "checked": checked,
        "skipped": skipped,
        "retry_cooldown": cooldown_skips,
        "retry_cooldown_count": len(cooldown_skips),
        "errors": errors,
        "planned": planned,
    }


def load_fundamentals(root: Path, as_of: dt.date) -> dict[str, dict]:
    target_dir = Path(root) / "data" / "cache" / "fundamentals"
    frames = []
    for path in sorted(target_dir.glob("stock_yjbb_*.csv")):
        try:
            frame = pd.read_csv(path, dtype={"股票代码": str})
        except Exception:
            continue
        if frame.empty or "股票代码" not in frame.columns:
            continue
        if "报告期" not in frame.columns:
            frame["报告期"] = path.stem.rsplit("_", 1)[-1]
        frames.append(frame)
    if not frames:
        return {}
    data = pd.concat(frames, ignore_index=True)
    data["股票代码"] = data["股票代码"].astype(str).map(normalize_code)
    data["公告日"] = pd.to_datetime(data.get("最新公告日期"), errors="coerce").dt.date
    report_period_text = data["报告期"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
    data["报告期日期"] = pd.to_datetime(
        report_period_text,
        format="%Y%m%d",
        errors="coerce",
    ).dt.date
    # 公告日不明确时不使用该财报，宁可中性回退也不引入未来数据。
    data = data[data["公告日"].notna() & (data["公告日"] <= as_of)]
    data = data[data["报告期日期"].notna() & (data["报告期日期"] <= as_of)]
    if data.empty:
        return {}
    data = data.sort_values(["股票代码", "报告期日期", "公告日"]).drop_duplicates("股票代码", keep="last")
    result = {}
    for _, row in data.iterrows():
        code = normalize_code(row.get("股票代码"))
        industry_value = row.get("所处行业")
        industry = "" if pd.isna(industry_value) else str(industry_value).strip()
        result[code] = {
            "industry": industry,
            "roe": _number(row.get("净资产收益率")),
            "operating_cashflow_per_share": _number(row.get("每股经营现金流量")),
            "gross_margin": _number(row.get("销售毛利率")),
            "revenue_growth": _number(row.get("营业总收入-同比增长")),
            "profit_growth": _number(row.get("净利润-同比增长")),
            "fundamental_report_period": str(row.get("报告期") or ""),
            "fundamental_announcement_date": str(row.get("最新公告日期") or ""),
        }
    return result


def valuation_map(spot: pd.DataFrame) -> dict[str, dict]:
    if spot is None or spot.empty:
        return {}
    code_column = next((column for column in spot.columns if column in {"代码", "code", "symbol"}), None)
    if code_column is None:
        return {}
    pe_column = next((column for column in spot.columns if "市盈率" in str(column)), None)
    pb_column = next((column for column in spot.columns if "市净率" in str(column)), None)
    output = {}
    for _, row in spot.iterrows():
        code = normalize_code(row.get(code_column))
        if not code:
            continue
        pe = _number(row.get(pe_column)) if pe_column else np.nan
        pb = _number(row.get(pb_column)) if pb_column else np.nan
        output[code] = {
            "pe_ttm": pe if np.isfinite(pe) and pe > 0 else np.nan,
            "pb": pb if np.isfinite(pb) and pb > 0 else np.nan,
        }
    return output
