"""“单吊·趋势加速与回撤再启动”集中持仓裁决。

算法使用严格首回、趋势加速和建设性回调三条入口，统一经过质量、市场状态、
结构止损和盈亏比约束。模块不读取周期顶底概率，输出始终为0、1或2只股票。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd


ALGORITHM_KEY = "concentrated_fusion"
ENGINE_VERSION = "concentrated_trend_acceleration_v5"

DEFAULT_CONFIG = {
    "maximum_holdings": 2,
    "minimum_price": 5.0,
    "minimum_average_amount": 100_000_000.0,
    "cash_market_position_below": 0.30,
    "full_market_position_at_least": 0.80,
    "minimum_quality_score": 40.0,
    "minimum_momentum_score": 60.0,
    "minimum_low_risk_score": 28.0,
    "minimum_composite_score": 58.0,
    "minimum_final_score": {"daily": 66.0, "weekly": 66.0, "monthly": 66.0},
    "continuation_minimum_final_score": {"daily": 66.0, "weekly": 66.0, "monthly": 66.0},
    "acceleration_minimum_final_score": {"daily": 65.0, "weekly": 65.0, "monthly": 65.0},
    "minimum_ret60": 0.05,
    "maximum_ret60": 0.42,
    "minimum_ret120": 0.00,
    "maximum_ret120": 0.85,
    "minimum_r2_60": 0.25,
    "maximum_volatility_percentile": 0.96,
    "maximum_volatility20": 0.035,
    "maximum_ma20_atr": 2.50,
    "minimum_breakout_age": 3,
    "maximum_breakout_age": 12,
    "minimum_breakout_volume_ratio": 1.02,
    "maximum_breakout_volume_ratio": 3.20,
    "minimum_breakout_peak_gain": 0.030,
    "maximum_breakout_peak_gain": 0.10,
    "minimum_pullback_days": 1,
    "maximum_pullback_days": 6,
    "minimum_pullback_retracement": 0.08,
    "maximum_pullback_retracement": 0.82,
    "maximum_pullback_volume_ratio": 1.35,
    "minimum_restart_volume_ratio": 0.85,
    "minimum_restart_body_pct": 0.001,
    "maximum_restart_body_pct": 0.075,
    "maximum_stop_risk": 0.050,
    "continuation_minimum_market_position": 0.55,
    "acceleration_minimum_market_position": 0.35,
    "full_single_maximum_stop_risk": 0.025,
    "target_reward_risk": 2.00,
    "acceleration_target_reward_risk": 2.20,
    "estimated_round_trip_cost_pct": 0.25,
    "minimum_net_target_pct": 2.00,
    "maximum_pair_correlation": 0.65,
    "maximum_score_gap_for_pair": 8.0,
    "full_second_score": 72.0,
    "full_single_score": 82.0,
    "full_single_setup_score": 82.0,
    "single_half_position": 0.50,
    "single_full_position": 1.00,
    "pair_total_position": 1.00,
    "pair_first_weight": 0.50,
    "missing_fundamental_penalty": 3.0,
    "score_weights": {
        "quality": 0.20,
        "momentum": 0.24,
        "low_risk": 0.10,
        "trend": 0.14,
        "setup": 0.27,
        "liquidity": 0.05,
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


def _number(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _period_number(config: dict, key: str, period: str, default: float) -> float:
    value = config.get(key, default)
    if isinstance(value, dict):
        value = value.get(period, default)
    return _number(value, default)


def _correlation(left: Any, right: Any) -> float | None:
    if not isinstance(left, pd.Series) or not isinstance(right, pd.Series):
        return None
    joined = pd.concat([left, right], axis=1, join="inner").dropna().tail(60)
    if len(joined) < 20:
        return None
    value = _number(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
    return float(value) if np.isfinite(value) else None


def _strategy_allowed(strategy: str, period: str) -> bool:
    allowed = {
        "daily": {"mtf_stock_daily_setup", "daily_trigger"},
        "weekly": {"mtf_stock_weekly_rank", "weekly_trend_continuation"},
        "monthly": {"mtf_stock_monthly_core", "monthly_core_allocation"},
    }
    return strategy in allowed.get(period, set())


def _center_score(value: float, center: float, half_width: float) -> float:
    if not np.isfinite(value) or half_width <= 0:
        return 0.0
    return float(np.clip(1.0 - abs(value - center) / half_width, 0.0, 1.0) * 100.0)


def _range_score(value: float, minimum: float, maximum: float) -> float:
    if not np.isfinite(value) or maximum <= minimum:
        return 0.0
    return float(np.clip((value - minimum) / (maximum - minimum), 0.0, 1.0) * 100.0)


def _setup_score(factors: dict) -> float:
    retracement = _number(factors.get("pullback_retracement"))
    pullback_volume = _number(factors.get("pullback_volume_ratio"))
    breakout_volume = _number(factors.get("breakout_volume_ratio"))
    restart_volume = _number(factors.get("restart_volume_ratio"))
    body = _number(factors.get("restart_body_pct"))
    components = [
        (_center_score(retracement, 0.42, 0.42), 0.28),
        (100.0 - _range_score(pullback_volume, 0.45, 1.15), 0.22),
        (_center_score(breakout_volume, 1.55, 1.55), 0.16),
        (_range_score(restart_volume, 0.75, 1.80), 0.18),
        (_center_score(body, 0.025, 0.05), 0.10),
        (100.0 if bool(factors.get("pullback_support_ok")) else 0.0, 0.06),
    ]
    return float(sum(score * weight for score, weight in components))


def _continuation_setup_score(factors: dict) -> float:
    """建设性回调/温和突破路线的形态分，不依赖首回专用字段。"""
    ret5 = _number(factors.get("ret5"))
    volume_ratio = _number(factors.get("volume_ratio20"))
    ma20_atr = _number(factors.get("ma20_atr"))
    close = _number(factors.get("close"))
    ma20 = _number(factors.get("ma20"))
    components = [
        (_center_score(ret5, -0.01, 0.04), 0.30),
        (_center_score(volume_ratio, 1.35, 1.35), 0.25),
        (_center_score(ma20_atr, 0.55, 1.45), 0.20),
        (100.0 if np.isfinite(close) and np.isfinite(ma20) and close > ma20 else 0.0, 0.15),
        (100.0 if bool(factors.get("breakout20")) else 55.0, 0.10),
    ]
    return float(sum(score * weight for score, weight in components))


def _acceleration_setup_score(factors: dict) -> float:
    """趋势加速路线形态分：突破有效但短线不能进入末端过热。"""
    ret5 = _number(factors.get("ret5"))
    ret20 = _number(factors.get("ret20"))
    volume_ratio = _number(factors.get("volume_ratio20"))
    ma20_atr = _number(factors.get("ma20_atr"))
    components = [
        (_center_score(ret5, 0.01, 0.03), 0.25),
        (_range_score(ret20, 0.03, 0.15), 0.25),
        (_center_score(volume_ratio, 1.55, 1.25), 0.25),
        (_center_score(ma20_atr, 0.75, 0.75), 0.15),
        (100.0 if bool(factors.get("breakout20")) else 0.0, 0.10),
    ]
    return float(sum(score * weight for score, weight in components))


def select_concentrated_signals(
    signals: list[Any],
    period: str,
    cycle_predictions: dict[str, dict] | None,
    factor_rows: dict[str, dict],
    market: dict,
    raw_config: dict | None = None,
) -> tuple[list[Any], dict]:
    """从三类趋势买点中选择最多两只集中持仓股票。"""
    del cycle_predictions  # 兼容旧调用接口；新算法不读取周期顶底。
    config = merged_config(raw_config)
    period = str(period or "daily").lower()
    market_position = float(np.clip(_number(market.get("stock_position", market.get("position", 0.0)), 0.0), 0.0, 1.0))
    runtime = {
        "engine_version": ENGINE_VERSION,
        "input_count": len(signals),
        "eligible_count": 0,
        "selected_count": 0,
        "target_total_position": 0.0,
        "position_mode": "空仓",
        "rejection_counts": {},
        "market_position": round(market_position, 4),
        "setup_label": "趋势加速 + 严格首回 + 建设性回调三入口",
    }

    def reject(reason: str) -> None:
        runtime["rejection_counts"][reason] = runtime["rejection_counts"].get(reason, 0) + 1

    best_by_symbol: dict[str, Any] = {}
    for signal in signals:
        if getattr(signal, "asset_type", "") != "stock":
            continue
        if str(getattr(signal, "trade_action", "buy")) != "buy":
            continue
        if not _strategy_allowed(str(getattr(signal, "strategy_name", "")), period):
            continue
        symbol = str(getattr(signal, "symbol", ""))
        current = best_by_symbol.get(symbol)
        if current is None or _number(getattr(signal, "score", 0.0), 0.0) > _number(getattr(current, "score", 0.0), 0.0):
            best_by_symbol[symbol] = signal

    scored: list[tuple[Any, dict, float, dict]] = []
    for symbol, signal in best_by_symbol.items():
        factors = factor_rows.get(symbol) or {}
        price = _number(factors.get("close"), _number(getattr(signal, "entry_price", 0.0), 0.0))
        amount = _number(factors.get("average_amount20"), _number(getattr(signal, "daily_amount", np.nan)))
        if price < _number(config.get("minimum_price"), 5.0):
            reject("低价股过滤")
            continue
        if not np.isfinite(amount) or amount < _number(config.get("minimum_average_amount"), 100_000_000.0):
            reject("流动性不足")
            continue
        if bool(factors.get("limit_blocked")):
            reject("涨停或追价风险")
            continue
        pullback_detected = bool(factors.get("strong_pullback_available"))
        strong_setup = bool(
            pullback_detected
            and factors.get("pullback_support_ok")
            and factors.get("restart_confirmed")
        )
        ret5 = _number(factors.get("ret5"))
        ret1 = _number(factors.get("ret1"), 0.0)
        volume_ratio20 = _number(factors.get("volume_ratio20"))
        ma20 = _number(factors.get("ma20"))
        ma60 = _number(factors.get("ma60"))
        ma20_atr = _number(factors.get("ma20_atr"))
        continuation_setup = bool(
            market_position >= _number(config.get("continuation_minimum_market_position"), 0.55)
            and np.isfinite(price)
            and np.isfinite(ma20)
            and np.isfinite(ma60)
            and price > ma20
            and ma20 >= ma60 * 0.98
            and -0.03 <= ret5 <= 0.03
            and ret1 >= 0.0
            and price >= ma20 * 1.008
            and np.isfinite(volume_ratio20)
            and 0.85 <= volume_ratio20 <= 2.20
            and np.isfinite(ma20_atr)
            and ma20_atr <= _number(config.get("maximum_ma20_atr"), 2.50)
            and (
                bool(factors.get("breakout20"))
                or bool(factors.get("touch_ma20"))
                or _number(factors.get("ret20")) >= 0.04
            )
        )
        prior_high20 = _number(factors.get("prior_high20"))
        near_breakout20 = bool(np.isfinite(prior_high20) and price >= prior_high20 * 0.98)
        acceleration_setup = bool(
            market_position >= _number(config.get("acceleration_minimum_market_position"), 0.35)
            and np.isfinite(price)
            and np.isfinite(ma20)
            and np.isfinite(ma60)
            and price > ma20 > ma60 * 0.98
            and 0.04 <= _number(factors.get("ret20")) <= 0.18
            and 0.00 <= ret5 <= 0.06
            and ret1 > 0.0
            and np.isfinite(volume_ratio20)
            and 0.90 <= volume_ratio20 <= 2.50
            and np.isfinite(ma20_atr)
            and ma20_atr <= 2.00
            and (bool(factors.get("breakout20")) or near_breakout20)
        )
        if not strong_setup and not continuation_setup and not acceleration_setup:
            if pullback_detected and not bool(factors.get("pullback_support_ok")):
                reject("回踩破坏支撑")
            elif pullback_detected and not bool(factors.get("restart_confirmed")):
                reject("尚未重新转强")
            else:
                reject("没有有效趋势买点")
            continue

        # 同一标的可能同时具备首回和加速形态。加速形态的触发更接近
        # 当前可执行价格，优先使用它，避免首回硬条件阻断新高确认。
        setup_route = (
            "trend_acceleration"
            if acceleration_setup
            else "strong_pullback"
            if strong_setup
            else "constructive_continuation"
        )

        quality = _number(factors.get("quality_score"), 50.0)
        momentum = _number(factors.get("momentum_score"), 50.0)
        low_risk = _number(factors.get("low_risk_score"), 50.0)
        composite = _number(factors.get("composite_score"), 50.0)
        fundamental_available = bool(factors.get("fundamental_available", False))
        # 历史截面通常没有当时可获得的基本面快照。此时不把缺失值伪装成
        # 低质量，而是用趋势拟合度和低风险分给出保守的技术质量代理分。
        if not fundamental_available:
            r2_proxy = _number(factors.get("r2_60"), 0.0)
            quality = max(quality, float(np.clip(38.0 + r2_proxy * 32.0 + low_risk * 0.18, 0.0, 100.0)))
        if quality < _number(config.get("minimum_quality_score"), 40.0):
            reject("质量不足")
            continue
        if momentum < _number(config.get("minimum_momentum_score"), 62.0):
            reject("相对强度不足")
            continue
        if low_risk < _number(config.get("minimum_low_risk_score"), 28.0):
            reject("波动回撤过大")
            continue
        if composite < _number(config.get("minimum_composite_score"), 60.0):
            reject("综合质量不足")
            continue

        ret60 = _number(factors.get("ret60"))
        ret120 = _number(factors.get("ret120"))
        r2_60 = _number(factors.get("r2_60"))
        volatility_percentile = _number(factors.get("volatility_percentile"), 0.50)
        volatility20 = _number(factors.get("volatility20"), 0.02)
        ma20_atr = _number(factors.get("ma20_atr"), 0.0)
        if not _number(config.get("minimum_ret60"), 0.05) <= ret60 <= _number(config.get("maximum_ret60"), 0.42):
            reject("60日强度越界")
            continue
        if not _number(config.get("minimum_ret120"), 0.00) <= ret120 <= _number(config.get("maximum_ret120"), 0.85):
            reject("120日强度越界")
            continue
        if r2_60 < _number(config.get("minimum_r2_60"), 0.25):
            reject("趋势稳定度不足")
            continue
        if volatility_percentile > _number(config.get("maximum_volatility_percentile"), 0.90):
            reject("波动率过热")
            continue
        if volatility20 > _number(config.get("maximum_volatility20"), 0.035):
            reject("短期绝对波动过大")
            continue
        if ma20_atr > _number(config.get("maximum_ma20_atr"), 2.50):
            reject("距离均线过远")
            continue

        if setup_route == "strong_pullback":
            bounds = [
                ("breakout_age", "minimum_breakout_age", "maximum_breakout_age", "突破时间不合格"),
                ("breakout_volume_ratio", "minimum_breakout_volume_ratio", "maximum_breakout_volume_ratio", "突破量能不合格"),
                ("breakout_peak_gain", "minimum_breakout_peak_gain", "maximum_breakout_peak_gain", "突破幅度不合格"),
                ("pullback_days", "minimum_pullback_days", "maximum_pullback_days", "回踩天数不合格"),
                ("pullback_retracement", "minimum_pullback_retracement", "maximum_pullback_retracement", "回踩深度不合格"),
                ("restart_body_pct", "minimum_restart_body_pct", "maximum_restart_body_pct", "再启动K线不合格"),
            ]
            failed = False
            for value_key, minimum_key, maximum_key, reason in bounds:
                value = _number(factors.get(value_key))
                if not _number(config.get(minimum_key), -np.inf) <= value <= _number(config.get(maximum_key), np.inf):
                    reject(reason)
                    failed = True
                    break
            if failed:
                continue
            if _number(factors.get("pullback_volume_ratio"), np.inf) > _number(config.get("maximum_pullback_volume_ratio"), 1.35):
                reject("回踩没有缩量")
                continue
            if _number(factors.get("restart_volume_ratio"), 0.0) < _number(config.get("minimum_restart_volume_ratio"), 0.85):
                reject("再启动量能不足")
                continue

        atr = _number(factors.get("atr14"), price * 0.025)
        pullback_low = _number(factors.get("pullback_low"))
        if setup_route == "strong_pullback":
            stop = pullback_low - max(0.10 * atr, price * 0.002)
            reward_risk = _number(config.get("target_reward_risk"), 2.00)
        elif acceleration_setup:
            support = max(ma20, ma60) if np.isfinite(ma20) and np.isfinite(ma60) else price * 0.97
            stop = max(support - 0.80 * atr, price * (1.0 - _number(config.get("maximum_stop_risk"), 0.050)))
            reward_risk = _number(config.get("acceleration_target_reward_risk"), 2.20)
        else:
            support = max(ma20, ma60) if np.isfinite(ma20) and np.isfinite(ma60) else price * 0.97
            stop = max(support - 0.65 * atr, price * (1.0 - _number(config.get("maximum_stop_risk"), 0.050)))
            reward_risk = _number(config.get("target_reward_risk"), 2.00)
        if not np.isfinite(stop) or stop <= 0 or stop >= price:
            reject("没有有效结构止损")
            continue
        stop_risk = (price - stop) / price
        if stop_risk > _number(config.get("maximum_stop_risk"), 0.050):
            reject("结构止损距离过大")
            continue
        target = price + reward_risk * (price - stop)
        net_target_pct = (target / price - 1.0) * 100.0 - _number(config.get("estimated_round_trip_cost_pct"), 0.25)
        if net_target_pct < _number(config.get("minimum_net_target_pct"), 2.20):
            reject("扣费后目标收益不足")
            continue

        setup = (
            _acceleration_setup_score(factors)
            if setup_route == "trend_acceleration"
            else _setup_score(factors)
            if setup_route == "strong_pullback"
            else _continuation_setup_score(factors)
        )
        trend = float(np.clip(50.0 + r2_60 * 35.0 + min(ret60, 0.30) / 0.30 * 15.0, 0.0, 100.0))
        liquidity = float(np.clip(50.0 + 18.0 * np.log10(max(amount, 1.0) / 100_000_000.0), 45.0, 100.0))
        weights = config.get("score_weights") or {}
        weight_total = sum(max(0.0, _number(value, 0.0)) for value in weights.values()) or 1.0
        final_score = (
            quality * _number(weights.get("quality"), 0.20)
            + momentum * _number(weights.get("momentum"), 0.24)
            + low_risk * _number(weights.get("low_risk"), 0.10)
            + trend * _number(weights.get("trend"), 0.14)
            + setup * _number(weights.get("setup"), 0.27)
            + liquidity * _number(weights.get("liquidity"), 0.05)
        ) / weight_total
        if not bool(factors.get("fundamental_available", False)):
            final_score -= _number(config.get("missing_fundamental_penalty"), 3.0)
        score_floor = _period_number(config, "minimum_final_score", period, 66.0)
        if setup_route == "trend_acceleration":
            score_floor = max(score_floor, _period_number(config, "acceleration_minimum_final_score", period, 65.0))
        elif setup_route != "strong_pullback":
            score_floor = max(score_floor, _period_number(config, "continuation_minimum_final_score", period, 66.0))
        if final_score < score_floor:
            reject("最终分不足")
            continue

        scored.append((signal, factors, float(final_score), {
            "setup_route": setup_route,
            "setup_score": float(setup),
            "trend_score": float(trend),
            "stop": float(stop),
            "stop_risk": float(stop_risk),
            "target": float(target),
            "reward_risk": float(reward_risk),
            "net_target_pct": float(net_target_pct),
        }))

    scored.sort(key=lambda item: (item[2], str(getattr(item[0], "symbol", ""))), reverse=True)
    runtime["eligible_count"] = len(scored)
    if market_position < _number(config.get("cash_market_position_below"), 0.30) or not scored:
        runtime["cash_reason"] = "市场个股风险开关关闭" if scored else "没有通过趋势买点与风险门槛的合格股票"
        return [], runtime

    chosen = [scored[0]]
    if len(scored) > 1:
        first_signal, first_factors, first_score, _ = scored[0]
        for candidate in scored[1:]:
            second_signal, second_factors, second_score, _ = candidate
            same_industry = str(first_factors.get("industry") or "") == str(second_factors.get("industry") or "")
            corr = _correlation(first_factors.get("returns60"), second_factors.get("returns60"))
            correlation_ok = corr is not None and corr <= _number(config.get("maximum_pair_correlation"), 0.65)
            score_gap_ok = first_score - second_score <= _number(config.get("maximum_score_gap_for_pair"), 8.0)
            second_score_ok = second_score >= _number(config.get("full_second_score"), 72.0)
            if not same_industry and correlation_ok and score_gap_ok and second_score_ok:
                chosen.append(candidate)
                runtime["pair_correlation"] = round(float(corr), 4)
                break

    strong_market = market_position >= _number(config.get("full_market_position_at_least"), 0.80)
    first_score = chosen[0][2]
    first_meta = chosen[0][3]
    if strong_market and len(chosen) == 2:
        total = float(np.clip(_number(config.get("pair_total_position"), 1.0), 0.0, 1.0))
        first_weight = float(np.clip(_number(config.get("pair_first_weight"), 0.50), 0.50, 0.65))
        positions = [total * first_weight, total * (1.0 - first_weight)]
        runtime["position_mode"] = "满仓两只"
    elif (
        strong_market
        and first_score >= _number(config.get("full_single_score"), 82.0)
        and first_meta["setup_score"] >= _number(config.get("full_single_setup_score"), 82.0)
        and first_meta["stop_risk"] <= _number(config.get("full_single_maximum_stop_risk"), 0.025)
    ):
        chosen = chosen[:1]
        positions = [_number(config.get("single_full_position"), 1.0)]
        runtime["position_mode"] = "满仓一只"
    else:
        chosen = chosen[:1]
        positions = [_number(config.get("single_half_position"), 0.50)]
        runtime["position_mode"] = "半仓一只"

    selected: list[Any] = []
    selected_routes: list[str] = []
    for (signal, factors, final_score, meta), position in zip(chosen, positions):
        signal_base = _number(getattr(signal, "base_score", getattr(signal, "score", 0.0)), 0.0)
        close = _number(factors.get("close"), getattr(signal, "entry_price", 0.0))
        setup_label = {
            "strong_pullback": "强势突破后首次缩量回踩再启动",
            "trend_acceleration": "趋势加速温和突破",
            "constructive_continuation": "建设性回调/温和突破",
        }[meta["setup_route"]]
        signal_route_label = {
            "strong_pullback": "强势首回",
            "trend_acceleration": "趋势加速",
            "constructive_continuation": "建设性回调",
        }[meta["setup_route"]]
        if meta["setup_route"] == "strong_pullback":
            route_detail = (
                f"突破距今{int(_number(factors.get('breakout_age'), 0))}日，"
                f"回踩{int(_number(factors.get('pullback_days'), 0))}日、"
                f"回撤突破段{_number(factors.get('pullback_retracement'), 0):.1%}、"
                f"回踩量比{_number(factors.get('pullback_volume_ratio'), 0):.2f}、"
                f"再启动量比{_number(factors.get('restart_volume_ratio'), 0):.2f}"
            )
        elif meta["setup_route"] == "trend_acceleration":
            route_detail = (
                f"20日涨幅{_number(factors.get('ret20'), 0):.1%}、"
                f"5日涨幅{_number(factors.get('ret5'), 0):.1%}、"
                f"当日涨幅{_number(factors.get('ret1'), 0):.1%}、"
                f"量比{_number(factors.get('volume_ratio20'), 0):.2f}、"
                f"距MA20 {_number(factors.get('ma20_atr'), 0):.2f}ATR、"
                f"{'突破20日高点' if bool(factors.get('breakout20')) else '接近20日高点'}"
            )
        else:
            route_detail = (
                f"20日涨幅{_number(factors.get('ret20'), 0):.1%}、"
                f"5日涨幅{_number(factors.get('ret5'), 0):.1%}、"
                f"量比{_number(factors.get('volume_ratio20'), 0):.2f}、"
                f"距MA20 {_number(factors.get('ma20_atr'), 0):.2f}ATR、"
                f"{'20日突破确认' if bool(factors.get('breakout20')) else '均线支撑确认'}"
            )
        reason = (
            f"{setup_label}；质量{_number(factors.get('quality_score'), 50):.1f}、"
            f"相对强度{_number(factors.get('momentum_score'), 50):.1f}、低风险{_number(factors.get('low_risk_score'), 50):.1f}；"
            f"{route_detail}；结构止损{meta['stop_risk']:.1%}、目标{meta['reward_risk']:.1f}R、"
            f"目标收益{(meta['target'] / close - 1):.1%}。"
        )
        selected.append(replace(
            signal,
            strategy_name="concentrated_fusion",
            signal_type=f"单吊·{signal_route_label}·{runtime['position_mode']}",
            score=round(final_score, 2),
            base_score=round(signal_base, 2),
            entry_price=round(close, 2),
            invalid_price=round(meta["stop"], 2),
            stop_loss=round(meta["stop"], 2),
            predicted_sell_price=round(meta["target"], 2),
            max_position_pct=round(float(position), 4),
            reason=reason,
            risk_note=(
                "下一交易日只在计划价附近成交；高开超过计划、涨停、停牌或流动性异常时取消。"
                "A股T+1下买入当日无法止损，禁止向下补仓。"
            ),
            take_profit_rule=(
                f"初始目标{meta['reward_risk']:.1f}R；盈利达到1R后保护成本，达到1.5R后分段兑现，"
                "剩余仓位按2ATR跟踪；4个交易日未达到0.5R执行时间止损。"
            ),
            market_regime_bucket=str(market.get("regime") or "range"),
            cycle_used=False,
            cycle_key="",
            cycle_label="",
            cycle_signal="",
            cycle_model_key="",
            cycle_model_label="",
            cycle_training_run_id="",
            cycle_top_probability=0.0,
            cycle_bottom_probability=0.0,
            cycle_rule_top_probability=0.0,
            cycle_rule_bottom_probability=0.0,
            cycle_quality_score=0.0,
            cycle_confidence=0.0,
            cycle_explanation="",
        ))
        selected_routes.append(meta["setup_route"])

    runtime["selected_count"] = len(selected)
    runtime["selected_routes"] = selected_routes
    runtime["target_total_position"] = round(sum(positions[:len(selected)]), 4)
    return selected, runtime
