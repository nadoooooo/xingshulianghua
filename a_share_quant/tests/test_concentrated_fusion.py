from __future__ import annotations

import numpy as np
import pandas as pd

from src.concentrated_fusion import select_concentrated_signals
from src.quant_app import SignalRow


def _signal(symbol: str, score: float = 92.0) -> SignalRow:
    return SignalRow(
        symbol=symbol,
        name=symbol,
        asset_type="stock",
        strategy_name="mtf_stock_daily_setup",
        signal_type="个股今日可买",
        score=score,
        base_score=score,
        entry_price=10.0,
        invalid_price=9.7,
        stop_loss=9.7,
        predicted_sell_price=10.6,
        take_profit_rule="目标价退出",
        max_position_pct=0.10,
        reason="质量趋势候选",
        risk_note="风险",
        daily_amount=300_000_000.0,
    )


def _factors(industry: str, returns: pd.Series, **overrides) -> dict:
    values = {
        "close": 10.0,
        "average_amount20": 300_000_000.0,
        "quality_score": 95.0,
        "momentum_score": 95.0,
        "low_risk_score": 90.0,
        "composite_score": 93.0,
        "fundamental_available": True,
        "limit_blocked": False,
        "ret60": 0.18,
        "ret120": 0.28,
        "r2_60": 0.80,
        "volatility_percentile": 0.50,
        "ma20_atr": 0.40,
        "atr14": 0.20,
        "strong_pullback_available": True,
        "breakout_age": 5,
        "breakout_level": 9.55,
        "breakout_volume_ratio": 1.55,
        "breakout_peak_gain": 0.08,
        "pullback_days": 2,
        "pullback_retracement": 0.42,
        "pullback_volume_ratio": 0.65,
        "pullback_low": 9.78,
        "pullback_support_ok": True,
        "restart_confirmed": True,
        "restart_volume_ratio": 1.30,
        "restart_body_pct": 0.025,
        "industry": industry,
        "returns60": returns,
    }
    values.update(overrides)
    return values


def test_strong_pullback_can_hold_cash_when_market_gate_is_closed() -> None:
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.02, 0.02, 60)))},
        {"stock_position": 0.0},
    )
    assert selected == []
    assert runtime["position_mode"] == "空仓"
    assert runtime["cash_reason"] == "市场个股风险开关关闭"


def test_strong_pullback_supports_full_single_stock_in_exceptional_setup() -> None:
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {"000001.SZ": {"top_probability": 0.99}},
        {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.02, 0.02, 60)))},
        {"stock_position": 1.0},
        {"full_single_score": 78.0, "full_single_setup_score": 78.0},
    )
    assert len(selected) == 1
    assert selected[0].max_position_pct == 1.0
    assert selected[0].cycle_used is False
    assert runtime["position_mode"] == "满仓一只"


def test_strong_pullback_supports_two_uncorrelated_stocks() -> None:
    index = pd.date_range("2026-01-01", periods=60, freq="B")
    left = pd.Series(np.sin(np.arange(60) / 4) * 0.01, index=index)
    right = pd.Series(np.cos(np.arange(60) / 7) * 0.01, index=index)
    signals = [_signal("000001.SZ", 97.0), _signal("600000.SH", 94.0)]
    selected, runtime = select_concentrated_signals(
        signals,
        "daily",
        {},
        {
            "000001.SZ": _factors("银行", left),
            "600000.SH": _factors("医药", right),
        },
        {"stock_position": 1.0},
        {"full_second_score": 68.0},
    )
    assert len(selected) == 2
    assert [row.max_position_pct for row in selected] == [0.5, 0.5]
    assert runtime["position_mode"] == "满仓两只"
    assert runtime["target_total_position"] == 1.0


def test_cycle_probabilities_no_longer_change_the_decision() -> None:
    factors = {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.01, 0.01, 60)))}
    bullish, _ = select_concentrated_signals(
        [_signal("000001.SZ")], "daily", {"000001.SZ": {"bottom_probability": 0.99}}, factors, {"stock_position": 0.6}
    )
    bearish, _ = select_concentrated_signals(
        [_signal("000001.SZ")], "daily", {"000001.SZ": {"top_probability": 0.99}}, factors, {"stock_position": 0.6}
    )
    assert [row.symbol for row in bullish] == [row.symbol for row in bearish] == ["000001.SZ"]


def test_candidate_is_rejected_before_restart_confirmation() -> None:
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.01, 0.01, 60)), restart_confirmed=False)},
        {"stock_position": 1.0},
    )
    assert selected == []
    assert runtime["rejection_counts"]["尚未重新转强"] == 1


def test_candidate_is_rejected_when_structure_stop_is_too_wide() -> None:
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.01, 0.01, 60)), pullback_low=9.20)},
        {"stock_position": 1.0},
    )
    assert selected == []
    assert runtime["rejection_counts"]["结构止损距离过大"] == 1


def test_candidate_is_rejected_before_three_day_breakout_settlement() -> None:
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.01, 0.01, 60)), breakout_age=2)},
        {"stock_position": 1.0},
    )
    assert selected == []
    assert runtime["rejection_counts"]["突破时间不合格"] == 1


def test_candidate_is_rejected_when_sixty_day_move_is_overheated() -> None:
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": _factors("银行", pd.Series(np.linspace(-0.01, 0.01, 60)), ret60=0.43)},
        {"stock_position": 1.0},
    )
    assert selected == []
    assert runtime["rejection_counts"]["60日强度越界"] == 1


def test_constructive_continuation_route_can_enter_without_strict_first_pullback() -> None:
    factors = _factors(
        "银行",
        pd.Series(np.linspace(-0.01, 0.01, 60)),
        strong_pullback_available=False,
        pullback_support_ok=False,
        restart_confirmed=False,
        ret5=-0.01,
        volume_ratio20=1.30,
        ma20=9.80,
        ma60=9.50,
        ma20_atr=0.40,
        breakout20=True,
    )
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": factors},
        {"stock_position": 0.60},
    )
    assert [row.symbol for row in selected] == ["000001.SZ"]
    assert runtime["eligible_count"] == 1
    assert "建设性回调/温和突破" in selected[0].reason


def test_trend_acceleration_route_has_route_specific_explanation() -> None:
    factors = _factors(
        "机械设备",
        pd.Series(np.linspace(-0.01, 0.01, 60)),
        strong_pullback_available=False,
        pullback_support_ok=False,
        restart_confirmed=False,
        ret20=0.10,
        ret5=0.03,
        ret1=0.01,
        volume_ratio20=1.30,
        ma20=9.80,
        ma60=9.60,
        ma20_atr=0.50,
        breakout20=True,
    )
    selected, runtime = select_concentrated_signals(
        [_signal("000001.SZ")],
        "daily",
        {},
        {"000001.SZ": factors},
        {"stock_position": 0.35},
    )
    assert [row.symbol for row in selected] == ["000001.SZ"]
    assert runtime["setup_label"] == "趋势加速 + 严格首回 + 建设性回调三入口"
    assert "单吊·趋势加速" in selected[0].signal_type
    assert "20日涨幅10.0%" in selected[0].reason
    assert "突破距今" not in selected[0].reason
