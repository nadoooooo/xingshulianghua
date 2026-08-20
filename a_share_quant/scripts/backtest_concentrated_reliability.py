from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime_paths import configure_cpu_runtime, is_windows, multiprocessing_context, worker_limit

configure_cpu_runtime()

import numpy as np
import pandas as pd

from src.backtest_engine import evaluate_recommendation, load_backtest_config
from src.concentrated_fusion import ENGINE_VERSION, merged_config, select_concentrated_signals
from src.historical_experiment import (
    _build_app,
    _historical_concentrated_market,
    _read_history,
    _reference_calendar,
    _universe,
)
from src.multi_timeframe_strategy import rank_stock_records
from src.quant_app import _report_date_window


ROOT = Path(__file__).resolve().parents[1]
APP = None
STOCKS: list[dict] = []
HISTORIES: dict[str, pd.DataFrame] = {}
DATE_ORDINALS: dict[str, np.ndarray] = {}
TRAINING_DAYS = 260
BACKTEST_CONFIG: dict = {}
STRATEGY_CONFIG: dict = {}


def _number(value, default=np.nan) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _quick_setup(factors: dict, market_position: float, config: dict) -> bool:
    price = _number(factors.get("close"))
    amount = _number(factors.get("average_amount20"))
    if price < _number(config.get("minimum_price"), 5.0):
        return False
    if not np.isfinite(amount) or amount < _number(config.get("minimum_average_amount"), 100_000_000.0):
        return False
    if bool(factors.get("limit_blocked")):
        return False
    ret5 = _number(factors.get("ret5"))
    ret1 = _number(factors.get("ret1"), 0.0)
    ret20 = _number(factors.get("ret20"))
    volume_ratio = _number(factors.get("volume_ratio20"))
    ma20 = _number(factors.get("ma20"))
    ma60 = _number(factors.get("ma60"))
    ma20_atr = _number(factors.get("ma20_atr"))
    continuation = bool(
        market_position >= _number(config.get("continuation_minimum_market_position"), 0.55)
        and np.isfinite(price) and np.isfinite(ma20) and np.isfinite(ma60)
        and price > ma20 and ma20 >= ma60 * 0.98
        and -0.03 <= ret5 <= 0.03 and ret1 >= 0.0 and price >= ma20 * 1.008
        and np.isfinite(volume_ratio) and 0.85 <= volume_ratio <= 2.20
        and np.isfinite(ma20_atr) and ma20_atr <= _number(config.get("maximum_ma20_atr"), 2.50)
        and (bool(factors.get("breakout20")) or bool(factors.get("touch_ma20")) or ret20 >= 0.04)
    )
    prior_high = _number(factors.get("prior_high20"))
    acceleration = bool(
        market_position >= _number(config.get("acceleration_minimum_market_position"), 0.35)
        and np.isfinite(price) and np.isfinite(ma20) and np.isfinite(ma60)
        and price > ma20 > ma60 * 0.98
        and 0.04 <= ret20 <= 0.18 and 0.0 <= ret5 <= 0.06 and ret1 > 0.0
        and np.isfinite(volume_ratio) and 0.90 <= volume_ratio <= 2.50
        and np.isfinite(ma20_atr) and ma20_atr <= 2.0
        and (bool(factors.get("breakout20")) or (np.isfinite(prior_high) and price >= prior_high * 0.98))
    )
    return continuation or acceleration


def _trade_row(signal, cutoff: dt.date, market: dict, runtime: dict, sample_type: str) -> dict:
    history = HISTORIES.get(str(signal.symbol), pd.DataFrame())
    date_window = _report_date_window(APP.report_cfg, cutoff, "daily")
    item = {
        **signal.__dict__,
        "buy_start": date_window["buy_start"],
        "buy_end": date_window["buy_end"],
        "sell_start": date_window["sell_start"],
        "sell_end": date_window["sell_end"],
    }
    as_of = history["trade_date"].max() if not history.empty else cutoff
    result = evaluate_recommendation(item, history, as_of, BACKTEST_CONFIG)
    route = str(signal.signal_type).split("·")[1] if "·" in str(signal.signal_type) else ""
    return {
        "sample_type": sample_type,
        "cutoff_date": cutoff.isoformat(),
        "year": cutoff.year,
        "symbol": signal.symbol,
        "name": signal.name,
        "route": route,
        "signal_type": signal.signal_type,
        "market_regime": market.get("regime", ""),
        "market_position": market.get("position", market.get("stock_position", 0.0)),
        "position_mode": runtime.get("position_mode", ""),
        "position_weight": float(signal.max_position_pct),
        "algorithm_score": float(signal.score),
        "entry_price": float(signal.entry_price),
        "stop_loss": float(signal.stop_loss),
        "predicted_sell_price": float(signal.predicted_sell_price),
        **result,
    }


def _process_cutoff(cutoff: dt.date) -> dict:
    records = []
    ordinal = cutoff.toordinal()
    for instrument in STOCKS:
        symbol = instrument["symbol"]
        history = HISTORIES.get(symbol)
        if history is None or history.empty:
            continue
        end = int(np.searchsorted(DATE_ORDINALS[symbol], ordinal, side="right"))
        if end < 120:
            continue
        training = history.iloc[max(0, end - TRAINING_DAYS):end]
        records.append({**instrument, "history": training, "include_strong_pullback": False})
    ranked = rank_stock_records(records, APP.strategy_cfg.get("multi_timeframe_rotation", {}))
    if ranked.empty:
        return {"cutoff": cutoff.isoformat(), "actual": [], "eligible": [], "ranked": 0, "quick": 0, "runtime": {}}
    market = _historical_concentrated_market(ranked, "daily")
    factor_rows = {str(row["symbol"]): row.to_dict() for _, row in ranked.iterrows()}
    candidates = APP._concentrated_candidate_signals("daily", ranked)
    actual, runtime = select_concentrated_signals(
        candidates,
        "daily",
        {},
        factor_rows,
        market,
        STRATEGY_CONFIG,
    )
    market_position = _number(market.get("stock_position", market.get("position", 0.0)), 0.0)
    quick_candidates = [
        signal for signal in candidates
        if _quick_setup(factor_rows.get(str(signal.symbol), {}), market_position, merged_config(STRATEGY_CONFIG))
    ]
    eligible = []
    for signal in quick_candidates:
        selected, single_runtime = select_concentrated_signals(
            [signal],
            "daily",
            {},
            factor_rows,
            market,
            STRATEGY_CONFIG,
        )
        if selected:
            eligible.append((selected[0], single_runtime))
    return {
        "cutoff": cutoff.isoformat(),
        "actual": [_trade_row(signal, cutoff, market, runtime, "actual") for signal in actual],
        "eligible": [_trade_row(signal, cutoff, market, item_runtime, "eligible") for signal, item_runtime in eligible],
        "ranked": int(len(ranked)),
        "quick": int(len(quick_candidates)),
        "runtime": runtime,
    }


def _wilson(wins: int, total: int) -> list[float | None]:
    if total <= 0:
        return [None, None]
    z = 1.959963984540054
    p = wins / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, center - radius) * 100, 2), round(min(1.0, center + radius) * 100, 2)]


def _max_drawdown(returns: pd.Series) -> tuple[float | None, float | None]:
    clean = pd.to_numeric(returns, errors="coerce").dropna().astype(float) / 100.0
    if clean.empty:
        return None, None
    # 将初始现金净值 1.0 纳入曲线；否则第一笔亏损会被错误地报告为零回撤。
    equity = pd.concat([pd.Series([1.0]), (1.0 + clean).cumprod().reset_index(drop=True)], ignore_index=True)
    drawdown = equity / equity.cummax() - 1.0
    return round(float(drawdown.min() * 100.0), 4), round(float((equity.iloc[-1] - 1.0) * 100.0), 4)


def _bootstrap(returns: np.ndarray, seed: int, samples: int = 10000) -> dict:
    if len(returns) < 2:
        return {"avg_return_ci95": [None, None], "profit_factor_ci95": [None, None]}
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    factors = np.empty(samples)
    for index in range(samples):
        draw = rng.choice(returns, size=len(returns), replace=True)
        means[index] = draw.mean()
        gains = draw[draw > 0].sum()
        losses = abs(draw[draw < 0].sum())
        factors[index] = gains / losses if losses > 0 else 99.0 if gains > 0 else 0.0
    return {
        "avg_return_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "profit_factor_ci95": [round(float(np.percentile(factors, 2.5)), 4), round(float(np.percentile(factors, 97.5)), 4)],
    }


def _metrics(frame: pd.DataFrame, seed: int) -> dict:
    if frame.empty:
        return {"recommendations": 0, "evaluated": 0}
    statuses = frame["outcome_status"].fillna("pending").astype(str)
    evaluated = frame[(statuses == "evaluated") & pd.to_numeric(frame["return_pct"], errors="coerce").notna()].copy()
    returns = pd.to_numeric(evaluated["return_pct"], errors="coerce").dropna().to_numpy(dtype=float)
    positive = returns[returns > 0]
    negative = returns[returns < 0]
    resolved = int((statuses.isin(["evaluated", "not_filled"])).sum())
    filled = int((statuses == "evaluated").sum())
    profit_factor = (
        float(positive.sum() / abs(negative.sum())) if len(negative)
        else 99.0 if len(positive) else 0.0
    ) if len(returns) else None
    max_dd, cumulative = _max_drawdown(pd.Series(returns))
    result = {
        "recommendations": int(len(frame)),
        "signal_cutoffs": int(frame["cutoff_date"].nunique()),
        "evaluated": int(len(returns)),
        "not_filled": int((statuses == "not_filled").sum()),
        "fill_rate": round(100.0 * filled / resolved, 2) if resolved else None,
        "wins": int((returns > 0).sum()),
        "losses": int((returns < 0).sum()),
        "win_rate": round(float((returns > 0).mean() * 100.0), 2) if len(returns) else None,
        "win_rate_ci95": _wilson(int((returns > 0).sum()), len(returns)),
        "avg_return_pct": round(float(returns.mean()), 4) if len(returns) else None,
        "median_return_pct": round(float(np.median(returns)), 4) if len(returns) else None,
        "profit_factor": round(profit_factor, 4) if profit_factor is not None else None,
        "payoff_ratio": round(float(positive.mean() / abs(negative.mean())), 4) if len(positive) and len(negative) else None,
        "best_return_pct": round(float(returns.max()), 4) if len(returns) else None,
        "worst_return_pct": round(float(returns.min()), 4) if len(returns) else None,
        "avg_max_gain_pct": round(float(pd.to_numeric(evaluated["max_gain_pct"], errors="coerce").mean()), 4) if len(evaluated) else None,
        "avg_max_drawdown_pct": round(float(pd.to_numeric(evaluated["max_drawdown_pct"], errors="coerce").mean()), 4) if len(evaluated) else None,
        "trade_sequence_max_drawdown_pct": max_dd,
        "trade_sequence_cumulative_return_pct": cumulative,
    }
    result.update(_bootstrap(returns, seed))
    return result


def _basket_metrics(actual: pd.DataFrame) -> dict:
    rows = []
    if actual.empty:
        return {"events": 0}
    for cutoff, group in actual.groupby("cutoff_date", sort=True):
        statuses = set(group["outcome_status"].fillna("pending"))
        if not statuses.issubset({"evaluated", "not_filled"}):
            continue
        basket_return = float((
            pd.to_numeric(group["position_weight"], errors="coerce").fillna(0.0)
            * pd.to_numeric(group["return_pct"], errors="coerce").fillna(0.0)
        ).sum())
        rows.append({
            "cutoff_date": cutoff,
            "return_pct": basket_return,
            "exit_date": pd.to_datetime(group["exit_date"], errors="coerce").max(),
        })
    events = pd.DataFrame(rows)
    if events.empty:
        return {"events": 0}
    all_dd, all_return = _max_drawdown(events["return_pct"])
    accepted = []
    occupied_through = None
    for _, row in events.sort_values("cutoff_date").iterrows():
        cutoff = pd.Timestamp(row["cutoff_date"])
        if occupied_through is not None and cutoff <= occupied_through:
            continue
        accepted.append(row)
        occupied_through = row["exit_date"] if not pd.isna(row["exit_date"]) else cutoff
    sequential = pd.DataFrame(accepted)
    seq_dd, seq_return = _max_drawdown(sequential["return_pct"] if not sequential.empty else pd.Series(dtype=float))
    return {
        "events": int(len(events)),
        "event_win_rate": round(float((events["return_pct"] > 0).mean() * 100.0), 2),
        "event_avg_return_pct": round(float(events["return_pct"].mean()), 4),
        "event_profit_factor": round(float(events.loc[events.return_pct > 0, "return_pct"].sum() / abs(events.loc[events.return_pct < 0, "return_pct"].sum())), 4) if (events.return_pct < 0).any() else 99.0,
        "sampled_event_cumulative_return_pct": all_return,
        "sampled_event_max_drawdown_pct": all_dd,
        "non_overlapping_events": int(len(sequential)),
        "non_overlapping_cumulative_return_pct": seq_return,
        "non_overlapping_max_drawdown_pct": seq_dd,
    }


def _group_metrics(frame: pd.DataFrame, column: str) -> list[dict]:
    rows = []
    if frame.empty or column not in frame.columns:
        return rows
    for key, group in frame.groupby(column, dropna=False):
        metrics = _metrics(group, 20260819)
        rows.append({column: str(key), **{k: metrics.get(k) for k in ("evaluated", "win_rate", "avg_return_pct", "profit_factor", "avg_max_drawdown_pct")}})
    return sorted(rows, key=lambda row: row.get(column, ""))


def _markdown(summary: dict) -> str:
    actual = summary["actual_metrics"]
    eligible = summary["eligible_metrics"]
    basket = summary["basket_metrics"]
    lines = [
        "# 单吊·趋势加速 v5 长周期可靠性检验",
        "",
        f"- 引擎：`{summary['engine_version']}`",
        f"- 历史范围：{summary['history_start']} 至 {summary['history_end']}",
        f"- 随机历史截点：{summary['tested_cutoffs']} / {summary['available_cutoffs']}",
        f"- 每个截点股票池：当前正式池最多 {summary['stock_count']} 只；训练窗口 {summary['training_trade_days']} 个交易日",
        "- 生成信号仅使用截点及以前数据；随后数据只用于判断成交、止损、目标位和到期退出。",
        "- 成本包括佣金、滑点和股票卖出印花税；同日同时碰到止损与止盈时按止损先触发。",
        "",
        "## 最终最多两只的实际选择",
        "",
        f"- 推荐 {actual.get('recommendations', 0)} 笔，完成 {actual.get('evaluated', 0)} 笔，成交率 {actual.get('fill_rate')}%。",
        f"- 胜率 {actual.get('win_rate')}%（95%区间 {actual.get('win_rate_ci95')}），平均净收益 {actual.get('avg_return_pct')}%，中位数 {actual.get('median_return_pct')}%。",
        f"- 盈利因子 {actual.get('profit_factor')}（95%自助区间 {actual.get('profit_factor_ci95')}），交易序列最大回撤 {actual.get('trade_sequence_max_drawdown_pct')}%。",
        f"- 按每个截点的实际仓位合并：{basket.get('events', 0)} 个组合事件，胜率 {basket.get('event_win_rate')}%，盈利因子 {basket.get('event_profit_factor')}。",
        f"- 去除持仓窗口重叠后：{basket.get('non_overlapping_events', 0)} 个事件，累计 {basket.get('non_overlapping_cumulative_return_pct')}%，最大回撤 {basket.get('non_overlapping_max_drawdown_pct')}%。",
        "",
        "## 所有通过完整硬门槛的候选",
        "",
        f"- 候选 {eligible.get('recommendations', 0)} 笔，完成 {eligible.get('evaluated', 0)} 笔。",
        f"- 胜率 {eligible.get('win_rate')}%（95%区间 {eligible.get('win_rate_ci95')}），平均净收益 {eligible.get('avg_return_pct')}%，盈利因子 {eligible.get('profit_factor')}。",
        f"- 平均单笔不利波动 {eligible.get('avg_max_drawdown_pct')}%，交易序列最大回撤 {eligible.get('trade_sequence_max_drawdown_pct')}%。",
        "",
        "## 可靠性限制",
        "",
        "- 股票池使用当前正式名单，存在幸存者偏差和当前市值门槛的未来信息；因此结果通常偏乐观。",
        "- 历史基本面没有完整的逐日可得快照，算法按生产规则使用技术质量代理分，不能视为完整基本面复原。",
        "- 随机截点并非逐日连续实盘，组合累计收益和最大回撤只用于风险量级判断，不能直接当作可兑现年化收益。",
        "- 只有最终选择层达到足够交易数、多个时期均稳定且置信区间下沿仍合格，才能谈实盘可靠性。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    global APP, STOCKS, HISTORIES, DATE_ORDINALS, TRAINING_DAYS, BACKTEST_CONFIG, STRATEGY_CONFIG
    parser = argparse.ArgumentParser(description="单吊 v5 长周期大样本可靠性检验")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--training-trade-days", type=int, default=260)
    parser.add_argument("--workers", type=int, default=worker_limit())
    parser.add_argument("--random-seed", type=int, default=20260819)
    args = parser.parse_args()
    TRAINING_DAYS = max(120, min(260, args.training_trade_days))
    APP = _build_app(ROOT)
    STOCKS, _ = _universe(APP, ["stock"], "all")
    BACKTEST_CONFIG = load_backtest_config(ROOT)
    STRATEGY_CONFIG = APP.strategy_cfg.get("concentrated_fusion", {})
    loaded_stocks = []
    for instrument in STOCKS:
        history = _read_history(APP, "stock", instrument["symbol"])
        if history.empty:
            continue
        history = history.sort_values("trade_date").reset_index(drop=True)
        HISTORIES[instrument["symbol"]] = history
        DATE_ORDINALS[instrument["symbol"]] = np.fromiter(
            (value.toordinal() for value in history["trade_date"]), dtype=np.int32, count=len(history)
        )
        loaded_stocks.append(instrument)
    STOCKS = loaded_stocks
    calendar = _reference_calendar(APP, STOCKS, [])
    first_index = TRAINING_DAYS - 1
    last_index = len(calendar) - 13
    available = calendar[first_index:last_index + 1]
    rounds = max(1, min(int(args.rounds), len(available)))
    rng = random.Random(args.random_seed)
    cutoffs = sorted(rng.sample(available, rounds))
    run_id = f"concentrated_reliability_{pd.Timestamp.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    output_dir = ROOT / "data" / "reliability_tests" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    executor_args = {"max_workers": worker_limit(args.workers)}
    executor_class = ThreadPoolExecutor if is_windows() else ProcessPoolExecutor
    if executor_class is ProcessPoolExecutor:
        executor_args["mp_context"] = multiprocessing_context()
    with executor_class(**executor_args) as executor:
        futures = {executor.submit(_process_cutoff, cutoff): cutoff for cutoff in cutoffs}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if index % 10 == 0 or index == len(futures):
                actual_count = sum(len(item["actual"]) for item in results)
                eligible_count = sum(len(item["eligible"]) for item in results)
                print(json.dumps({
                    "completed": index,
                    "total": len(futures),
                    "actual_trades": actual_count,
                    "eligible_trades": eligible_count,
                }, ensure_ascii=False), flush=True)
    results.sort(key=lambda item: item["cutoff"])
    actual = pd.DataFrame([row for item in results for row in item["actual"]])
    eligible = pd.DataFrame([row for item in results for row in item["eligible"]])
    cutoff_rows = []
    rejections = Counter()
    for item in results:
        runtime = item.get("runtime") or {}
        rejections.update(runtime.get("rejection_counts") or {})
        cutoff_rows.append({
            "cutoff_date": item["cutoff"],
            "ranked_count": item["ranked"],
            "quick_setup_count": item["quick"],
            "eligible_count": len(item["eligible"]),
            "actual_count": len(item["actual"]),
            "market_position": runtime.get("market_position"),
            "position_mode": runtime.get("position_mode", "空仓"),
        })
    cutoff_frame = pd.DataFrame(cutoff_rows)
    actual.to_csv(output_dir / "actual_selected_trades.csv", index=False, encoding="utf-8-sig")
    eligible.to_csv(output_dir / "all_eligible_trades.csv", index=False, encoding="utf-8-sig")
    cutoff_frame.to_csv(output_dir / "cutoff_summary.csv", index=False, encoding="utf-8-sig")
    summary = {
        "ok": True,
        "run_id": run_id,
        "engine_version": ENGINE_VERSION,
        "created_at": pd.Timestamp.now().isoformat(),
        "history_start": min(calendar).isoformat(),
        "history_end": max(calendar).isoformat(),
        "available_cutoffs": len(available),
        "tested_cutoffs": len(cutoffs),
        "cutoff_start": min(cutoffs).isoformat(),
        "cutoff_end": max(cutoffs).isoformat(),
        "stock_count": len(STOCKS),
        "training_trade_days": TRAINING_DAYS,
        "random_seed": args.random_seed,
        "workers": args.workers,
        "transaction_costs": BACKTEST_CONFIG,
        "actual_metrics": _metrics(actual, args.random_seed),
        "eligible_metrics": _metrics(eligible, args.random_seed + 1),
        "basket_metrics": _basket_metrics(actual),
        "actual_by_year": _group_metrics(actual, "year"),
        "actual_by_route": _group_metrics(actual, "route"),
        "eligible_by_year": _group_metrics(eligible, "year"),
        "eligible_by_route": _group_metrics(eligible, "route"),
        "position_modes": cutoff_frame["position_mode"].value_counts().to_dict(),
        "top_rejections": rejections.most_common(20),
        "limitations": [
            "当前正式股票池带来幸存者偏差和当前市值门槛的未来信息",
            "历史基本面使用技术质量代理，未逐日复原公告可得时点",
            "随机截点不是逐日连续持仓，组合累计与回撤不等同正式连续实盘",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "可靠性检验报告.md").write_text(_markdown(summary), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
