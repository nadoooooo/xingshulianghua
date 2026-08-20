"""按交易日顺序运行单吊组合回测。

每个截点只使用截点以前的横截面数据生成信号，订单从下一交易日开始寻找成交；
已有持仓先按动态退出结果结束，组合最多两只股票且总仓位不超过100%。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest_engine import evaluate_recommendation, load_backtest_config
from src.concentrated_fusion import select_concentrated_signals
from src.historical_experiment import _build_app, _historical_concentrated_market, _read_history, _reference_calendar, _universe
from src.multi_timeframe_strategy import rank_stock_records
from src.quant_app import _report_date_window


ROOT = Path(__file__).resolve().parents[1]


def number(value, default=np.nan):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def wilson(wins: int, total: int) -> list[float | None]:
    if total <= 0:
        return [None, None]
    z = 1.959963984540054
    p = wins / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, center - radius) * 100, 2), round(min(1.0, center + radius) * 100, 2)]


def select_on_date(app, stocks, histories, cutoff, strategy_config):
    records = []
    for instrument in stocks:
        history = histories.get(instrument["symbol"])
        if history is None or history.empty:
            continue
        training = history[history["trade_date"] <= cutoff].tail(260)
        if len(training) < 120:
            continue
        records.append({**instrument, "history": training, "include_strong_pullback": False})
    ranked = rank_stock_records(records, app.strategy_cfg.get("multi_timeframe_rotation", {}))
    if ranked.empty:
        return [], {"position": 0.0}
    market = _historical_concentrated_market(ranked, "daily")
    factors = {str(row["symbol"]): row.to_dict() for _, row in ranked.iterrows()}
    candidates = app._concentrated_candidate_signals("daily", ranked)
    selected, runtime = select_concentrated_signals(
        candidates, "daily", {}, factors, market, strategy_config
    )
    return selected, runtime


def main():
    parser = argparse.ArgumentParser(description="单吊连续组合回测")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--max-stocks", type=int, default=0, help="调试时限制股票数量，0为正式股票池")
    parser.add_argument("--random-seed", type=int, default=20260819)
    args = parser.parse_args()
    app = _build_app(ROOT)
    stocks, _ = _universe(app, ["stock"], "all")
    histories = {}
    loaded = []
    for instrument in stocks:
        history = _read_history(app, "stock", instrument["symbol"])
        if history.empty:
            continue
        histories[instrument["symbol"]] = history.sort_values("trade_date").reset_index(drop=True)
        loaded.append(instrument)
    if 0 < args.max_stocks < len(loaded):
        stocks = random.Random(args.random_seed).sample(loaded, args.max_stocks)
    else:
        stocks = loaded
    calendar = _reference_calendar(app, stocks, [])
    start = pd.Timestamp(args.start).date()
    end = pd.Timestamp(args.end).date() if args.end else max(calendar)
    calendar = [day for day in calendar if start <= day <= end]
    strategy_config = app.strategy_cfg.get("concentrated_fusion", {})
    backtest_config = load_backtest_config(ROOT)
    report_rows = []
    open_positions = []
    for index, cutoff in enumerate(calendar, start=1):
        open_positions = [position for position in open_positions if position["exit_date"] > cutoff]
        occupied = sum(position["weight"] for position in open_positions)
        if len(open_positions) >= 2 or occupied >= 0.999:
            continue
        signals, runtime = select_on_date(app, stocks, histories, cutoff, strategy_config)
        free = 1.0 - occupied
        for signal in signals:
            if len(open_positions) >= 2 or free < 0.4999:
                break
            weight = float(signal.max_position_pct)
            if weight > free + 1e-9 or weight <= 0:
                continue
            history = histories.get(str(signal.symbol), pd.DataFrame())
            window = _report_date_window(app.report_cfg, cutoff, "daily")
            item = {**signal.__dict__, **window}
            result = evaluate_recommendation(item, history, max(history["trade_date"]), backtest_config)
            if result.get("entry_date") is None or result.get("exit_date") is None:
                continue
            entry_date = pd.Timestamp(result["entry_date"]).date()
            exit_date = pd.Timestamp(result["exit_date"]).date()
            if entry_date <= cutoff or exit_date <= entry_date:
                continue
            overlaps = [
                position for position in open_positions
                if position["symbol"] == signal.symbol
                or (position["entry_date"] < exit_date and entry_date < position["exit_date"])
            ]
            scheduled_occupied = sum(position["weight"] for position in overlaps)
            if len(overlaps) >= 2 or scheduled_occupied + weight > 1.0001:
                continue
            open_positions.append({"symbol": signal.symbol, "weight": weight, "entry_date": entry_date, "exit_date": exit_date})
            free -= weight
            report_rows.append({
                "signal_date": cutoff.isoformat(), "entry_date": result["entry_date"], "exit_date": result["exit_date"],
                "symbol": signal.symbol, "route": signal.signal_type, "weight": weight,
                "entry_fill_price": result.get("entry_fill_price"), "exit_price": result.get("exit_price"),
                "return_pct": result.get("return_pct"), "exit_reason": result.get("exit_reason"),
                "market_position": runtime.get("market_position", runtime.get("position", 0.0)),
            })
        if index % 50 == 0:
            print(json.dumps({"processed_days": index, "total_days": len(calendar), "trades": len(report_rows)}, ensure_ascii=False), flush=True)

    frame = pd.DataFrame(report_rows)
    if frame.empty:
        summary = {"ok": True, "trades": 0, "history_start": str(start), "history_end": str(end)}
    else:
        returns = pd.to_numeric(frame["return_pct"], errors="coerce").dropna()
        weighted = pd.to_numeric(frame["return_pct"], errors="coerce") * pd.to_numeric(frame["weight"], errors="coerce")
        positive, negative = weighted[weighted > 0], weighted[weighted < 0]
        commission = backtest_config["commission_pct"] + backtest_config["slippage_pct"]
        stamp = backtest_config["stock_stamp_duty_pct"]
        daily_equity_rows = []
        cash = 1.0
        positions = {}
        turnover = 0.0
        for day in calendar:
            sell_cost = commission + stamp
            for trade_index, state in list(positions.items()):
                trade = frame.loc[trade_index]
                if pd.Timestamp(trade["exit_date"]).date() != day:
                    continue
                exit_price = number(trade["exit_price"], state["last_price"])
                proceeds = state["units"] * exit_price * (1.0 - sell_cost)
                cash += proceeds
                turnover += proceeds
                del positions[trade_index]
            marked_value = 0.0
            for trade_index, state in positions.items():
                trade = frame.loc[trade_index]
                history = histories.get(str(trade["symbol"]), pd.DataFrame())
                row = history[history["trade_date"] == day]
                if not row.empty:
                    state["last_price"] = number(row.iloc[-1].get("close"), state["last_price"])
                marked_value += state["units"] * state["last_price"] * (1.0 - sell_cost)
            equity_before_entries = cash + marked_value
            entries = frame[pd.to_datetime(frame["entry_date"]).dt.date == day]
            for trade_index, trade in entries.iterrows():
                entry_price = number(trade["entry_fill_price"])
                if not np.isfinite(entry_price) or entry_price <= 0:
                    continue
                allocation = min(cash, equity_before_entries * number(trade["weight"], 0.0))
                if allocation <= 0:
                    continue
                units = allocation / (entry_price * (1.0 + commission))
                cash -= allocation
                turnover += allocation
                positions[trade_index] = {"units": units, "last_price": entry_price}
            marked_value = 0.0
            for trade_index, state in positions.items():
                trade = frame.loc[trade_index]
                history = histories.get(str(trade["symbol"]), pd.DataFrame())
                row = history[history["trade_date"] == day]
                if not row.empty:
                    state["last_price"] = number(row.iloc[-1].get("close"), state["last_price"])
                marked_value += state["units"] * state["last_price"] * (1.0 - sell_cost)
            equity_value = cash + marked_value
            daily_equity_rows.append({
                "trade_date": day,
                "equity": equity_value,
                "invested": marked_value / equity_value if equity_value > 0 else 0.0,
                "cash": cash,
                "holdings": len(positions),
            })
        daily_frame = pd.DataFrame(daily_equity_rows)
        equity = daily_frame["equity"] if not daily_frame.empty else pd.Series([1.0])
        drawdown = equity / equity.cummax() - 1.0
        years = max((pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25, 1 / 365.25)
        total = float(equity.iloc[-1] - 1.0)
        daily_frame["year"] = pd.to_datetime(daily_frame["trade_date"]).dt.year
        yearly = []
        for year, group in daily_frame.groupby("year"):
            year_return = group["equity"].iloc[-1] / group["equity"].iloc[0] - 1.0
            year_drawdown = group["equity"] / group["equity"].cummax() - 1.0
            year_trades = frame[pd.to_datetime(frame["entry_date"]).dt.year == year]
            yearly.append({
                "year": int(year),
                "return_pct": round(float(year_return * 100), 4),
                "max_drawdown_pct": round(float(year_drawdown.min() * 100), 4),
                "trades": int(len(year_trades)),
                "win_rate_pct": round(float((pd.to_numeric(year_trades["return_pct"], errors="coerce") > 0).mean() * 100), 2) if len(year_trades) else None,
            })
        summary = {
            "ok": True, "history_start": str(start), "history_end": str(end), "stock_count": len(stocks),
            "trades": int(len(returns)), "wins": int((returns > 0).sum()),
            "win_rate_pct": round(float((returns > 0).mean() * 100), 2),
            "win_rate_ci95_pct": wilson(int((returns > 0).sum()), len(returns)),
            "avg_return_pct": round(float(returns.mean()), 4),
            "weighted_cumulative_return_pct": round(total * 100, 4),
            "annualized_return_pct": round(((1 + total) ** (1 / years) - 1) * 100, 4) if total > -1 else -100.0,
            "profit_factor": round(float(positive.sum() / abs(negative.sum())), 4) if len(negative) else 99.0,
            "payoff_ratio": round(float(positive.mean() / abs(negative.mean())), 4) if len(positive) and len(negative) else None,
            "max_drawdown_pct": round(float(drawdown.min() * 100), 4),
            "avg_weight": round(float(frame["weight"].mean()), 4),
            "average_exposure_pct": round(float(daily_frame["invested"].mean() * 100), 2),
            "maximum_exposure_pct": round(float(daily_frame["invested"].max() * 100), 2),
            "maximum_holdings": int(daily_frame["holdings"].max()),
            "cash_day_ratio_pct": round(float((daily_frame["holdings"] == 0).mean() * 100), 2),
            "turnover_multiple": round(float(turnover / max(float(equity.mean()), 1e-12)), 4),
            "exit_reasons": frame["exit_reason"].value_counts().to_dict(),
            "by_year": yearly,
            "random_seed": args.random_seed if args.max_stocks > 0 else None,
        }
        if summary["maximum_holdings"] > 2 or summary["maximum_exposure_pct"] > 100.01:
            raise RuntimeError("连续组合回测违反最多两只或总仓位不超过100%的硬约束")
    output = ROOT / "data" / "reliability_tests" / f"concentrated_continuous_{pd.Timestamp.now().strftime('%Y%m%dT%H%M%S')}"
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "continuous_trades.csv", index=False, encoding="utf-8-sig")
    if not frame.empty:
        daily_frame.to_csv(output / "daily_equity.csv", index=False, encoding="utf-8-sig")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
