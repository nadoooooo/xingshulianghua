from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from src.backtest_engine import evaluate_recommendation, load_backtest_config
from src.concentrated_fusion import ALGORITHM_KEY as CONCENTRATED_FUSION_ALGORITHM_KEY
from src.concentrated_fusion import select_concentrated_signals
from src.multi_timeframe_strategy import rank_stock_records
from src.quant_app import (
    QuantApp,
    _normalize_code,
    _normalize_scope,
    _report_date_window,
    _scope_label,
    _stock_scope_for_code,
)


EXPERIMENT_PERIOD_LABELS = {"daily": "日报", "weekly": "周报", "monthly": "月报"}
EXPERIMENT_ASSET_LABELS = {"stock": "个股", "etf": "ETF"}
EXPERIMENT_FUTURE_TRADE_DAYS = {"daily": 12, "weekly": 28, "monthly": 70}
DEFAULT_HISTORICAL_EXPERIMENT_CONFIG = {
    "rounds": 50,
    "training_trade_days": 180,
    "stock_sample_size": 100,
    "etf_sample_size": 30,
    "periods": ["daily", "weekly", "monthly"],
    "algorithms": [],
    "asset_types": ["stock", "etf"],
    "scope": "all",
    "random_seed": 20260729,
}


def _load_yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _build_app(root: Path) -> QuantApp:
    """构造只读历史实验应用，不触发联网或正式报告写入。"""
    app = QuantApp.__new__(QuantApp)
    app.root = root
    app.data_cfg = _load_yaml(root / "configs" / "data.yaml")
    app.strategy_cfg = _load_yaml(root / "configs" / "strategy.yaml")
    app.risk_cfg = _load_yaml(root / "configs" / "risk.yaml")
    app.report_cfg = _load_yaml(root / "configs" / "report.yaml")
    app.cache_dir = root / app.data_cfg.get("cache_dir", "data/cache")
    app.report_dir = root / app.data_cfg.get("report_dir", "data/reports")
    app.db_path = root / "data" / "quant_data.sqlite"
    app.last_run_id = ""
    app.today = dt.date.today()
    # 活跃模型可能使用截点之后的数据训练；历史随机截点实验必须禁用它，
    # 机器学习模型改由自身的清除式时间序列验证评估，避免未来数据泄漏。
    app.ml_predictions_enabled = False
    app.ml_predictor = None
    return app


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _normalize_list(value, allowed: set[str], default: list[str]) -> list[str]:
    if isinstance(value, str):
        raw = [item.strip() for item in value.split(",")]
    elif isinstance(value, (list, tuple, set)):
        raw = [str(item).strip() for item in value]
    else:
        raw = []
    result = []
    for item in raw:
        key = item.lower()
        if key in allowed and key not in result:
            result.append(key)
    return result or list(default)


def normalize_historical_experiment_config(app: QuantApp, supplied: dict | None) -> dict:
    raw = {**DEFAULT_HISTORICAL_EXPERIMENT_CONFIG, **(supplied if isinstance(supplied, dict) else {})}
    catalog = app.recommendation_algorithm_catalog()
    profiles = {str(item["key"]): dict(item.get("parameters") or {}) for item in catalog.get("algorithms", [])}
    available_algorithms = [
        key for key, profile in profiles.items()
        if not bool(profile.get("ml_required", False)) and not bool(profile.get("cycle_required", False))
    ]
    explicitly_requested = raw.get("algorithms") if isinstance(raw.get("algorithms"), (list, tuple, set)) else []
    forbidden = [str(key) for key in explicitly_requested if bool(profiles.get(str(key), {}).get("ml_required", False))]
    if forbidden:
        raise ValueError(
            "纯机器学习算法不能直接使用已训练的活跃模型做历史随机截点测试，否则会泄漏未来数据；"
            f"请在机器学习训练中心查看清除式时序验证结果：{', '.join(forbidden)}"
        )
    requested_algorithms = _normalize_list(
        raw.get("algorithms"),
        set(available_algorithms),
        available_algorithms,
    )
    periods = _normalize_list(
        raw.get("periods"),
        set(EXPERIMENT_PERIOD_LABELS),
        list(EXPERIMENT_PERIOD_LABELS),
    )
    asset_types = _normalize_list(
        raw.get("asset_types"),
        set(EXPERIMENT_ASSET_LABELS),
        list(EXPERIMENT_ASSET_LABELS),
    )
    rounds = max(1, min(_as_int(raw.get("rounds"), 50), 500))
    training_days = max(120, min(_as_int(raw.get("training_trade_days"), 180), 260))
    stock_sample = max(0, _as_int(raw.get("stock_sample_size"), 100))
    etf_sample = max(0, _as_int(raw.get("etf_sample_size"), 30))
    seed = _as_int(raw.get("random_seed"), 20260729)
    scope = _normalize_scope(raw.get("scope", "all"))
    stocks, etfs = _universe(app, asset_types, scope)
    approximate_instruments = (
        min(stock_sample, len(stocks)) if stock_sample else len(stocks)
    ) + (
        min(etf_sample, len(etfs)) if etf_sample else len(etfs)
    )
    work_units = rounds * len(periods) * approximate_instruments
    if work_units > 300_000:
        raise ValueError("实验规模过大：随机轮数 × 周期数 × 每轮标的数不能超过 300,000；请减少轮数或每轮标的数量")
    return {
        "rounds": rounds,
        "training_trade_days": training_days,
        "stock_sample_size": stock_sample,
        "etf_sample_size": etf_sample,
        "periods": periods,
        "algorithms": requested_algorithms,
        "asset_types": asset_types,
        "scope": scope,
        "random_seed": seed,
        "estimated_work_units": work_units,
    }


def validate_historical_experiment_config(root: Path, supplied: dict | None = None) -> dict:
    return normalize_historical_experiment_config(_build_app(Path(root)), supplied)


def _history_path(root: Path, asset_type: str, symbol: str) -> Path:
    folder = "etf_hist" if asset_type == "etf" else "stock_hist"
    return root / "data" / "cache" / folder / f"{str(symbol).replace('.', '_')}.csv"


def _read_history(app: QuantApp, asset_type: str, symbol: str) -> pd.DataFrame:
    path = _history_path(app.root, asset_type, symbol)
    if not path.exists():
        return pd.DataFrame()
    try:
        return app._standardize_hist(pd.read_csv(path))
    except Exception:
        return pd.DataFrame()


def _universe(app: QuantApp, asset_types: list[str], scope: str) -> tuple[list[dict], list[dict]]:
    stocks: list[dict] = []
    etfs: list[dict] = []
    if "stock" in asset_types:
        frame = app._stock_universe_for_scope(scope)
        if not frame.empty:
            stocks = [
                {
                    "asset_type": "stock",
                    "symbol": str(row["symbol"]),
                    "name": str(row["name"]),
                    "industry": str(row.get("industry") or "未分类"),
                }
                for _, row in frame.iterrows()
            ]
    if "etf" in asset_types:
        frame = app._etf_universe()
        if not frame.empty:
            etfs = [
                {"asset_type": "etf", "symbol": str(row["symbol"]), "name": str(row["name"])}
                for _, row in frame.iterrows()
            ]
    return stocks, etfs


def _reference_calendar(app: QuantApp, stocks: list[dict], etfs: list[dict]) -> list[dt.date]:
    best: list[dt.date] = []
    for instrument in [*etfs[:20], *stocks[:40]]:
        history = _read_history(app, instrument["asset_type"], instrument["symbol"])
        if len(history) > len(best):
            best = history["trade_date"].tolist()
    return sorted(set(best))


def _sample_instruments(rng: random.Random, rows: list[dict], limit: int) -> list[dict]:
    if not rows or limit == 0 or limit >= len(rows):
        return list(rows)
    return rng.sample(rows, limit)


def _historical_concentrated_market(ranked: pd.DataFrame, period: str) -> dict:
    """用截点当日的个股广度估算市场开关，避免随机ETF子样本缺席。"""
    if ranked.empty:
        return {"regime": "历史数据不足", "position": 0.0, "reason": "截点无可用市场广度。"}
    close = pd.to_numeric(ranked.get("close"), errors="coerce")
    ma20 = pd.to_numeric(ranked.get("ma20"), errors="coerce")
    ma60 = pd.to_numeric(ranked.get("ma60"), errors="coerce")
    above20 = float((close > ma20).mean())
    above60 = float((close > ma60).mean())
    ret5 = float(pd.to_numeric(ranked.get("ret5"), errors="coerce").mean())
    ret20 = float(pd.to_numeric(ranked.get("ret20"), errors="coerce").mean())
    ret60 = float(pd.to_numeric(ranked.get("ret60"), errors="coerce").mean())
    drawdown = float(pd.to_numeric(ranked.get("drawdown120"), errors="coerce").mean())
    if period == "daily":
        if above20 >= 0.55 and ret5 > 0.01:
            return {"regime": "历史短线强势", "position": 1.0, "reason": "截点个股广度与5日动量同时走强。"}
        if above20 < 0.35 or ret5 < -0.015:
            return {"regime": "历史短线防守", "position": 0.20, "reason": "截点短线广度或动量转弱。"}
        return {"regime": "历史短线震荡", "position": 0.35, "reason": "截点短线广度中性。"}
    if period == "weekly":
        if above60 >= 0.55 and ret20 > 0.03:
            return {"regime": "历史周线强势", "position": 1.0, "reason": "截点周线广度与20日动量走强。"}
        if above60 < 0.40 or ret20 < -0.03:
            return {"regime": "历史周线偏弱", "position": 0.25, "reason": "截点周线广度或动量转弱。"}
        return {"regime": "历史周线轮动", "position": 0.40, "reason": "截点周线广度中性。"}
    if above60 >= 0.55 and ret60 > 0.05 and drawdown > -0.12:
        return {"regime": "历史月度强势", "position": 1.0, "reason": "截点中期广度、动量和回撤结构健康。"}
    if above60 < 0.35 or ret60 < -0.05 or drawdown < -0.18:
        return {"regime": "历史月度防守", "position": 0.25, "reason": "截点中期广度、动量或回撤转弱。"}
    return {"regime": "历史月度均衡", "position": 0.45, "reason": "截点中期广度中性。"}


def _safe_float(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except Exception:
        return None


def _metrics(frame: pd.DataFrame, minimum_samples: int = 5) -> dict:
    if frame.empty:
        return {
            "recommendation_count": 0,
            "filled_count": 0,
            "evaluated_count": 0,
            "open_count": 0,
            "not_filled_count": 0,
            "pending_count": 0,
            "no_data_count": 0,
            "fill_rate": None,
            "win_rate": None,
            "avg_return_pct": None,
            "median_return_pct": None,
            "profit_factor": None,
            "avg_max_gain_pct": None,
            "avg_max_drawdown_pct": None,
            "best_return_pct": None,
            "worst_return_pct": None,
            "ranking_score": None,
            "sample_sufficient": False,
        }
    statuses = frame.get("outcome_status", pd.Series("pending", index=frame.index)).fillna("pending").astype(str)
    evaluated = frame[(statuses == "evaluated") & pd.to_numeric(frame.get("return_pct"), errors="coerce").notna()].copy()
    returns = pd.to_numeric(evaluated.get("return_pct"), errors="coerce").dropna().astype(float)
    positive = returns[returns > 0]
    negative = returns[returns < 0]
    evaluated_count = int(len(returns))
    open_count = int((statuses == "open").sum())
    not_filled_count = int((statuses == "not_filled").sum())
    filled_count = evaluated_count + open_count
    resolved_entry = filled_count + not_filled_count
    fill_rate = 100.0 * filled_count / resolved_entry if resolved_entry else None
    win_rate = 100.0 * len(positive) / evaluated_count if evaluated_count else None
    avg_return = float(returns.mean()) if evaluated_count else None
    median_return = float(returns.median()) if evaluated_count else None
    if evaluated_count:
        if len(negative):
            profit_factor = float(positive.sum() / abs(negative.sum())) if len(positive) else 0.0
        elif len(positive):
            profit_factor = 99.0
        else:
            profit_factor = 0.0
    else:
        profit_factor = None
    gains = pd.to_numeric(evaluated.get("max_gain_pct"), errors="coerce").dropna()
    drawdowns = pd.to_numeric(evaluated.get("max_drawdown_pct"), errors="coerce").dropna()
    ranking_score = None
    if evaluated_count:
        confidence = min(1.0, math.sqrt(evaluated_count / max(1, minimum_samples)))
        quality = (
            float(avg_return) * 0.45
            + float(median_return) * 0.20
            + (float(win_rate) - 50.0) * 0.04
            + min(float(profit_factor or 0.0), 3.0) * 0.50
            - abs(float(drawdowns.mean()) if len(drawdowns) else 0.0) * 0.20
        )
        ranking_score = quality * confidence

    def rounded(value, digits=4):
        number = _safe_float(value)
        return round(number, digits) if number is not None else None

    return {
        "recommendation_count": int(len(frame)),
        "filled_count": filled_count,
        "evaluated_count": evaluated_count,
        "open_count": open_count,
        "not_filled_count": not_filled_count,
        "pending_count": int((statuses == "pending").sum()),
        "no_data_count": int((statuses == "no_data").sum()),
        "fill_rate": rounded(fill_rate, 2),
        "win_rate": rounded(win_rate, 2),
        "avg_return_pct": rounded(avg_return),
        "median_return_pct": rounded(median_return),
        "profit_factor": rounded(profit_factor),
        "avg_max_gain_pct": rounded(gains.mean() if len(gains) else None),
        "avg_max_drawdown_pct": rounded(drawdowns.mean() if len(drawdowns) else None),
        "best_return_pct": rounded(returns.max() if evaluated_count else None),
        "worst_return_pct": rounded(returns.min() if evaluated_count else None),
        "ranking_score": rounded(ranking_score),
        "sample_sufficient": evaluated_count >= minimum_samples,
    }


def _round_summaries(meta: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, item in meta.iterrows():
        if trades.empty:
            subset = pd.DataFrame()
        else:
            subset = trades[
                (trades["round_index"] == item["round_index"])
                & (trades["period"] == item["period"])
                & (trades["algorithm_key"] == item["algorithm_key"])
            ]
        row = item.to_dict()
        row.update(_metrics(subset))
        rows.append(row)
    return pd.DataFrame(rows)


def _ranking_rows(
    trades: pd.DataFrame,
    round_summary: pd.DataFrame,
    algorithm_profiles: dict[str, dict],
) -> pd.DataFrame:
    rows = []
    for key, profile in algorithm_profiles.items():
        subset = trades[trades["algorithm_key"] == key] if not trades.empty else pd.DataFrame()
        rounds = round_summary[round_summary["algorithm_key"] == key]
        metrics = _metrics(subset)
        returns = pd.to_numeric(rounds.get("avg_return_pct"), errors="coerce").dropna()
        profitable_rate = 100.0 * float((returns > 0).mean()) if len(returns) else None
        round_std = float(returns.std(ddof=0)) if len(returns) else None
        base_score = _safe_float(metrics.get("ranking_score"))
        comparison_score = None
        if base_score is not None:
            comparison_score = base_score
            if profitable_rate is not None:
                comparison_score += (profitable_rate - 50.0) * 0.02
            if round_std is not None:
                comparison_score -= round_std * 0.10
        row = {
            "algorithm_key": key,
            "algorithm_label": str(profile.get("label", key)),
            "algorithm_version": str(profile.get("version", "1.0")),
            "tested_cases": int(len(rounds)),
            "cases_with_recommendations": int((pd.to_numeric(rounds.get("recommendation_count"), errors="coerce").fillna(0) > 0).sum()),
            "cases_with_evaluated_trades": int(len(returns)),
            "profitable_case_rate": round(profitable_rate, 2) if profitable_rate is not None else None,
            "avg_case_return_pct": round(float(returns.mean()), 4) if len(returns) else None,
            "case_return_std_pct": round(round_std, 4) if round_std is not None else None,
            "best_case_return_pct": round(float(returns.max()), 4) if len(returns) else None,
            "worst_case_return_pct": round(float(returns.min()), 4) if len(returns) else None,
            "comparison_score": round(comparison_score, 4) if comparison_score is not None else None,
            **metrics,
        }
        rows.append(row)
    rows.sort(key=lambda row: (
        row["comparison_score"] is not None,
        row["comparison_score"] if row["comparison_score"] is not None else -1e12,
        row["evaluated_count"],
    ), reverse=True)
    rank = 0
    for row in rows:
        if row["evaluated_count"]:
            rank += 1
            row["rank"] = rank
        else:
            row["rank"] = None
    return pd.DataFrame(rows)


def _group_ranking(trades: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for keys, subset in trades.groupby(group_columns, dropna=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, key_values))
        row.update(_metrics(subset))
        rows.append(row)
    return pd.DataFrame(rows)


def _pairwise_comparison(round_summary: pd.DataFrame, algorithm_profiles: dict[str, dict]) -> pd.DataFrame:
    algorithms = list(algorithm_profiles)
    rows = []
    for left_index, left_key in enumerate(algorithms):
        for right_key in algorithms[left_index + 1:]:
            left = round_summary[round_summary["algorithm_key"] == left_key][
                ["round_index", "period", "avg_return_pct"]
            ].rename(columns={"avg_return_pct": "left_return"})
            right = round_summary[round_summary["algorithm_key"] == right_key][
                ["round_index", "period", "avg_return_pct"]
            ].rename(columns={"avg_return_pct": "right_return"})
            matched = left.merge(right, on=["round_index", "period"], how="inner")
            matched["left_return"] = pd.to_numeric(matched["left_return"], errors="coerce")
            matched["right_return"] = pd.to_numeric(matched["right_return"], errors="coerce")
            matched = matched.dropna(subset=["left_return", "right_return"])
            differences = matched["left_return"] - matched["right_return"]
            left_wins = int((differences > 1e-9).sum())
            right_wins = int((differences < -1e-9).sum())
            ties = int(len(matched) - left_wins - right_wins)
            if left_wins > right_wins:
                winner = left_key
            elif right_wins > left_wins:
                winner = right_key
            else:
                winner = "tie"
            rows.append({
                "left_algorithm": left_key,
                "left_label": str(algorithm_profiles[left_key].get("label", left_key)),
                "right_algorithm": right_key,
                "right_label": str(algorithm_profiles[right_key].get("label", right_key)),
                "matched_cases": int(len(matched)),
                "left_wins": left_wins,
                "ties": ties,
                "right_wins": right_wins,
                "left_win_rate": round(100.0 * left_wins / len(matched), 2) if len(matched) else None,
                "right_win_rate": round(100.0 * right_wins / len(matched), 2) if len(matched) else None,
                "avg_return_difference_pct": round(float(differences.mean()), 4) if len(matched) else None,
                "winner": winner,
                "winner_label": "持平" if winner == "tie" else str(algorithm_profiles[winner].get("label", winner)),
            })
    return pd.DataFrame(rows)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
        return None
    return value


def _records(frame: pd.DataFrame) -> list[dict]:
    return _json_safe(frame.to_dict("records")) if not frame.empty else []


def _markdown_report(summary: dict) -> str:
    config = summary["config"]
    lines = [
        "# 星枢量化历史随机截点盲测报告",
        "",
        f"- 实验编号：{summary['experiment_id']}",
        f"- 创建时间：{summary['created_at']}",
        f"- 随机截点：{summary['completed_rounds']} 轮",
        f"- 训练窗口：每个截点之前最多 {config['training_trade_days']} 个交易日",
        f"- 测试周期：{'、'.join(EXPERIMENT_PERIOD_LABELS[item] for item in config['periods'])}",
        f"- 市场范围：{_scope_label(config['scope'])}",
        f"- 算法：{'、'.join(item['algorithm_label'] for item in summary['algorithm_ranking'])}",
        f"- 明细推荐：{summary['trade_count']} 条；已完成交易：{summary['evaluated_trade_count']} 条",
        "",
        "## 防止未来数据泄漏的方法",
        "",
        "- 每轮先随机选一个历史交易日作为截点，均线、动量、RSI、ATR、波动率和推荐点位只使用截点当日及以前的数据。",
        "- 同一截点之后的数据在生成推荐时不可见，仅在推荐完成后用于判断买入成交、止损、预测卖出点和到期退出。",
        "- 所有算法共享相同截点、相同标的样本和相同基础候选，算法差异只来自各自的过滤与加权参数。",
        "- 收益已扣除当前回测配置中的佣金、滑点和股票印花税。",
        "- 当前使用的是现有规则算法，不是拟合型机器学习；这里的“训练窗口”指历史特征计算窗口。",
        "",
        "## 算法综合排名",
        "",
        "| 排名 | 算法 | 完成交易 | 平均净收益 | 中位收益 | 胜率 | 盈利截点率 | 截点波动 | 最大回撤 | 综合分 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["algorithm_ranking"]:
        lines.append(
            f"| {row.get('rank') or '-'} | {row['algorithm_label']} v{row['algorithm_version']} | {row['evaluated_count']} | "
            f"{row.get('avg_return_pct') if row.get('avg_return_pct') is not None else '-'}% | "
            f"{row.get('median_return_pct') if row.get('median_return_pct') is not None else '-'}% | "
            f"{row.get('win_rate') if row.get('win_rate') is not None else '-'}% | "
            f"{row.get('profitable_case_rate') if row.get('profitable_case_rate') is not None else '-'}% | "
            f"{row.get('case_return_std_pct') if row.get('case_return_std_pct') is not None else '-'}% | "
            f"{row.get('avg_max_drawdown_pct') if row.get('avg_max_drawdown_pct') is not None else '-'}% | "
            f"{row.get('comparison_score') if row.get('comparison_score') is not None else '-'} |"
        )
    lines.extend([
        "",
        "## 算法两两对比",
        "",
        "| 算法 A | 算法 B | 同期样本 | A 胜 | 持平 | B 胜 | 平均收益差(A-B) | 优胜算法 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for row in summary["pairwise_comparison"]:
        difference = row.get("avg_return_difference_pct")
        lines.append(
            f"| {row['left_label']} | {row['right_label']} | {row['matched_cases']} | {row['left_wins']} | {row['ties']} | "
            f"{row['right_wins']} | {difference if difference is not None else '-'}% | {row['winner_label']} |"
        )
    lines.extend([
        "",
        "## 结果文件",
        "",
    ])
    for label, path in summary["files"].items():
        lines.append(f"- {label}: `{path}`")
    lines.extend([
        "",
        "## 使用限制",
        "",
        "- 股票与 ETF 样本来自当前本地名单，因此存在当前成分股/存续标的带来的幸存者偏差。",
        "- 本地历史行情统一从 2019-01-01 起请求；上市较晚的标的从数据源可得的首个真实交易日开始，结论仍不代表未来收益保证。",
        "- 随机截点可能处于不同市场环境，应结合盈利截点率、收益标准差和最大回撤，而不只看平均收益。",
        "",
    ])
    return "\n".join(lines)


def run_historical_experiment(
    root: Path,
    supplied_config: dict | None = None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    root = Path(root)
    app = _build_app(root)
    config = normalize_historical_experiment_config(app, supplied_config)
    catalog = app.recommendation_algorithm_catalog()
    catalog_map = {str(item["key"]): dict(item.get("parameters") or {}) for item in catalog.get("algorithms", [])}
    algorithm_profiles = {key: catalog_map[key] for key in config["algorithms"]}
    stocks, etfs = _universe(app, config["asset_types"], config["scope"])
    if not stocks and not etfs:
        raise ValueError("当前范围没有可用于历史实验的股票或 ETF")
    calendar = _reference_calendar(app, stocks, etfs)
    future_days = max(EXPERIMENT_FUTURE_TRADE_DAYS[period] for period in config["periods"])
    first_index = config["training_trade_days"] - 1
    last_index = len(calendar) - future_days - 1
    if last_index < first_index:
        raise ValueError(
            f"历史行情不足：至少需要 {config['training_trade_days'] + future_days} 个交易日，当前参考日历只有 {len(calendar)} 个"
        )
    candidate_cutoffs = calendar[first_index:last_index + 1]
    rng = random.Random(config["random_seed"])
    if config["rounds"] <= len(candidate_cutoffs):
        cutoffs = rng.sample(candidate_cutoffs, config["rounds"])
    else:
        cutoffs = list(candidate_cutoffs)
        cutoffs.extend(rng.choices(candidate_cutoffs, k=config["rounds"] - len(candidate_cutoffs)))
        rng.shuffle(cutoffs)

    created_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    experiment_id = f"walk_forward_{pd.Timestamp.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    output_dir = root / "data" / "historical_experiments" / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)
    config_snapshot = {
        "experiment": config,
        "strategy": app.strategy_cfg,
        "risk": app.risk_cfg,
        "report": app.report_cfg,
        "backtest": load_backtest_config(root),
    }
    config_hash = hashlib.sha256(json.dumps(config_snapshot, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    (output_dir / "config.json").write_text(
        json.dumps(_json_safe(config_snapshot), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if progress:
        progress({
            "phase": "running",
            "message": f"已准备 {len(candidate_cutoffs)} 个可用历史截点，开始 {len(cutoffs)} 轮盲测",
            "percent": 1.0,
            "experiment_id": experiment_id,
            "output_dir": str(output_dir),
        })

    backtest_cfg = load_backtest_config(root)
    history_cache: dict[tuple[str, str], pd.DataFrame] = {}
    trade_rows: list[dict] = []
    meta_rows: list[dict] = []
    total_steps = max(1, len(cutoffs) * len(config["periods"]))
    completed_steps = 0

    def history_for(instrument: dict) -> pd.DataFrame:
        key = (instrument["asset_type"], instrument["symbol"])
        if key not in history_cache:
            history_cache[key] = _read_history(app, *key)
        return history_cache[key]

    for round_index, cutoff in enumerate(cutoffs, start=1):
        round_stocks = _sample_instruments(rng, stocks, config["stock_sample_size"])
        round_etfs = _sample_instruments(rng, etfs, config["etf_sample_size"])
        instruments = [*round_stocks, *round_etfs]
        for period in config["periods"]:
            base_signals = []
            multi_timeframe_stock_records = []
            multi_timeframe_etf_records = []
            training_bounds: dict[tuple[str, str], tuple[str, str, int]] = {}
            for instrument in instruments:
                history = history_for(instrument)
                if history.empty:
                    continue
                training = history[history["trade_date"] <= cutoff].tail(config["training_trade_days"]).copy()
                if len(training) < 120:
                    continue
                training_bounds[(instrument["asset_type"], instrument["symbol"])] = (
                    training["trade_date"].min().isoformat(),
                    training["trade_date"].max().isoformat(),
                    int(len(training)),
                )
                if instrument["asset_type"] == "stock":
                    signals = app._score_stock_for_period(instrument["symbol"], instrument["name"], training, period)
                    multi_timeframe_stock_records.append({
                        "symbol": instrument["symbol"],
                        "name": instrument["name"],
                        "industry": instrument.get("industry", "未分类"),
                        "history": training,
                    })
                else:
                    signals = app._score_etf_for_period(instrument["symbol"], instrument["name"], training, period)
                    multi_timeframe_etf_records.append({
                        "symbol": instrument["symbol"],
                        "name": instrument["name"],
                        "history": training,
                    })
                base_signals.extend(signals)
            base_signals.sort(key=lambda item: (item.score, item.symbol), reverse=True)
            multi_timeframe_signals = None
            concentrated_signals = None
            period_date_window = _report_date_window(app.report_cfg, cutoff, period)
            case_id = f"R{round_index:04d}-{cutoff.isoformat()}-{period}"
            for algorithm_key, profile in algorithm_profiles.items():
                algorithm_base_signals = base_signals
                if algorithm_key == "multi_timeframe_rotation":
                    if multi_timeframe_signals is None:
                        stock_rows, etf_rows, market = app._score_multi_timeframe_history_records(
                            period,
                            multi_timeframe_stock_records,
                            multi_timeframe_etf_records,
                        )
                        multi_timeframe_signals = sorted(
                            [*etf_rows, *stock_rows],
                            key=lambda item: (item.score, item.symbol),
                            reverse=True,
                        )
                        app._recommendation_market_context = market
                    algorithm_base_signals = multi_timeframe_signals
                elif algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY:
                    if concentrated_signals is None:
                        if multi_timeframe_signals is None:
                            stock_rows, etf_rows, market = app._score_multi_timeframe_history_records(
                                period,
                                multi_timeframe_stock_records,
                                multi_timeframe_etf_records,
                            )
                            multi_timeframe_signals = sorted(
                                [*etf_rows, *stock_rows],
                                key=lambda item: (item.score, item.symbol),
                                reverse=True,
                            )
                        ranked = rank_stock_records(
                            multi_timeframe_stock_records,
                            app.strategy_cfg.get("multi_timeframe_rotation", {}),
                        )
                        factor_rows = {
                            str(row.get("symbol") or ""): row.to_dict()
                            for _, row in ranked.iterrows()
                        } if not ranked.empty else {}
                        market = _historical_concentrated_market(ranked, period)
                        concentrated_signals, _runtime = select_concentrated_signals(
                            app._concentrated_candidate_signals(period, ranked),
                            period,
                            {},
                            factor_rows,
                            market,
                            app.strategy_cfg.get("concentrated_fusion", {}),
                        )
                    algorithm_base_signals = app._concentrated_candidate_signals(period, ranked)
                    selected = concentrated_signals
                    app._recommendation_market_context = market
                else:
                    app._recommendation_market_context = {}
                # 新单吊只有一个短中期交易事件；周报/月报是观察频率，不应把目标
                # 延迟到旧月度窗口的第20个交易日才开始生效。
                date_window = (
                    _report_date_window(app.report_cfg, cutoff, "daily")
                    if algorithm_key == CONCENTRATED_FUSION_ALGORITHM_KEY
                    else period_date_window
                )
                if algorithm_key != CONCENTRATED_FUSION_ALGORITHM_KEY:
                    _, _, selected = app._apply_recommendation_algorithm(algorithm_base_signals, period, algorithm_key)
                meta_rows.append({
                    "experiment_id": experiment_id,
                    "case_id": case_id,
                    "round_index": round_index,
                    "cutoff_date": cutoff.isoformat(),
                    "period": period,
                    "period_label": EXPERIMENT_PERIOD_LABELS[period],
                    "algorithm_key": algorithm_key,
                    "algorithm_label": str(profile.get("label", algorithm_key)),
                    "algorithm_version": str(profile.get("version", "1.0")),
                    "sampled_stock_count": len(round_stocks),
                    "sampled_etf_count": len(round_etfs),
                    "base_candidate_count": len(algorithm_base_signals),
                    "selected_recommendation_count": len(selected),
                })
                for rank, signal in enumerate(selected, start=1):
                    full_history = history_cache.get((signal.asset_type, signal.symbol), pd.DataFrame())
                    bounds = training_bounds.get((signal.asset_type, signal.symbol), (None, None, 0))
                    item = {
                        **signal.__dict__,
                        "buy_start": date_window["buy_start"],
                        "buy_end": date_window["buy_end"],
                        "sell_start": date_window["sell_start"],
                        "sell_end": date_window["sell_end"],
                    }
                    as_of = full_history["trade_date"].max() if not full_history.empty else cutoff
                    result = evaluate_recommendation(item, full_history, as_of, backtest_cfg)
                    future = full_history[full_history["trade_date"] > cutoff] if not full_history.empty else pd.DataFrame()
                    trade_rows.append({
                        "experiment_id": experiment_id,
                        "case_id": case_id,
                        "round_index": round_index,
                        "cutoff_date": cutoff.isoformat(),
                        "training_start": bounds[0],
                        "training_end": bounds[1],
                        "training_rows": bounds[2],
                        "future_first_date": future["trade_date"].min().isoformat() if not future.empty else None,
                        "future_last_date": future["trade_date"].max().isoformat() if not future.empty else None,
                        "period": period,
                        "period_label": EXPERIMENT_PERIOD_LABELS[period],
                        "algorithm_key": algorithm_key,
                        "algorithm_label": str(profile.get("label", algorithm_key)),
                        "algorithm_version": str(profile.get("version", "1.0")),
                        "rank": rank,
                        "symbol": signal.symbol,
                        "name": signal.name,
                        "asset_type": signal.asset_type,
                        "asset_type_label": EXPERIMENT_ASSET_LABELS.get(signal.asset_type, signal.asset_type),
                        "strategy_name": signal.strategy_name,
                        "signal_type": signal.signal_type,
                        "base_score": signal.base_score,
                        "algorithm_score": signal.score,
                        "entry_price": signal.entry_price,
                        "predicted_sell_price": signal.predicted_sell_price,
                        "invalid_price": signal.invalid_price,
                        "stop_loss": signal.stop_loss,
                        "buy_start": date_window["buy_start"],
                        "buy_end": date_window["buy_end"],
                        "sell_start": date_window["sell_start"],
                        "sell_end": date_window["sell_end"],
                        **result,
                    })
            completed_steps += 1
            if progress:
                progress({
                    "phase": "running",
                    "message": f"第 {round_index}/{len(cutoffs)} 轮 · {cutoff.isoformat()} · {EXPERIMENT_PERIOD_LABELS[period]} 已完成",
                    "percent": round(2.0 + completed_steps / total_steps * 88.0, 2),
                    "experiment_id": experiment_id,
                    "round_index": round_index,
                    "rounds": len(cutoffs),
                    "cutoff_date": cutoff.isoformat(),
                    "period": period,
                    "trade_count": len(trade_rows),
                    "output_dir": str(output_dir),
                })

    trades = pd.DataFrame(trade_rows)
    meta = pd.DataFrame(meta_rows)
    round_summary = _round_summaries(meta, trades)
    ranking = _ranking_rows(trades, round_summary, algorithm_profiles)
    pairwise = _pairwise_comparison(round_summary, algorithm_profiles)
    period_ranking = _group_ranking(trades, ["algorithm_key", "algorithm_label", "algorithm_version", "period", "period_label"])
    asset_ranking = _group_ranking(trades, ["algorithm_key", "algorithm_label", "algorithm_version", "asset_type", "asset_type_label"])
    if not period_ranking.empty:
        period_ranking = period_ranking.sort_values(["period", "ranking_score"], ascending=[True, False])
    if not asset_ranking.empty:
        asset_ranking = asset_ranking.sort_values(["asset_type", "ranking_score"], ascending=[True, False])

    files = {
        "中文报告": (output_dir / "历史盲测报告.md").relative_to(root).as_posix(),
        "算法排名": (output_dir / "algorithm_ranking.csv").relative_to(root).as_posix(),
        "算法两两对比": (output_dir / "pairwise_comparison.csv").relative_to(root).as_posix(),
        "每轮汇总": (output_dir / "round_results.csv").relative_to(root).as_posix(),
        "逐笔结果": (output_dir / "trade_results.csv").relative_to(root).as_posix(),
        "周期排名": (output_dir / "period_ranking.csv").relative_to(root).as_posix(),
        "标的类型排名": (output_dir / "asset_ranking.csv").relative_to(root).as_posix(),
        "参数快照": (output_dir / "config.json").relative_to(root).as_posix(),
        "汇总数据": (output_dir / "summary.json").relative_to(root).as_posix(),
    }
    summary = {
        "ok": True,
        "experiment_id": experiment_id,
        "created_at": created_at,
        "completed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "complete",
        "config_hash": config_hash,
        "config_hash_short": config_hash[:12],
        "config": config,
        "available_cutoff_count": len(candidate_cutoffs),
        "completed_rounds": len(cutoffs),
        "cutoff_min": min(cutoffs).isoformat(),
        "cutoff_max": max(cutoffs).isoformat(),
        "history_data_through": calendar[-1].isoformat(),
        "stock_universe_count": len(stocks),
        "etf_universe_count": len(etfs),
        "trade_count": int(len(trades)),
        "evaluated_trade_count": int((trades.get("outcome_status", pd.Series(dtype=str)) == "evaluated").sum()) if not trades.empty else 0,
        "output_dir": str(output_dir),
        "output_dir_relative": output_dir.relative_to(root).as_posix(),
        "files": files,
        "algorithm_ranking": _records(ranking),
        "pairwise_comparison": _records(pairwise),
        "period_ranking": _records(period_ranking),
        "asset_ranking": _records(asset_ranking),
        "methodology": {
            "lookahead_prevention": "推荐只读取 cutoff_date 及以前的数据；未来数据仅用于推荐完成后的成交和收益结算。",
            "same_case_comparison": "所有算法共享相同随机截点、标的样本和基础候选。",
            "training_definition": "现有算法为规则模型，训练窗口表示计算历史技术特征的窗口，并非拟合机器学习参数。",
            "transaction_costs": backtest_cfg,
            "limitations": [
                "当前本地名单会带来幸存者偏差。",
                "历史行情统一从 2019-01-01 起请求；上市较晚标的仅包含上市后的真实交易日。",
                "结果只用于算法筛选与调参，不代表未来收益保证。",
            ],
        },
    }
    if progress:
        progress({
            "phase": "saving",
            "message": "盲测完成，正在保存逐笔结果、算法排名和中文报告",
            "percent": 92.0,
            "experiment_id": experiment_id,
            "trade_count": len(trades),
            "output_dir": str(output_dir),
        })
    ranking.to_csv(output_dir / "algorithm_ranking.csv", index=False, encoding="utf-8-sig")
    pairwise.to_csv(output_dir / "pairwise_comparison.csv", index=False, encoding="utf-8-sig")
    round_summary.to_csv(output_dir / "round_results.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(output_dir / "trade_results.csv", index=False, encoding="utf-8-sig")
    period_ranking.to_csv(output_dir / "period_ranking.csv", index=False, encoding="utf-8-sig")
    asset_ranking.to_csv(output_dir / "asset_ranking.csv", index=False, encoding="utf-8-sig")
    (output_dir / "历史盲测报告.md").write_text(_markdown_report(summary), encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(_json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if progress:
        progress({
            "phase": "complete",
            "message": f"历史盲测完成：{len(cutoffs)} 轮，{len(trades)} 条推荐结果已保存",
            "percent": 100.0,
            "experiment_id": experiment_id,
            "trade_count": len(trades),
            "output_dir": str(output_dir),
        })
    return _json_safe(summary)


def list_historical_experiments(root: Path, limit: int = 20) -> list[dict]:
    base = Path(root) / "data" / "historical_experiments"
    if not base.exists():
        return []
    rows = []
    for path in sorted(base.glob("*/summary.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append({
            "experiment_id": summary.get("experiment_id", path.parent.name),
            "created_at": summary.get("created_at"),
            "completed_at": summary.get("completed_at"),
            "status": summary.get("status", "complete"),
            "completed_rounds": summary.get("completed_rounds", 0),
            "trade_count": summary.get("trade_count", 0),
            "evaluated_trade_count": summary.get("evaluated_trade_count", 0),
            "cutoff_min": summary.get("cutoff_min"),
            "cutoff_max": summary.get("cutoff_max"),
            "output_dir": summary.get("output_dir"),
            "output_dir_relative": summary.get("output_dir_relative"),
            "winner": (summary.get("algorithm_ranking") or [{}])[0].get("algorithm_label"),
            "winner_key": (summary.get("algorithm_ranking") or [{}])[0].get("algorithm_key"),
            "winner_score": (summary.get("algorithm_ranking") or [{}])[0].get("comparison_score"),
            "report_path": (summary.get("files") or {}).get("中文报告"),
            "config": summary.get("config", {}),
        })
        if len(rows) >= max(1, min(int(limit or 20), 100)):
            break
    return rows


def load_historical_experiment(root: Path, experiment_id: str) -> dict | None:
    identifier = str(experiment_id or "").strip()
    if not identifier or any(part in identifier for part in ["/", "\\", ".."]):
        return None
    path = Path(root) / "data" / "historical_experiments" / identifier / "summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
