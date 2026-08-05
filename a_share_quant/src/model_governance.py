"""生产模型治理：真实校准、影子评估和 Champion/Challenger 晋级。"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from src.ml_engine import ensure_ml_schema, load_ml_config, sync_ml_prediction_outcomes


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _summary(rows: list[sqlite3.Row], probability_key: str = "win_probability") -> dict:
    completed = [row for row in rows if row["actual_return_pct"] is not None]
    returns = [_number(row["actual_return_pct"]) for row in completed]
    wins = [value > 0 for value in returns]
    probabilities = [
        max(0.0, min(1.0, _number(row[probability_key], 0.5))) for row in completed
    ]
    brier = (
        sum((probability - (1.0 if win else 0.0)) ** 2 for probability, win in zip(probabilities, wins))
        / len(completed)
        if completed else None
    )
    bins = []
    ece = 0.0
    for lower_index in range(10):
        lower = lower_index / 10
        upper = (lower_index + 1) / 10
        indices = [
            index for index, probability in enumerate(probabilities)
            if lower <= probability <= upper and (lower_index == 9 or probability < upper)
        ]
        if not indices:
            continue
        predicted = sum(probabilities[index] for index in indices) / len(indices)
        actual = sum(1.0 if wins[index] else 0.0 for index in indices) / len(indices)
        ece += abs(predicted - actual) * len(indices) / len(completed)
        bins.append({
            "range": f"{lower:.0%}–{upper:.0%}",
            "count": len(indices),
            "predicted_probability": round(predicted, 6),
            "actual_win_rate": round(actual, 6),
        })
    dates = {str(row["report_date"]) for row in completed}
    return {
        "completed": len(completed),
        "days": len(dates),
        "average_return_pct": round(sum(returns) / len(returns), 6) if returns else None,
        "win_rate": round(sum(wins) / len(wins), 6) if wins else None,
        "brier_score": round(brier, 6) if brier is not None else None,
        "ece": round(ece, 6) if completed else None,
        "reliability_bins": bins,
    }


def _rank_ic(rows: list[sqlite3.Row]) -> dict:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        if row["actual_return_pct"] is None or row["expected_return_pct"] is None:
            continue
        grouped.setdefault(str(row["report_date"]), []).append(
            (_number(row["expected_return_pct"]), _number(row["actual_return_pct"]))
        )
    values = []
    for pairs in grouped.values():
        if len(pairs) < 3:
            continue
        predicted = [pair[0] for pair in pairs]
        actual = [pair[1] for pair in pairs]
        predicted_rank = {value: index for index, value in enumerate(sorted(set(predicted)))}
        actual_rank = {value: index for index, value in enumerate(sorted(set(actual)))}
        left = [predicted_rank[value] for value in predicted]
        right = [actual_rank[value] for value in actual]
        left_mean, right_mean = sum(left) / len(left), sum(right) / len(right)
        numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
        denominator = math.sqrt(
            sum((a - left_mean) ** 2 for a in left) * sum((b - right_mean) ** 2 for b in right)
        )
        if denominator:
            values.append(numerator / denominator)
    return {
        "evaluated_days": len(values),
        "rank_ic": round(sum(values) / len(values), 6) if values else None,
    }


def model_governance_payload(root: Path, db_path: Path) -> dict:
    config = load_ml_config(root)
    model_dir = root / "data" / "ml_models"
    active = _read_json(model_dir / "active_manifest.json")
    challenger = _read_json(model_dir / "challenger_manifest.json")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        ensure_ml_schema(conn)
        sync_ml_prediction_outcomes(conn)
        active_rows = conn.execute("""
            SELECT report_date, expected_return_pct, win_probability, actual_return_pct
            FROM ml_prediction_log
            WHERE actual_return_pct IS NOT NULL
            ORDER BY report_date DESC
        """).fetchall()
        challenger_id = str(challenger.get("training_run_id") or "")
        shadow_rows = conn.execute("""
            SELECT report_date, expected_return_pct, win_probability,
                   meta_trade_probability, actual_return_pct, would_trade
            FROM ml_shadow_predictions
            WHERE challenger_training_run_id = ? AND actual_return_pct IS NOT NULL
            ORDER BY report_date DESC
        """, (challenger_id,)).fetchall() if challenger_id else []
        shadow_trade_rows = [row for row in shadow_rows if int(row["would_trade"] or 0) == 1]
        paired_active_rows = conn.execute("""
            SELECT p.report_date, p.expected_return_pct, p.win_probability,
                   p.actual_return_pct
            FROM ml_prediction_log p
            JOIN ml_shadow_predictions s
              ON s.recommendation_run_id = p.recommendation_run_id
             AND s.rank = p.rank
            WHERE s.challenger_training_run_id = ? AND s.would_trade = 1
              AND p.actual_return_pct IS NOT NULL
            ORDER BY p.report_date DESC
        """, (challenger_id,)).fetchall() if challenger_id else []
        counters = conn.execute("""
            SELECT
                SUM(CASE WHEN ml_meta_label_available = 1 AND ml_trade_decision NOT LIKE '拒绝%' THEN 1 ELSE 0 END),
                SUM(CASE WHEN ml_meta_label_available = 1 AND ml_trade_decision LIKE '拒绝%' THEN 1 ELSE 0 END),
                SUM(CASE WHEN ml_uncertainty_rejected = 1 THEN 1 ELSE 0 END)
            FROM recommendation_items
        """).fetchone()
        run_columns = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(recommendation_runs)").fetchall()
        }
        runtime_rows = conn.execute("""
            SELECT algorithm_config FROM recommendation_runs
            WHERE status = 'complete' AND algorithm_config IS NOT NULL
        """).fetchall() if "algorithm_config" in run_columns else []
        regime = conn.execute("""
            SELECT report_date, market_regime, market_position
            FROM recommendation_runs WHERE status = 'complete'
            ORDER BY created_at DESC LIMIT 1
        """).fetchone()

    calibration_summary = _summary(active_rows)
    # 有挑战者时只比较双方共同经历的同一批信号，避免历史阶段差异造成虚假优势。
    active_summary = _summary(paired_active_rows if challenger_id else active_rows)
    challenger_summary = _summary(shadow_trade_rows, "meta_trade_probability")
    thresholds = {
        "completed": int(config["shadow_min_completed"]),
        "days": int(config["shadow_min_days"]),
        "excess_return_pct": _number(config["shadow_min_excess_return_pct"]),
        "win_rate_improvement": _number(config["shadow_min_win_rate_improvement"]),
    }
    reasons = []
    if not challenger:
        reasons.append("当前没有挑战者；下一次训练会先进入影子组合。")
    if challenger_summary["completed"] < thresholds["completed"]:
        reasons.append(f"完成交易 {challenger_summary['completed']} 笔，未达到 {thresholds['completed']} 笔。")
    if challenger_summary["days"] < thresholds["days"]:
        reasons.append(f"覆盖 {challenger_summary['days']} 个交易日，未达到 {thresholds['days']} 日。")
    active_return = active_summary["average_return_pct"]
    challenger_return = challenger_summary["average_return_pct"]
    return_edge = None if active_return is None or challenger_return is None else challenger_return - active_return
    if return_edge is None or return_edge < thresholds["excess_return_pct"]:
        reasons.append(f"平均净收益优势尚未达到 {thresholds['excess_return_pct']:.2f} 个百分点。")
    active_win = active_summary["win_rate"]
    challenger_win = challenger_summary["win_rate"]
    win_edge = None if active_win is None or challenger_win is None else challenger_win - active_win
    if win_edge is None or win_edge < thresholds["win_rate_improvement"]:
        reasons.append(f"胜率优势尚未达到 {thresholds['win_rate_improvement']:.1%}。")
    eligible = bool(challenger) and not reasons

    regime_text = str(regime["market_regime"] if regime else "暂无市场状态")
    lower_regime = regime_text.lower()
    if any(token in lower_regime for token in ("偏多", "可交易", "strong", "trend")):
        regime_bucket, route = "趋势市", "趋势触发、趋势延续优先"
    elif any(token in lower_regime for token in ("偏弱", "防守", "下跌", "weak", "bear")):
        regime_bucket, route = "下跌市", "ETF防守与低仓位优先"
    else:
        regime_bucket, route = "震荡市", "低吸、轮动与核心配置优先"

    runtime_counts = {
        "meta_passed": 0, "meta_rejected": 0, "uncertainty_rejected": 0,
        "cross_sectional_ranked": 0,
    }
    runtime_available = False
    for runtime_row in runtime_rows:
        try:
            profile = json.loads(runtime_row[0] or "{}")
            runtime = profile.get("ml_runtime") or {}
        except Exception:
            runtime = {}
        if "meta_rejected_count" not in runtime:
            continue
        runtime_available = True
        runtime_counts["meta_passed"] += int(runtime.get("meta_passed_count") or 0)
        runtime_counts["meta_rejected"] += int(runtime.get("meta_rejected_count") or 0)
        runtime_counts["uncertainty_rejected"] += int(runtime.get("uncertainty_rejected_count") or 0)
        runtime_counts["cross_sectional_ranked"] += int(runtime.get("cross_sectional_ranked_count") or 0)

    capabilities = [
        ("cross_sectional", "横截面排序", bool(config["cross_sectional_enabled"]), "同日比较强弱，优先选择排名靠前的标的"),
        ("regime", "市场状态路由", True, f"当前识别为{regime_bucket}，{route}"),
        ("meta_label", "Meta-labeling", bool(config["meta_label_enabled"]), "规则先找机会，机器学习再判断是否值得交易"),
        ("calibration", "概率校准", True, "用真实结果检查预测概率是否可信"),
        ("uncertainty", "不确定性拒绝", bool(config["uncertainty_rejection_enabled"]), "置信度不足或分歧过大时自动放弃"),
        ("portfolio", "组合级优化", True, "同时考虑收益、波动、相关性、成本与硬风控"),
        ("champion", "Champion/Challenger", True, "新模型先跑影子组合，达标后才允许晋级"),
    ]
    return {
        "ok": True,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "capabilities": [
            {"key": key, "label": label, "enabled": enabled, "description": description}
            for key, label, enabled, description in capabilities
        ],
        "market_regime": {
            "raw": regime_text,
            "bucket": regime_bucket,
            "route": route,
            "position_pct": _number(regime["market_position"]) if regime else None,
            "report_date": str(regime["report_date"]) if regime else "",
        },
        "cross_sectional": _rank_ic(active_rows),
        "calibration": calibration_summary,
        "filters": {
            "meta_passed": runtime_counts["meta_passed"] if runtime_available else int((counters[0] if counters else 0) or 0),
            "meta_rejected": runtime_counts["meta_rejected"] if runtime_available else int((counters[1] if counters else 0) or 0),
            "uncertainty_rejected": runtime_counts["uncertainty_rejected"] if runtime_available else int((counters[2] if counters else 0) or 0),
            "cross_sectional_ranked": runtime_counts["cross_sectional_ranked"],
        },
        "champion": {
            "training_run_id": str(active.get("training_run_id") or ""),
            **active_summary,
        },
        "challenger": {
            "available": bool(challenger),
            "training_run_id": str(challenger.get("training_run_id") or ""),
            **challenger_summary,
        },
        "promotion": {
            "eligible": eligible,
            "thresholds": thresholds,
            "return_edge_pct": round(return_edge, 6) if return_edge is not None else None,
            "win_rate_edge": round(win_edge, 6) if win_edge is not None else None,
            "reasons": reasons or ["样本、覆盖天数、净收益与胜率均达到晋级门槛。"],
            "decision": "可以晋级" if eligible else "继续影子运行，不接管生产",
        },
    }


def evaluate_challenger_promotion(root: Path, db_path: Path) -> dict:
    payload = model_governance_payload(root, db_path)
    if not payload["promotion"]["eligible"]:
        return {**payload, "promoted": False, "message": "挑战者未达到全部真实交易门槛，现役模型保持不变。"}
    model_dir = root / "data" / "ml_models"
    active_path = model_dir / "active_manifest.json"
    challenger_path = model_dir / "challenger_manifest.json"
    challenger = _read_json(challenger_path)
    if not challenger:
        return {**payload, "promoted": False, "message": "挑战者文件不存在，未执行晋级。"}
    now = dt.datetime.now().isoformat(timespec="seconds")
    archive_dir = model_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    if active_path.exists():
        stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        shutil.copy2(active_path, archive_dir / f"active_manifest_{stamp}.json")
    challenger["promoted_at"] = now
    challenger["promotion_source"] = "真实影子组合门槛"
    challenger["shadow_evaluation"] = payload["promotion"]
    _atomic_json(active_path, challenger)
    archive_name = archive_dir / f"challenger_{challenger.get('training_run_id') or 'unknown'}_promoted.json"
    shutil.copy2(challenger_path, archive_name)
    challenger_path.unlink()
    refreshed = model_governance_payload(root, db_path)
    return {**refreshed, "promoted": True, "message": "挑战者已通过全部真实交易门槛并原子晋级为现役模型。"}
