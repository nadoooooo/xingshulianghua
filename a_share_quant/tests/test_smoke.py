import datetime as dt
import hashlib
import json
import os
import sqlite3
import subprocess
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import dashboard_server
from scripts import update_all_data as update_all_data_script
from scripts.migrate_platform_brand import migrate_platform_brand
from scripts.update_universe_lists import MIN_ETF_SCALE, MIN_STOCK_MARKET_CAP, classify_etf, finalize_stock_pool, preserve_manual_rows, update_etfs, update_stocks
from src.symbols import is_beijing_stock
from src.backtest_engine import (
    DEFAULT_BACKTEST_CONFIG,
    backtest_analysis_payload,
    backtest_dashboard_payload,
    evaluate_recommendation,
    update_backtest_results,
)
from src.business_dates import latest_common_market_date
from src.cycle_engine import (
    CYCLE_FEATURE_COLUMNS,
    CYCLE_MODEL_LABELS,
    _fit_classifier,
    build_cycle_training_dataset,
    cycle_feature_frame,
    ensure_cycle_schema,
    validate_cycle_training_config,
)
from src.historical_experiment import (
    list_historical_experiments,
    load_historical_experiment,
    run_historical_experiment,
    validate_historical_experiment_config,
)
from src.ml_engine import (
    FEATURE_COLUMNS,
    FEATURE_VERSION,
    _model_capability_metrics,
    ensure_ml_schema,
    ml_status_payload,
    promote_ml_manifest,
    technical_feature_frame,
    validate_ml_training_config,
)
from src.model_governance import evaluate_challenger_promotion, model_governance_payload
from src.multi_timeframe_strategy import (
    load_fundamentals,
    merged_config as multi_timeframe_config,
    rank_etf_records,
    rank_stock_records,
    select_etfs,
    stock_entry_mask,
)
from src.portfolio_engine import (
    _latest_runs_and_items,
    _report_session,
    build_executable_portfolio,
    delete_portfolio_holding,
    list_portfolio_holdings,
    set_portfolio_manual_selection,
    upsert_portfolio_holding,
)
from src.portfolio_validation import (
    _spot_bar,
    ensure_portfolio_validation_schema,
    industry_volume_ranking_payload,
    portfolio_pnl_calendar_payload,
    portfolio_profit_ranking_payload,
    portfolio_trade_detail_payload,
    portfolio_validation_payload,
    register_portfolio_trades,
    update_portfolio_validation,
)
from src.quant_app import (
    DATABASE_DISPLAY_NAME,
    DEFAULT_REPORT_TITLE,
    PLATFORM_NAME,
    SIGNAL_ENGINE_VERSION,
    QuantApp,
    SignalRow,
    _forecast_sell_price,
    _report_date_window,
)


def test_app_init():
    app = QuantApp()
    assert app.data_cfg["capital"] == 200000
    assert PLATFORM_NAME == "星枢量化"
    assert DEFAULT_REPORT_TITLE == "星枢量化信号报告"
    assert DATABASE_DISPLAY_NAME == "星枢量化数据库"


def test_retired_algorithms_are_not_registered():
    catalog = QuantApp().recommendation_algorithm_catalog()
    profiles = {row["key"]: row["parameters"] for row in catalog["algorithms"]}
    assert {
        "momentum", "reversal", "defensive", "ml_online_sgd", "ml_lightgbm",
        "ml_catboost", "ml_robust_hist_gradient_boosting", "ml_voting_ensemble",
        "ml_ensemble", "ml_gradient_boosting", "ml_xgboost", "ml_random_forest",
        "ml_extra_trees", "concentrated_fusion",
    }.isdisjoint(profiles)
    assert profiles["balanced"]["ml_enabled"] is True
    assert profiles["balanced"]["version"] == "3.3"


def test_email_controls_and_routes_are_available():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    server = (dashboard_server.ROOT / "scripts" / "dashboard_server.py").read_text(encoding="utf-8")

    assert "emailSaveBtn" in html
    assert "emailTestBtn" in html
    assert "/api/email/config" in server
    assert "/api/email/test" in server


def test_missing_data_report_dates_requires_successful_backfill_email(tmp_path, monkeypatch):
    calendar = tmp_path / "data" / "cache" / "calendar" / "trade_dates.csv"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("trade_date\n2026-07-31\n", encoding="utf-8")
    report = tmp_path / "data" / "reports" / "daily" / "report.md"
    report.parent.mkdir(parents=True)
    report.write_text("report", encoding="utf-8")
    db = tmp_path / "data" / "quant_data.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE recommendation_runs (
                report_date TEXT, algorithm_key TEXT, period TEXT,
                scope TEXT, report_path TEXT, status TEXT
            );
            CREATE TABLE email_delivery_log (
                delivery_key TEXT PRIMARY KEY, session TEXT, subject TEXT,
                recipient_count INTEGER, sent_at TEXT, status TEXT, error TEXT
            );
        """)
        conn.execute(
            "INSERT INTO recommendation_runs VALUES (?, ?, ?, ?, ?, ?)",
            ("2026-07-31", "balanced", "daily", "all", "data/reports/daily/report.md", "complete"),
        )

    monkeypatch.setattr(dashboard_server, "_data_update_config", lambda _root: {
        "scheduled_incremental_update": {"catchup_lookback_days": 60}
    })
    monkeypatch.setattr(dashboard_server, "all_report_jobs", lambda *_args, **_kwargs: ([{
        "algorithm": "balanced", "period": "daily", "scope": "all"
    }], []))

    missing = dashboard_server.missing_data_report_dates(tmp_path, db, dt.date(2026, 8, 1))
    assert missing == [dt.date(2026, 7, 31)]

    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO email_delivery_log VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("2026-07-31@backfill:evening:digest", "evening", "subject", 1,
             "2026-08-01T09:00:00", "sent", ""),
        )

    assert dashboard_server.missing_data_report_dates(
        tmp_path, db, dt.date(2026, 8, 1)
    ) == []


def test_balanced_reports_remain_clickable_without_matching_experiment(tmp_path):
    catalog = dashboard_server.algorithm_catalog_payload(root=tmp_path)
    balanced = next(row for row in catalog["algorithms"] if row["key"] == "balanced")

    assert balanced["available_periods"] == ["daily", "weekly", "monthly"]
    assert all(
        balanced["period_availability"][period]["enabled"]
        for period in ["daily", "weekly", "monthly"]
    )
    assert all(
        balanced["period_availability"][period]["status"] == "explicitly_enabled"
        for period in ["daily", "weekly", "monthly"]
    )


def test_algorithm_guides_are_generated_saved_and_restricted(monkeypatch, tmp_path):
    algorithms = [
        {
            "key": key,
            "label": label,
            "version": "1.0",
            "description": f"{label}测试说明",
            "parameters": {},
            "period_availability": {
                period: {"enabled": True, "reason": "测试可用"}
                for period in dashboard_server.REPORT_PERIODS
            },
        }
        for key, label in [
            ("balanced", "综合平衡"),
            ("cycle_turning", "周期顶底轮回"),
            ("multi_timeframe_rotation", "多周期质量趋势轮动"),
        ]
    ]
    monkeypatch.setattr(
        dashboard_server,
        "algorithm_catalog_payload",
        lambda root=None: {"ok": True, "algorithms": algorithms},
    )

    payload = dashboard_server.algorithm_guides_payload(tmp_path)
    assert [row["key"] for row in payload["algorithms"]] == [row["key"] for row in algorithms]
    assert [row["key"] for row in payload["periods"]] == ["daily", "weekly", "monthly"]
    assert len(list((tmp_path / "docs" / "algorithm_guides").glob("*.md"))) == 9
    assert "完整分析流程" in payload["algorithms"][0]["guides"]["daily"]["content"]

    content = "# 人工编辑内容\n\n保存后应保持原文。\n"
    saved = dashboard_server.save_algorithm_guide("balanced", "weekly", content, tmp_path)
    assert saved["ok"] is True
    reloaded = dashboard_server.algorithm_guides_payload(tmp_path)
    balanced = next(row for row in reloaded["algorithms"] if row["key"] == "balanced")
    assert balanced["guides"]["weekly"]["content"] == content

    for algorithm, period in [("../balanced", "daily"), ("removed_algorithm", "daily"), ("balanced", "yearly")]:
        try:
            dashboard_server.save_algorithm_guide(algorithm, period, "invalid", tmp_path)
        except ValueError:
            pass
        else:
            raise AssertionError("非法算法或报告周期必须被拒绝")


def test_dashboard_contains_editable_algorithm_guide_tabs_and_local_api():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "helpUsageTab", "helpAlgorithmsTab", "helpUsagePanel", "helpAlgorithmsPanel",
        "helpAlgorithmList", "helpPeriodTabs", "algorithmGuideEditor",
        "algorithmGuideReloadBtn", "algorithmGuideSaveBtn",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/algorithm-guides" in html
    assert "/api/algorithm-guides/save" in html
    assert "beforeunload" in html


def test_full_update_runs_only_once_after_close():
    config = dashboard_server._data_update_config()
    assert config["times"] == ["20:30"]
    assert config["snapshot_times"] == []
    assert config["history_retry_times"] == []
    assert config["run_missed_after_start"] is True


def test_snapshot_command_does_not_generate_reports_or_revalue_portfolio(monkeypatch, tmp_path):
    db_path = tmp_path / "quant.sqlite"
    calls = []

    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *_args, **_kwargs: calls.append("snapshot") or SimpleNamespace(returncode=0, stdout="snapshot complete"),
    )
    monkeypatch.setattr(
        dashboard_server,
        "generate_all_reports",
        lambda **_kwargs: calls.append("reports"),
    )
    monkeypatch.setattr(
        dashboard_server,
        "update_portfolio_validation",
        lambda *_args, **_kwargs: calls.append("validation"),
    )

    result = dashboard_server.execute_data_update(
        "update_market_snapshot",
        "scheduled@09:40/snapshot",
        schedule_key="2026-08-20@09:40@snapshot",
        db_path=db_path,
    )

    assert result["ok"] is True
    assert calls == ["snapshot"]


def test_scheduled_report_periods_always_include_daily_weekly_monthly():
    assert dashboard_server._scheduled_report_periods("scheduled@20:30", "2026-08-17@20:30") == dashboard_server.REPORT_PERIODS
    assert dashboard_server._scheduled_report_periods("manual", "") == dashboard_server.REPORT_PERIODS


def test_after_close_schedule_does_not_defer_window_end_exit():
    as_of = dt.date(2026, 8, 17)
    assert dashboard_server._scheduled_window_end_defer_date(
        "scheduled@20:30", "2026-08-17@20:30", as_of
    ) is None
    assert dashboard_server._scheduled_window_end_defer_date("manual", "", as_of) is None


def test_startup_catchup_selects_only_the_latest_due_batch():
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["12:30", "15:40"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
    }

    midday = dashboard_server._latest_scheduled_data_update(
        config, dt.datetime(2026, 8, 11, 14, 0, tzinfo=timezone),
    )
    after_close = dashboard_server._latest_scheduled_data_update(
        config, dt.datetime(2026, 8, 11, 16, 0, tzinfo=timezone),
    )
    next_morning = dashboard_server._latest_scheduled_data_update(
        config, dt.datetime(2026, 8, 12, 10, 0, tzinfo=timezone),
    )

    assert midday["schedule_key"] == "2026-08-11@12:30"
    assert after_close["schedule_key"] == "2026-08-11@15:40"
    assert next_morning["schedule_key"] == "2026-08-11@15:40"


def test_startup_catchup_accepts_a_later_manual_success(tmp_path):
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["12:30", "15:40"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
    }
    db_path = tmp_path / "quant.sqlite"
    dashboard_server.ensure_data_update_schema(db_path)
    now = dt.datetime(2026, 8, 11, 16, 0, tzinfo=timezone)
    assert dashboard_server._startup_catchup_batch(config, db_path, now)["schedule_key"] == "2026-08-11@15:40"

    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO data_update_runs (
                run_id, command, trigger, requested_at, started_at, completed_at, status, return_code
            ) VALUES (
                'manual-after-close', 'update_all_data', 'manual',
                '2026-08-11T15:45:00', '2026-08-11T15:45:00', '2026-08-11T15:55:00',
                'complete', 0
            )
        """)
    assert dashboard_server._startup_catchup_batch(config, db_path, now) is None


def test_evening_only_startup_catchup_runs_next_day_when_previous_evening_was_missed(tmp_path):
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["20:30"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
        "failed_retry_minutes": 30,
    }
    db_path = tmp_path / "quant.sqlite"
    same_evening = dt.datetime(2026, 8, 20, 21, 0, tzinfo=timezone)
    next_morning = dt.datetime(2026, 8, 21, 10, 0, tzinfo=timezone)
    assert dashboard_server._startup_catchup_batch(config, db_path, same_evening)["schedule_key"] == "2026-08-20@20:30"
    assert dashboard_server._startup_catchup_batch(config, db_path, next_morning)["schedule_key"] == "2026-08-20@20:30"


def test_evening_failed_retry_runs_next_day_after_cooldown(tmp_path):
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["20:30"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
        "failed_retry_minutes": 30,
    }
    db_path = tmp_path / "quant.sqlite"
    dashboard_server.ensure_data_update_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO data_update_runs (
                run_id, command, trigger, schedule_key, requested_at, started_at,
                completed_at, status, return_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'failed', 1)
        """, (
            "failed-evening", "update_all_data", "scheduled@20:30",
            "2026-08-20@20:30", "2026-08-20T20:30:00",
            "2026-08-20T20:30:05", "2026-08-20T20:32:00",
        ))
    same_evening = dashboard_server._failed_schedule_retry_batch(
        config, db_path, dt.datetime(2026, 8, 20, 21, 5, tzinfo=timezone)
    )
    next_morning = dashboard_server._failed_schedule_retry_batch(
        config, db_path, dt.datetime(2026, 8, 21, 10, 0, tzinfo=timezone)
    )
    assert same_evening["schedule_key"] == "2026-08-20@20:30"
    assert next_morning["schedule_key"] == "2026-08-20@20:30"


def test_startup_catchup_lists_every_missing_weekday_after_last_success(tmp_path):
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["20:30"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
        "failed_retry_minutes": 30,
        "catchup_lookback_days": 60,
    }
    db_path = tmp_path / "quant.sqlite"
    dashboard_server.ensure_data_update_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO data_update_runs (
                run_id, command, trigger, schedule_key, requested_at, started_at,
                completed_at, status, return_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'complete', 0)
        """, (
            "last-success", "update_all_data", "scheduled@20:30",
            "2026-08-17@20:30", "2026-08-17T20:30:00",
            "2026-08-17T20:30:05", "2026-08-17T20:35:00",
        ))
    batches = dashboard_server._startup_catchup_batches(
        config, db_path, dt.datetime(2026, 8, 21, 10, 0, tzinfo=timezone)
    )
    keys = [batch["schedule_key"] for batch in batches]
    assert keys == [
        "2026-08-18@20:30",
        "2026-08-19@20:30",
        "2026-08-20@20:30",
    ]


def test_startup_catchup_keeps_an_older_gap_even_when_a_later_day_completed(tmp_path):
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["20:30"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
        "failed_retry_minutes": 30,
        "catchup_lookback_days": 7,
    }
    db_path = tmp_path / "quant.sqlite"
    dashboard_server.ensure_data_update_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        for date in ("2026-08-17", "2026-08-19", "2026-08-20"):
            conn.execute("""
                INSERT INTO data_update_runs (
                    run_id, command, trigger, schedule_key, requested_at, started_at,
                    completed_at, status, return_code
                ) VALUES (?, 'update_all_data', 'scheduled@20:30', ?, ?, ?, ?, 'complete', 0)
            """, (
                f"success-{date}", f"{date}@20:30", f"{date}T20:30:00",
                f"{date}T20:30:05", f"{date}T20:35:00",
            ))
    batches = dashboard_server._startup_catchup_batches(
        config, db_path, dt.datetime(2026, 8, 21, 10, 0, tzinfo=timezone)
    )
    assert [batch["schedule_key"] for batch in batches] == ["2026-08-18@20:30"]


def test_scheduled_catchup_batches_execute_in_order_and_only_last_builds_reports(monkeypatch, tmp_path):
    calls = []

    def fake_execute_data_update(**kwargs):
        calls.append((kwargs["schedule_key"], kwargs["auto_generate_reports"]))
        return {"ok": True}

    monkeypatch.setattr(dashboard_server, "execute_data_update", fake_execute_data_update)
    batches = [
        {"schedule_key": "2026-08-18@20:30", "trigger": "scheduled@20:30/startup-catchup", "auto_generate_reports": False},
        {"schedule_key": "2026-08-19@20:30", "trigger": "scheduled@20:30/startup-catchup", "auto_generate_reports": False},
        {"schedule_key": "2026-08-20@20:30", "trigger": "scheduled@20:30/startup-catchup", "auto_generate_reports": True},
    ]
    dashboard_server._execute_scheduled_update_batches(batches, tmp_path, tmp_path / "quant.sqlite")
    assert calls == [
        ("2026-08-18@20:30", False),
        ("2026-08-19@20:30", False),
        ("2026-08-20@20:30", True),
    ]


def test_multi_timeframe_rotation_is_registered_for_all_report_periods(tmp_path):
    catalog = QuantApp().recommendation_algorithm_catalog()
    rows = {row["key"]: row for row in catalog["algorithms"]}
    strategy = rows["multi_timeframe_rotation"]
    assert strategy["label"] == "多周期质量趋势轮动"
    assert strategy["parameters"]["signal_engine"] == "multi_timeframe_rotation_v5"
    assert strategy["version"] == "1.4"
    assert strategy["parameters"]["direct_market_sizing"] is True
    assert strategy["parameters"]["production_gate"]["min_win_rate"] == 65.0

    gated = dashboard_server.algorithm_catalog_payload(root=tmp_path)
    gated_strategy = next(row for row in gated["algorithms"] if row["key"] == "multi_timeframe_rotation")
    assert gated_strategy["available_periods"] == ["daily", "weekly", "monthly"]
    assert gated_strategy["period_availability"]["daily"]["status"] == "provisional_unvalidated"
    assert gated_strategy["production_ready"] is False
    assert gated_strategy["production_readiness"]["status"] == "target_not_met"


def test_multi_timeframe_blind_gate_feeds_batch_report_jobs(tmp_path):
    experiment_dir = tmp_path / "data" / "historical_experiments" / "walk_test"
    experiment_dir.mkdir(parents=True)
    period_rows = [
        {
            "algorithm_key": "multi_timeframe_rotation",
            "algorithm_version": "1.4",
            "period": "daily",
            "evaluated_count": 134,
            "sample_sufficient": True,
            "avg_return_pct": -0.9541,
            "median_return_pct": -1.0408,
            "win_rate": 33.58,
            "profit_factor": 0.6588,
            "avg_max_drawdown_pct": -4.2546,
        },
        {
            "algorithm_key": "multi_timeframe_rotation",
            "algorithm_version": "1.4",
            "period": "weekly",
            "evaluated_count": 503,
            "sample_sufficient": True,
            "avg_return_pct": 0.7854,
            "median_return_pct": -3.0644,
            "win_rate": 38.37,
            "profit_factor": 1.2259,
            "avg_max_drawdown_pct": -5.3015,
        },
        {
            "algorithm_key": "multi_timeframe_rotation",
            "algorithm_version": "1.4",
            "period": "monthly",
            "evaluated_count": 1518,
            "sample_sufficient": True,
            "avg_return_pct": 1.5109,
            "median_return_pct": -6.4266,
            "win_rate": 28.26,
            "profit_factor": 1.3219,
            "avg_max_drawdown_pct": -6.4602,
        },
    ]
    (experiment_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "experiment_id": "walk_test",
        "period_ranking": period_rows,
    }), encoding="utf-8")

    catalog = dashboard_server.algorithm_catalog_payload(root=tmp_path)
    strategy = next(row for row in catalog["algorithms"] if row["key"] == "multi_timeframe_rotation")
    assert strategy["available_periods"] == ["daily", "weekly", "monthly"]
    assert strategy["period_availability"]["daily"]["status"] == "explicitly_enabled"
    assert strategy["period_availability"]["weekly"]["status"] == "historical_passed"
    assert strategy["period_availability"]["monthly"]["status"] == "historical_passed"
    assert strategy["production_ready"] is False
    assert strategy["production_readiness"]["status"] == "target_not_met"
    assert any("胜率" in reason for reason in strategy["production_readiness"]["failures"])

    jobs, skipped = dashboard_server.all_report_jobs(root=tmp_path)
    strategy_jobs = [row for row in jobs if row["algorithm"] == "multi_timeframe_rotation"]
    strategy_skipped = [row for row in skipped if row["algorithm"] == "multi_timeframe_rotation"]
    assert [(row["period"], row["scope"]) for row in strategy_jobs] == [
        ("daily", "all"),
        ("weekly", "all"),
        ("monthly", "all"),
    ]
    assert strategy_skipped == []
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    assert "研究观察" in html


def test_multi_timeframe_gate_aggregates_unique_same_version_experiments(tmp_path):
    base = tmp_path / "data" / "historical_experiments"
    for experiment_number in (1, 2):
        experiment_id = f"walk_aggregate_{experiment_number}"
        directory = base / experiment_id
        directory.mkdir(parents=True)
        (directory / "summary.json").write_text(json.dumps({
            "status": "complete",
            "experiment_id": experiment_id,
            "period_ranking": [{
                "algorithm_key": "multi_timeframe_rotation",
                "algorithm_version": "1.4",
                "period": "daily",
                "evaluated_count": 60,
                "sample_sufficient": True,
                "avg_return_pct": -1.0,
                "profit_factor": 0.5,
            }],
        }), encoding="utf-8")
        rows = []
        for index in range(60):
            positive = index < 40
            rows.append({
                "cutoff_date": f"202{experiment_number}-{index // 28 + 1:02d}-{index % 28 + 1:02d}",
                "period": "daily",
                "algorithm_key": "multi_timeframe_rotation",
                "algorithm_version": "1.4",
                "symbol": f"{experiment_number}{index:05d}.SZ",
                "asset_type": "stock",
                "strategy_name": "mtf_stock_daily_setup",
                "signal_type": "个股今日可买·回调企稳",
                "outcome_status": "evaluated",
                "return_pct": 1.0 if positive else -1.0,
                "max_gain_pct": 1.5 if positive else 0.2,
                "max_drawdown_pct": -0.3 if positive else -1.2,
            })
        pd.DataFrame(rows).to_csv(directory / "trade_results.csv", index=False, encoding="utf-8-sig")

    catalog = dashboard_server.algorithm_catalog_payload(root=tmp_path)
    strategy = next(row for row in catalog["algorithms"] if row["key"] == "multi_timeframe_rotation")
    daily = strategy["period_availability"]["daily"]
    assert daily["status"] == "historical_passed"
    assert daily["evidence"]["evaluated_count"] == 120
    assert daily["evidence"]["experiment_count"] == 2
    assert daily["evidence"]["profit_factor"] == 2.0


def test_multi_timeframe_positive_but_small_sample_remains_research_available(tmp_path):
    directory = tmp_path / "data" / "historical_experiments" / "walk_small_positive"
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps({
        "status": "complete",
        "experiment_id": "walk_small_positive",
        "period_ranking": [{
            "algorithm_key": "multi_timeframe_rotation",
            "algorithm_version": "1.4",
            "period": "daily",
            "evaluated_count": 81,
            "sample_sufficient": True,
            "win_rate": 59.26,
            "avg_return_pct": 0.1403,
            "median_return_pct": 0.3688,
            "profit_factor": 1.1493,
            "avg_max_drawdown_pct": -1.6469,
        }],
    }), encoding="utf-8")

    catalog = dashboard_server.algorithm_catalog_payload(root=tmp_path)
    strategy = next(row for row in catalog["algorithms"] if row["key"] == "multi_timeframe_rotation")
    daily = strategy["period_availability"]["daily"]
    assert daily["enabled"] is True
    assert daily["status"] == "provisional_insufficient_samples"
    assert strategy["production_ready"] is False

    jobs, _ = dashboard_server.all_report_jobs(root=tmp_path)
    assert any(row["algorithm"] == "multi_timeframe_rotation" and row["period"] == "daily" for row in jobs)


def test_multi_timeframe_stock_ranking_combines_quality_momentum_risk_and_value():
    dates = pd.bdate_range("2025-01-02", periods=280)

    def history(multiplier: float) -> pd.DataFrame:
        close = pd.Series(10 + np.arange(len(dates)) * multiplier + np.sin(np.arange(len(dates)) / 9) * 0.08)
        return pd.DataFrame({
            "trade_date": dates,
            "open": close * 0.998,
            "high": close * 1.012,
            "low": close * 0.988,
            "close": close,
            "volume": 20_000_000,
            "amount": 220_000_000,
        })

    ranked = rank_stock_records([
        {
            "symbol": "600001.SH", "name": "高质量", "industry": "测试行业", "history": history(0.035),
            "roe": 18, "operating_cashflow_per_share": 1.8, "gross_margin": 42,
            "revenue_growth": 20, "profit_growth": 25, "pe_ttm": 18, "pb": 2.2,
        },
        {
            "symbol": "600002.SH", "name": "低质量", "industry": "测试行业", "history": history(0.018),
            "roe": 5, "operating_cashflow_per_share": 0.2, "gross_margin": 15,
            "revenue_growth": -5, "profit_growth": -10, "pe_ttm": 65, "pb": 7.5,
        },
    ])
    assert ranked.iloc[0]["symbol"] == "600001.SH"
    assert ranked.iloc[0]["composite_score"] > ranked.iloc[1]["composite_score"]
    assert ranked["trend_qualified"].all()


def test_multi_timeframe_stock_period_filters_and_trade_parameters():
    config = multi_timeframe_config({})
    frame = pd.DataFrame([
        {"ret5": 0.005, "ret60": 0.20, "ret120": 0.35, "r2_60": 0.70},
        {"ret5": 0.02, "ret60": 0.20, "ret120": 0.35, "r2_60": 0.70},
        {"ret5": 0.00, "ret60": 0.50, "ret120": 0.35, "r2_60": 0.70},
        {"ret5": 0.00, "ret60": 0.20, "ret120": 0.70, "r2_60": 0.70},
        {"ret5": 0.00, "ret60": 0.20, "ret120": 0.35, "r2_60": 0.40},
    ])
    stock_config = config["stock"]
    assert stock_entry_mask(frame, "daily", stock_config).tolist() == [True, False, False, False, False]
    assert stock_entry_mask(frame, "weekly", stock_config).tolist() == [True, True, False, False, True]
    assert stock_entry_mask(frame, "monthly", stock_config).tolist() == [True, True, False, False, True]
    assert stock_config["minimum_composite_score"] == {"daily": 69.5, "weekly": 69.5, "monthly": 70.0}
    assert stock_config["profit_target_pct"] == {"daily": 0.03, "weekly": 0.05, "monthly": 0.03}
    assert stock_config["stop_loss_pct_by_period"] == {"daily": 0.05, "weekly": 0.07, "monthly": 0.07}
    assert stock_config["daily_target_size"] == 15


def test_multi_timeframe_stock_filter_does_not_backfill_lower_ranked_names():
    config = multi_timeframe_config({})["stock"]
    config["weekly_target_size"] = 2
    frame = pd.DataFrame([
        {"symbol": "600001.SH", "composite_score": 90.0, "trend_qualified": True,
         "ret60": 0.60, "ret120": 0.35, "ret5": 0.0, "r2_60": 0.8},
        {"symbol": "600002.SH", "composite_score": 85.0, "trend_qualified": True,
         "ret60": 0.20, "ret120": 0.35, "ret5": 0.0, "r2_60": 0.8},
        {"symbol": "600003.SH", "composite_score": 80.0, "trend_qualified": True,
         "ret60": 0.20, "ret120": 0.35, "ret5": 0.0, "r2_60": 0.8},
    ])
    selected = QuantApp._ranked_stock_targets(frame, "weekly", config, held=set())
    assert selected["symbol"].tolist() == ["600002.SH"]

    held = QuantApp._ranked_stock_targets(frame, "weekly", config, held={"600001.SH"})
    assert held["symbol"].tolist() == ["600001.SH", "600002.SH"]


def test_multi_timeframe_daily_filters_full_pool_before_setup_and_limit():
    app = QuantApp()
    config = multi_timeframe_config({})
    rows = []
    for index in range(1, 19):
        rows.append({
            "symbol": f"600{index:03d}.SH",
            "name": f"候选{index}",
            "industry": "测试行业",
            "trade_date": "2026-08-17",
            "trend_qualified": True,
            "composite_score": 100.0 - index,
            "ret5": 0.0,
            "ret60": 0.20,
            "ret120": 0.05 if index <= 2 else 0.35,
            "r2_60": 0.70,
            "close": 100.0,
            "atr14": 2.0,
            "ma20": 99.0,
            "ma60": 95.0,
            "ma120": 90.0,
            "touch_ma20": True,
            "breakout20": False,
            "volume_ratio20": 1.0,
            "ma20_atr": 0.5,
            "limit_blocked": False,
            "quality_score": 80.0,
            "momentum_score": 80.0,
            "low_risk_score": 80.0,
            "value_score": 80.0,
            "fundamental_available": False,
            "prior_high20": 105.0,
            "volatility60": 0.02,
            "daily_volume": 1_000_000,
            "daily_amount": 100_000_000,
            "turnover_rate": 1.0,
        })

    signals = app._multi_timeframe_stock_signals(
        "daily",
        {"config": config, "stock_ranked": pd.DataFrame(rows)},
        {"stock_position": 1.0},
        held_symbols=set(),
    )

    assert len(signals) == 15
    assert signals[0].symbol == "600003.SH"
    assert signals[-1].symbol == "600017.SH"
    assert all("回调企稳" in signal.signal_type for signal in signals)


def test_multi_timeframe_etf_period_entry_qualifications():
    base = {
        "close": 1.20, "ma20": 1.18, "ma100": 1.10, "ma200": 1.00,
        "ret5": 0.005, "ret20": 0.03, "ret60": 0.12, "ret120": 0.20, "ret250": 0.25,
        "slope25": 0.002, "slope120": 0.001, "trend25": 0.002,
        "trend60": 0.0015, "trend120": 0.001, "volatility60": 0.01,
        "volatility_percentile": 0.50, "ma20_atr": 0.80, "premium_pct": 0.0,
        "returns60": pd.Series(np.linspace(-0.01, 0.01, 60)),
    }
    records = [
        {"symbol": "510300.SH", "name": "合格ETF", "metrics": dict(base)},
        {"symbol": "510500.SH", "name": "日报追涨", "metrics": {**base, "ret5": 0.02}},
        {"symbol": "159915.SZ", "name": "周报弱趋势", "metrics": {**base, "ret120": 0.08}},
        {"symbol": "518880.SH", "name": "月报高波动", "metrics": {**base, "volatility60": 0.014}},
    ]
    ranked = rank_etf_records(records)
    rows = ranked.set_index("symbol")
    assert bool(rows.loc["510300.SH", "daily_entry_qualified"])
    assert bool(rows.loc["510300.SH", "weekly_entry_qualified"])
    assert bool(rows.loc["510300.SH", "monthly_entry_qualified"])
    assert not bool(rows.loc["510500.SH", "daily_entry_qualified"])
    assert not bool(rows.loc["159915.SZ", "weekly_entry_qualified"])
    assert not bool(rows.loc["518880.SH", "monthly_entry_qualified"])
    etf_config = multi_timeframe_config({})["etf"]
    assert etf_config["profit_target_pct"]["daily"] == 0.02
    assert etf_config["entry_filters"]["daily"]["max_volatility60"] == 0.012
    assert etf_config["entry_filters"]["daily"]["min_composite_score"] == 55.0


def test_multi_timeframe_etf_selection_respects_premium_and_correlation():
    returns_a = pd.Series(np.linspace(-0.01, 0.012, 60))
    returns_b = returns_a * 0.98
    returns_c = pd.Series(np.sin(np.arange(60)) * 0.008)
    frame = pd.DataFrame([
        {
            "symbol": "513100.SH", "is_defensive": False, "monthly_qualified": True,
            "weekly_qualified": True, "premium_buy_allowed": False, "composite_score": 99,
            "rank": 1, "returns60": returns_a,
        },
        {
            "symbol": "510300.SH", "is_defensive": False, "monthly_qualified": True,
            "weekly_qualified": True, "premium_buy_allowed": True, "composite_score": 90,
            "rank": 2, "returns60": returns_a,
        },
        {
            "symbol": "510500.SH", "is_defensive": False, "monthly_qualified": True,
            "weekly_qualified": True, "premium_buy_allowed": True, "composite_score": 88,
            "rank": 3, "returns60": returns_b,
        },
        {
            "symbol": "518880.SH", "is_defensive": True, "monthly_qualified": True,
            "weekly_qualified": True, "premium_buy_allowed": True, "composite_score": 80,
            "rank": 4, "returns60": returns_c,
        },
        {
            "symbol": "159915.SZ", "is_defensive": False, "monthly_qualified": True,
            "weekly_qualified": True, "premium_buy_allowed": True, "composite_score": 82,
            "rank": 5, "returns60": returns_c,
        },
    ])
    selected = select_etfs(frame, "weekly")
    assert "513100.SH" not in set(selected["symbol"])
    assert set(selected["symbol"]) == {"510300.SH", "159915.SZ"}

    defensive = select_etfs(frame, "weekly", force_defensive=True)
    assert defensive.iloc[0]["symbol"] == "518880.SH"


def test_multi_timeframe_etf_rotation_enforces_minimum_hold_and_score_gap():
    returns = pd.Series(np.sin(np.arange(60)) * 0.005)
    frame = pd.DataFrame([
        {"symbol": "510300.SH", "is_defensive": False, "monthly_qualified": True, "weekly_qualified": True,
         "premium_buy_allowed": True, "composite_score": 90.0, "rank": 1, "returns60": returns},
        {"symbol": "510500.SH", "is_defensive": False, "monthly_qualified": True, "weekly_qualified": True,
         "premium_buy_allowed": True, "composite_score": 89.0, "rank": 5, "returns60": returns},
        {"symbol": "159915.SZ", "is_defensive": False, "monthly_qualified": True, "weekly_qualified": True,
         "premium_buy_allowed": True, "composite_score": 50.0, "rank": 6, "returns60": returns},
    ])
    config = {"etf": {"maximum_assets": 1, "minimum_hold_days": 10, "replacement_score_gap": 0.15}}

    minimum_hold = select_etfs(
        frame, "weekly", config, held_symbols={"510500.SH"},
        holding_states={"510500": {"holding_trade_days": 5}},
    )
    assert minimum_hold.iloc[0]["symbol"] == "510500.SH"

    insufficient_gap = select_etfs(
        frame, "weekly", config, held_symbols={"510500.SH"},
        holding_states={"510500": {"holding_trade_days": 20}},
    )
    assert insufficient_gap.iloc[0]["symbol"] == "510500.SH"

    stronger = frame.copy()
    stronger.loc[stronger["symbol"] == "510300.SH", "composite_score"] = 130.0
    replacement = select_etfs(
        stronger, "weekly", config, held_symbols={"510500.SH"},
        holding_states={"510500": {"holding_trade_days": 20}},
    )
    assert replacement.iloc[0]["symbol"] == "510300.SH"


def test_multi_timeframe_fundamentals_require_known_past_announcement_date(tmp_path):
    cache = tmp_path / "data" / "cache" / "fundamentals"
    cache.mkdir(parents=True)
    pd.DataFrame([
        {"股票代码": "600001", "报告期": 20260331, "最新公告日期": "2026-06-01", "净资产收益率": 20},
        {"股票代码": "600002", "报告期": 20260331, "最新公告日期": "", "净资产收益率": 18},
        {"股票代码": "600003", "报告期": 20260331, "最新公告日期": "2026-04-30", "净资产收益率": 16},
    ]).to_csv(cache / "stock_yjbb_20260331.csv", index=False)
    rows = load_fundamentals(tmp_path, dt.date(2026, 5, 15))
    assert set(rows) == {"600003"}
    assert rows["600003"]["fundamental_report_period"] == "20260331"


def test_multi_timeframe_defensive_market_keeps_minimum_stock_position():
    stocks = pd.DataFrame([
        {"ma60": 101.0, "close": 100.0},
    ])
    etfs = pd.DataFrame([
        {"symbol": "510300", "ma120": 101.0, "close": 100.0, "slope25": -0.01},
    ])

    market = QuantApp._multi_timeframe_market_from_ranked(stocks, etfs)

    assert market["regime"] == "多周期防守"
    assert market["conditions_passed"] == 0
    assert market["stock_position"] == 0.0
    assert market["force_defensive_etf"] is True


def test_multi_timeframe_zero_market_position_does_not_fabricate_stock_signal():
    app = QuantApp()
    config = multi_timeframe_config({})
    ranked = pd.DataFrame([{
        "symbol": "600001.SH", "name": "最低仓位测试", "industry": "测试行业",
        "trend_qualified": False, "composite_score": 50.0, "close": 100.0,
        "atr14": 2.0, "ma20": 101.0, "ma60": 95.0, "ma120": 90.0,
        "ret5": 0.05, "touch_ma20": False, "breakout20": False,
        "volume_ratio20": 1.0, "ma20_atr": 3.0, "limit_blocked": False,
        "quality_score": 50.0, "momentum_score": 50.0, "low_risk_score": 50.0,
        "value_score": 50.0, "fundamental_available": False,
        "prior_high20": 105.0, "volatility60": 0.02,
    }])

    signals = app._multi_timeframe_stock_signals(
        "daily",
        {"config": config, "stock_ranked": ranked},
        {"stock_position": 0.0},
        held_symbols=set(),
    )

    assert signals == []


def test_report_session_uses_midday_and_after_close_boundaries():
    assert _report_session("2026-08-12T12:00:00") == "午报"
    assert _report_session("2026-08-12T12:30:00") == "午报"
    assert _report_session("2026-08-12T15:39:59") == "午报"
    assert _report_session("2026-08-12T15:40:00") == "晚报"
    assert _report_session("2026-08-12T09:30:00") == "未知来源"


def test_multi_timeframe_real_holdings_generate_trailing_and_premium_exits(tmp_path):
    app = QuantApp()
    app.db_path = tmp_path / "quant.sqlite"
    config = multi_timeframe_config({})
    stock_state = {
        "symbol": "600001.SH", "name": "测试股", "trade_date": "2026-08-07", "close": 94.0,
        "rank": 1, "atr14": 5.0, "ma60": 92.0, "below_ma60_two_days": False,
        "trend_qualified": True, "average_cost": 100.0, "high_water_price": 110.0,
        "holding_trade_days": 12, "current_weight_pct": 0.08, "composite_score": 80.0,
    }
    app._multi_timeframe_holding_states = lambda asset_type, ranked: (
        {"600001": stock_state} if asset_type == "stock" else {}
    )
    stock_signals = app._multi_timeframe_stock_signals(
        "daily", {"config": config, "stock_ranked": pd.DataFrame([stock_state])},
        {"stock_position": 0.0},
    )
    assert stock_signals[0].trade_action == "sell"
    assert "3ATR" in stock_signals[0].reason

    returns = pd.Series(np.sin(np.arange(60)) * 0.005)
    etf_state = {
        "symbol": "513100.SH", "name": "纳指ETF", "trade_date": "2026-08-07", "close": 1.2,
        "rank": 1, "is_defensive": False, "weekly_qualified": True, "monthly_qualified": True,
        "premium_pct": 3.6, "premium_buy_allowed": False, "high_water_price": 1.2,
        "holding_trade_days": 20, "current_weight_pct": 0.4, "composite_score": 95.0,
        "monthly_score": 90.0, "weekly_score": 98.0, "ma100": 1.1, "ma20": 1.18,
        "ret5": 0.01, "ma20_atr": 0.5, "atr14": 0.03, "prior_high20": 1.22,
        "returns60": returns,
    }
    cash = {
        "symbol": "511880.SH", "name": "货币ETF", "trade_date": "2026-08-07", "close": 100.0,
        "rank": 2, "is_defensive": True, "weekly_qualified": True, "monthly_qualified": True,
        "premium_pct": np.nan, "premium_buy_allowed": True, "composite_score": 70.0,
        "monthly_score": 65.0, "weekly_score": 75.0, "ma100": 99.8, "ma20": 99.9,
        "ret5": 0.001, "ma20_atr": 0.2, "atr14": 0.02, "prior_high20": 100.0,
        "returns60": returns,
    }
    app._multi_timeframe_holding_states = lambda asset_type, ranked: (
        {"513100": etf_state} if asset_type == "etf" else {}
    )
    etf_signals = app._multi_timeframe_etf_signals(
        "weekly", {"config": config, "etf_ranked": pd.DataFrame([etf_state, cash])},
        {"force_defensive_etf": False, "etf_portfolio_risk": {"weight_scale": 1.0}},
    )
    exit_signal = next(signal for signal in etf_signals if signal.symbol == "513100.SH")
    assert exit_signal.trade_action == "sell"
    assert "3.60%" in exit_signal.reason


def test_multi_timeframe_cash_etf_is_skipped_intraperiod_unless_forced():
    app = QuantApp()
    config = multi_timeframe_config({})
    returns = pd.Series(np.linspace(-0.001, 0.001, 60))
    cash = {
        "symbol": "511880.SH", "name": "货币ETF", "trade_date": "2026-08-07",
        "close": 100.0, "ma20": 99.99, "ma100": 99.9, "ma200": 99.8,
        "rank": 1, "is_defensive": True, "daily_entry_qualified": True,
        "weekly_entry_qualified": True, "monthly_entry_qualified": True,
        "weekly_qualified": True, "monthly_qualified": True,
        "premium_pct": np.nan, "premium_buy_allowed": True,
        "composite_score": 60.0, "monthly_score": 58.0, "weekly_score": 62.0,
        "ret5": 0.001, "ma20_atr": 0.2, "atr14": 0.02, "prior_high20": 100.0,
        "volatility60": 0.001, "returns60": returns,
    }
    bundle = {"config": config, "etf_ranked": pd.DataFrame([cash])}
    normal_market = {"force_defensive_etf": False, "etf_portfolio_risk": {"weight_scale": 1.0}}
    assert app._multi_timeframe_etf_signals("daily", bundle, normal_market, held_symbols=set()) == []
    assert app._multi_timeframe_etf_signals("weekly", bundle, normal_market, held_symbols=set()) == []
    monthly = app._multi_timeframe_etf_signals("monthly", bundle, normal_market, held_symbols=set())
    assert [signal.symbol for signal in monthly] == ["511880.SH"]

    forced = app._multi_timeframe_etf_signals(
        "daily",
        bundle,
        {"etf_force_cash": True, "etf_portfolio_risk": {"weight_scale": 0.0}},
        held_symbols=set(),
    )
    assert [signal.symbol for signal in forced] == ["511880.SH"]
    assert forced[0].signal_type == "ETF今日现金管理"


def test_multi_timeframe_daily_etf_execution_requires_low_volatility_and_score():
    app = QuantApp()
    config = multi_timeframe_config({})
    returns = pd.Series(np.linspace(-0.01, 0.01, 60))
    base = {
        "symbol": "510300.SH", "name": "沪深300ETF", "trade_date": "2026-08-07",
        "close": 1.20, "ma20": 1.18, "ma100": 1.10, "rank": 1,
        "is_defensive": False, "daily_entry_qualified": True,
        "weekly_entry_qualified": True, "monthly_entry_qualified": True,
        "weekly_qualified": True, "monthly_qualified": True,
        "premium_pct": 0.0, "premium_buy_allowed": True,
        "composite_score": 60.0, "monthly_score": 58.0, "weekly_score": 62.0,
        "ret5": 0.0, "ma20_atr": 0.5, "atr14": 0.03, "prior_high20": 1.22,
        "volatility60": 0.011, "returns60": returns,
    }
    market = {"force_defensive_etf": False, "etf_portfolio_risk": {"weight_scale": 1.0}}

    accepted = app._multi_timeframe_etf_signals(
        "daily", {"config": config, "etf_ranked": pd.DataFrame([base])}, market, held_symbols=set(),
    )
    assert len(accepted) == 1
    assert accepted[0].predicted_sell_price == 1.224

    high_volatility = {**base, "volatility60": 0.013}
    assert app._multi_timeframe_etf_signals(
        "daily", {"config": config, "etf_ranked": pd.DataFrame([high_volatility])}, market,
        held_symbols=set(),
    ) == []

    low_score = {**base, "composite_score": 54.9}
    assert app._multi_timeframe_etf_signals(
        "daily", {"config": config, "etf_ranked": pd.DataFrame([low_score])}, market,
        held_symbols=set(),
    ) == []


def test_multi_timeframe_etf_portfolio_drawdown_persists_cooldown(tmp_path):
    app = QuantApp()
    app.db_path = tmp_path / "quant.sqlite"
    config = multi_timeframe_config({})
    bundle = {"config": config, "etf_ranked": pd.DataFrame()}
    reduce_state = {
        "510300": {"current_weight_pct": 0.5, "close": 93.0, "high_water_price": 100.0,
                   "latest_trade_date": "2026-08-07"},
    }
    reduced = app._multi_timeframe_etf_portfolio_risk(bundle, reduce_state)
    assert reduced["mode"] == "reduce"
    assert reduced["weight_scale"] == 0.5

    cash_state = {
        "510300": {"current_weight_pct": 0.5, "close": 89.0, "high_water_price": 100.0,
                   "latest_trade_date": "2026-08-07"},
    }
    stopped = app._multi_timeframe_etf_portfolio_risk(bundle, cash_state)
    assert stopped["force_cash"] is True
    assert stopped["cooldown_remaining_days"] == 10

    app._multi_timeframe_trading_days_elapsed = lambda start, end: 1
    recovered_state = {
        "510300": {"current_weight_pct": 0.5, "close": 100.0, "high_water_price": 100.0,
                   "latest_trade_date": "2026-08-10"},
    }
    cooling = app._multi_timeframe_etf_portfolio_risk(bundle, recovered_state)
    assert cooling["force_cash"] is True
    assert cooling["cooldown_remaining_days"] == 9


def test_machine_learning_features_do_not_change_when_future_rows_change():
    dates = pd.bdate_range("2025-01-02", periods=190)
    close = pd.Series([10 + index * 0.03 + (index % 7) * 0.01 for index in range(len(dates))])
    history = pd.DataFrame({
        "trade_date": dates,
        "open": close * 0.998,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": 1_000_000 + pd.Series(range(len(dates))) * 100,
        "amount": 200_000_000 + pd.Series(range(len(dates))) * 10_000,
        "turnover_rate": 1.2,
    })
    cutoff = dates[155]
    original = technical_feature_frame(history, "stock")
    changed = history.copy()
    future_mask = changed["trade_date"] > cutoff
    changed.loc[future_mask, ["open", "high", "low", "close"]] *= 8
    changed_features = technical_feature_frame(changed, "stock")
    left = original[original["trade_date"] == cutoff][FEATURE_COLUMNS].reset_index(drop=True)
    right = changed_features[changed_features["trade_date"] == cutoff][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_machine_learning_feature_v3_contains_daily_volume_signals():
    assert FEATURE_VERSION == "3.0"
    assert {
        "volume_change_1d", "volume_ratio_5", "volume_ratio_20", "volume_trend_5_20",
        "amount_change_1d", "amount_ratio_5", "amount_ratio_20", "amount_trend_5_20",
        "price_volume_corr_10", "turnover_rate",
    }.issubset(FEATURE_COLUMNS)


def test_cycle_algorithm_is_registered_and_frontend_lab_is_present():
    catalog = QuantApp().recommendation_algorithm_catalog()
    cycle = next(item for item in catalog["algorithms"] if item["key"] == "cycle_turning")
    assert cycle["label"] == "周期顶底轮回"
    assert cycle["parameters"]["cycle_required"] is True
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    assert "cycleLabPanel" in html
    assert "cycleFullSampleBtn" in html
    assert "cycleMaxValidationRows" in html
    assert "cycleMediumHorizon" in html
    assert "中线周周期" in html
    assert "/api/cycle/train" in html
    assert "/api/cycle/scan" in html


def test_markdown_training_report_renders_headings_and_tables_safely():
    rendered = dashboard_server.markdown_to_html(
        "# 周期报告\n\n### 短线小周期\n\n"
        "| 模型 | 顶部AUC |\n|---|---:|\n| 逻辑回归 | 0.8621 |\n\n"
        "<script>alert('x')</script>"
    )
    assert "<h3>短线小周期</h3>" in rendered
    assert "<table>" in rendered
    assert "<th style='text-align:left'>模型</th>" in rendered
    assert "<td style='text-align:right'>0.8621</td>" in rendered
    assert "|---|---:|" not in rendered
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in rendered


def test_algorithm_report_periods_follow_experiment_and_model_quality_gates(tmp_path):
    experiment_dir = tmp_path / "data" / "historical_experiments" / "walk_forward_test"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "experiment_id": "walk_forward_test",
        "period_ranking": [
            {
                "algorithm_key": "balanced", "algorithm_version": "3.3", "period": period,
                "evaluated_count": 500, "avg_return_pct": 1.2, "profit_factor": 1.3,
                "sample_sufficient": True, "win_rate": 52.0, "avg_max_drawdown_pct": -4.0,
            }
            for period in ["daily", "weekly", "monthly"]
        ],
    }, ensure_ascii=False), encoding="utf-8")
    ml_dir = tmp_path / "data" / "ml_models"
    ml_dir.mkdir(parents=True)
    usable_models = {
        key: {
            "model_key": key, "model_label": key, "is_usable": True,
            "return_usable": True, "probability_usable": False,
        }
        for key in ["xgboost", "gradient_boosting", "random_forest"]
    }
    (ml_dir / "active_manifest.json").write_text(json.dumps({
        "periods": {"weekly": {"models": usable_models}},
    }), encoding="utf-8")
    cycle_dir = tmp_path / "data" / "cycle_models"
    cycle_dir.mkdir(parents=True)
    (cycle_dir / "active_manifest.json").write_text(json.dumps({
        "cycles": {
            key: {"model_key": "extra_trees", "is_usable": True, "top_usable": True, "bottom_usable": True}
            for key in ["short", "medium", "long"]
        },
    }), encoding="utf-8")

    catalog = dashboard_server.algorithm_catalog_payload(root=tmp_path)
    rows = {row["key"]: row for row in catalog["algorithms"]}
    assert rows["balanced"]["available_periods"] == ["daily", "weekly", "monthly"]
    assert rows["cycle_turning"]["available_periods"] == ["daily", "weekly", "monthly"]
    assert rows["cycle_turning"]["period_availability"]["weekly"]["enabled"] is True
    assert "20个交易日" in rows["cycle_turning"]["period_availability"]["weekly"]["reason"]
    assert "ml_random_forest" not in rows
    for key in ["ml_ensemble", "ml_gradient_boosting", "ml_xgboost", "ml_extra_trees", "concentrated_fusion"]:
        assert key not in rows


def test_markdown_documents_are_classified_for_frontend_tabs(tmp_path):
    paths = [
        "data/ml_models/ml_test/机器学习训练报告.md",
        "data/historical_experiments/walk_test/历史盲测报告.md",
        "data/history_update_summary.md",
        "data/reports/daily/daily_test.md",
        "data/reports/weekly/weekly_test.md",
        "data/reports/monthly/monthly_test.md",
        "docs/使用说明.md",
    ]
    for relative in paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# 测试", encoding="utf-8")
    files = dashboard_server.list_markdown_docs(root=tmp_path)
    categories = {item["category"] for item in files}
    assert {"training", "historical", "data_signal", "daily", "weekly", "monthly", "guide"}.issubset(categories)
    counts = {item["key"]: item["count"] for item in dashboard_server.markdown_category_catalog(files)}
    assert counts["all"] == 7
    assert counts["training"] == 1
    assert counts["daily"] == 1


def test_cycle_training_config_requires_longer_long_cycle():
    config = validate_cycle_training_config({
        "models": ["logistic_regression"],
        "cycles": ["short", "long"],
        "asset_types": ["stock"],
        "stock_sample_size": 5,
        "etf_sample_size": 1,
        "short_horizon": 8,
        "short_lookback": 20,
        "long_horizon": 40,
        "long_lookback": 80,
    })
    assert config["short_horizon"] < config["long_horizon"]
    assert config["short_lookback"] < config["long_lookback"]
    assert config["short_horizon"] < config["medium_horizon"] < config["long_horizon"]
    assert config["short_lookback"] < config["medium_lookback"] < config["long_lookback"]


def test_cycle_training_zero_sample_size_means_full_current_pool():
    config = validate_cycle_training_config({
        "models": ["logistic_regression"],
        "cycles": ["short"],
        "asset_types": ["stock", "etf"],
        "stock_sample_size": 0,
        "etf_sample_size": 0,
    })
    assert config["stock_sample_size"] == 0
    assert config["etf_sample_size"] == 0


def test_cycle_new_full_sample_models_fit_and_return_probabilities():
    assert "balanced_gradient_boosting" in CYCLE_MODEL_LABELS
    assert "calibrated_sgd" not in CYCLE_MODEL_LABELS
    rng = np.random.default_rng(20260730)
    features = pd.DataFrame(rng.normal(size=(120, len(CYCLE_FEATURE_COLUMNS))), columns=CYCLE_FEATURE_COLUMNS)
    target = pd.Series(([0, 0, 0, 1] * 30), dtype=int)
    for model_key in ["balanced_gradient_boosting"]:
        classifier = _fit_classifier(model_key, 20260730, features, target)
        probability = classifier.predict_proba(features.iloc[:8])[:, 1]
        assert np.isfinite(probability).all()
        assert ((probability >= 0) & (probability <= 1)).all()


def test_cycle_schema_keeps_training_runs_and_model_ranking(tmp_path):
    db_path = tmp_path / "cycle.sqlite"
    with sqlite3.connect(db_path) as conn:
        ensure_cycle_schema(conn)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"cycle_training_runs", "cycle_model_registry"}.issubset(tables)


def test_cycle_labels_use_only_past_features_and_keep_top_bottom_targets():
    dates = pd.bdate_range("2025-01-02", periods=240)
    close = pd.Series([10 + index * 0.015 + ((index % 11) - 5) * 0.03 for index in range(len(dates))])
    history = pd.DataFrame({
        "symbol": "600001.SH",
        "trade_date": dates,
        "open": close * 0.999,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": 1_000_000 + pd.Series(range(len(dates))) * 100,
        "amount": 200_000_000 + pd.Series(range(len(dates))) * 10_000,
        "turnover_rate": 1.2,
        "asset_type": "stock",
    })
    cfg = validate_cycle_training_config({
        "models": ["logistic_regression"],
        "cycles": ["short"],
        "asset_types": ["stock"],
        "stock_sample_size": 1,
        "etf_sample_size": 1,
        "short_horizon": 8,
        "short_lookback": 20,
        "min_training_rows": 300,
        "min_validation_rows": 100,
    })
    features = cycle_feature_frame(history, "stock")
    changed = history.copy()
    changed.loc[changed["trade_date"] > dates[180], ["open", "high", "low", "close"]] *= 7
    changed_features = cycle_feature_frame(changed, "stock")
    left = features[features["trade_date"] == dates[170]][CYCLE_FEATURE_COLUMNS].reset_index(drop=True)
    right = changed_features[changed_features["trade_date"] == dates[170]][CYCLE_FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    dataset = build_cycle_training_dataset(history, "short", cfg)
    assert {"target_top", "target_bottom"}.issubset(dataset.columns)


def test_volume_scoring_rewards_price_volume_confirmation_and_low_buy_contraction():
    app = QuantApp()
    trend_up = app._volume_score_adjustment({
        "volume_ratio_5": 1.5, "volume_ratio_20": 1.5,
        "amount_ratio_5": 1.5, "amount_ratio_20": 1.5,
        "ret1": 0.02, "ret5": 0.06,
    }, "trend")
    trend_down = app._volume_score_adjustment({
        "volume_ratio_5": 1.5, "volume_ratio_20": 1.5,
        "amount_ratio_5": 1.5, "amount_ratio_20": 1.5,
        "ret1": -0.03, "ret5": -0.06,
    }, "trend")
    low_buy_contraction = app._volume_score_adjustment({
        "volume_ratio_5": 0.75, "volume_ratio_20": 0.80,
        "amount_ratio_5": 0.78, "amount_ratio_20": 0.82,
        "ret1": -0.02, "ret5": -0.05,
    }, "low_buy")
    low_buy_selloff = app._volume_score_adjustment({
        "volume_ratio_5": 1.6, "volume_ratio_20": 1.5,
        "amount_ratio_5": 1.7, "amount_ratio_20": 1.6,
        "ret1": -0.04, "ret5": -0.08,
    }, "low_buy")
    assert trend_up > trend_down
    assert low_buy_contraction > low_buy_selloff


def test_machine_learning_schema_and_training_config_validation(tmp_path):
    db_path = tmp_path / "ml.sqlite"
    with sqlite3.connect(db_path) as conn:
        ensure_ml_schema(conn)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"ml_training_runs", "ml_model_registry", "ml_prediction_log"}.issubset(tables)
    config = validate_ml_training_config({
        "models": ["gradient_boosting", "xgboost"],
        "periods": ["daily", "monthly"],
        "validation_folds": 2,
        "max_training_rows": 10000,
    })
    assert config["models"] == ["gradient_boosting", "xgboost"]
    assert config["periods"] == ["daily", "monthly"]


def test_ml_status_only_exposes_configured_models_and_periods(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True)
    (config_dir / "strategy.yaml").write_text(
        "machine_learning:\n"
        "  models: [gradient_boosting]\n"
        "  periods: [weekly]\n",
        encoding="utf-8",
    )
    payload = ml_status_payload(tmp_path)
    assert [row["key"] for row in payload["model_catalog"]] == ["gradient_boosting"]
    assert [row["key"] for row in payload["period_catalog"]] == ["weekly"]


def test_machine_learning_validates_return_and_probability_capabilities_independently():
    config = validate_ml_training_config({})
    return_metrics = {
        "validation_rows": 60000,
        "mae": 14.0,
        "baseline_mae": 13.4,
        "rank_ic": 0.06,
        "auc": 0.49,
        "directional_accuracy": 0.50,
        "long_short_spread": 7.0,
        "top_quantile_return": 2.0,
        "composite_score": 0.2,
    }
    return_capability = _model_capability_metrics(return_metrics, config)
    assert return_capability["return_usable"] is True
    assert return_capability["probability_usable"] is False
    assert return_capability["is_usable"] is True

    probability_metrics = {
        "validation_rows": 60000,
        "mae": 6.2,
        "baseline_mae": 6.1,
        "rank_ic": -0.01,
        "auc": 0.52,
        "directional_accuracy": 0.53,
        "long_short_spread": -1.0,
        "top_quantile_return": 1.0,
        "composite_score": 0.1,
    }
    probability_capability = _model_capability_metrics(probability_metrics, config)
    assert probability_capability["return_usable"] is False
    assert probability_capability["probability_usable"] is True
    assert probability_capability["is_usable"] is True


def test_machine_learning_challenger_does_not_replace_better_incumbent(tmp_path):
    root = tmp_path
    active_path = root / "data" / "ml_models" / "active_manifest.json"
    active_path.parent.mkdir(parents=True)
    incumbent_row = {
        "model_key": "random_forest",
        "model_label": "随机森林",
        "artifact_path": "data/ml_models/old/daily_random_forest.joblib",
        "source_training_run_id": "old",
        "is_usable": True,
        "return_usable": True,
        "probability_usable": False,
        "activation_quality_score": 0.80,
        "return_quality_score": 0.80,
        "probability_quality_score": 0.0,
        "composite_score": 0.20,
        "validation_rows": 60000,
        "mae": 6.0,
        "baseline_mae": 6.1,
        "rank_ic": 0.06,
        "auc": 0.50,
        "directional_accuracy": 0.50,
        "long_short_spread": 4.0,
        "top_quantile_return": 2.0,
    }
    active_path.write_text(json.dumps({
        "training_run_id": "old",
        "periods": {
            "daily": {
                "period": "daily",
                "risk_artifact_path": "data/ml_models/old/daily_risk.joblib",
                "models": {"random_forest": incumbent_row},
            }
        },
    }), encoding="utf-8")
    candidate = {
        "training_run_id": "new",
        "created_at": "2026-07-29T00:00:00",
        "completed_at": "2026-07-29T00:01:00",
        "periods": {
            "daily": {
                "period": "daily",
                "risk_artifact_path": "data/ml_models/new/daily_risk.joblib",
                "models": {
                "random_forest": {
                    "model_key": "random_forest",
                    "artifact_path": "data/ml_models/new/daily_random_forest.joblib",
                        "validation_rows": 60000,
                        "mae": 6.2,
                        "baseline_mae": 6.1,
                        "rank_ic": 0.03,
                        "auc": 0.50,
                        "directional_accuracy": 0.50,
                        "long_short_spread": 1.0,
                        "top_quantile_return": 0.5,
                        "composite_score": 0.05,
                    }
                },
            }
        },
    }
    active, promotion = promote_ml_manifest(root, candidate, validate_ml_training_config({}))
    selected = active["periods"]["daily"]["models"]["random_forest"]
    assert selected["source_training_run_id"] == "old"
    assert promotion["promoted_any"] is False


def test_dashboard_keeps_only_machine_learning_status_and_full_revalidation_action():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    assert "/api/ml/status" in html
    assert "/api/ml/update-and-revalidate" in html
    assert "data-today-ml-revalidate" in html
    assert "全部模型、全部周期和最大样本" in html
    for retired_marker in [
        'id="mlTrainingPanel"', 'id="mlModels"', 'id="mlPeriods"',
        'id="mlValidationFolds"', "'/api/ml/train'",
    ]:
        assert retired_marker not in html


def test_vnpy_test_buttons_live_in_system_module_and_history_shortcut_is_removed():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    command_panel = html[:html.index('class="panel module-switcher"')]
    system_panel_start = html.index('id="vnpyPanel"')
    system_panel_end = html.index("</section>", system_panel_start)
    system_panel = html[system_panel_start:system_panel_end]

    assert 'id="algorithmHistoryBtn"' not in html
    assert 'data-command="test_vnpy"' not in command_panel
    assert 'data-command="test_gateway"' not in command_panel
    assert 'data-command="test_vnpy"' in system_panel
    assert 'data-command="test_gateway"' in system_panel


def test_run_all_reports_button_and_batch_generation(monkeypatch):
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    assert 'data-command="run_all_reports"' in html
    assert "一键生成所有报告" in html

    monkeypatch.setattr(dashboard_server, "algorithm_catalog_payload", lambda root=None: {
        "ok": True,
        "algorithms": [
            {
                "key": "balanced",
                "label": "综合平衡",
                "period_availability": {
                    "daily": {"enabled": True},
                    "weekly": {"enabled": True},
                    "monthly": {"enabled": False, "reason": "月报不可用"},
                },
            },
        ],
    })
    events = []
    monkeypatch.setattr(dashboard_server, "record_task_event", lambda payload, db_path=None: events.append(payload) or {"ok": True})
    monkeypatch.setattr(dashboard_server, "sync_report_files", lambda *args, **kwargs: {"ok": True})

    prepared = []

    class FakeApp:
        def prepare_report_batch(self, jobs):
            prepared.append(list(jobs))
            return {"requested": len(jobs), "loaded": len(jobs)}

        def run(self, period, scope="all", algorithm=None):
            return dashboard_server.ROOT / "data" / "reports" / period / f"{scope}_{algorithm}.md"

    monkeypatch.setattr(dashboard_server, "QuantApp", FakeApp)

    default_jobs, default_skipped = dashboard_server.all_report_jobs()
    jobs, skipped = dashboard_server.all_report_jobs(scopes=("all", "cyb"))
    result = dashboard_server.generate_all_reports(task_id="batch-test")

    assert len(default_jobs) == 2
    assert {row["scope"] for row in default_jobs} == {"all"}
    assert len(default_skipped) == 1
    assert len(jobs) == 4
    assert len(skipped) == 1
    assert result["ok"] is True
    assert result["generated"] == 2
    assert result["skipped"] == 1
    assert len(prepared) == 1
    assert result["preparation"]["loaded"] == 2
    assert events[0]["action"] == "begin"
    assert events[-1]["action"] == "complete"


def test_generate_all_reports_retries_transient_generation_and_sync_errors(monkeypatch):
    monkeypatch.setattr(dashboard_server, "algorithm_catalog_payload", lambda root=None: {
        "ok": True,
        "algorithms": [{
            "key": "balanced",
            "label": "综合平衡",
            "period_availability": {
                "daily": {"enabled": True},
                "weekly": {"enabled": False, "reason": "测试不运行"},
                "monthly": {"enabled": False, "reason": "测试不运行"},
            },
        }],
    })
    events = []
    monkeypatch.setattr(
        dashboard_server,
        "record_task_event",
        lambda payload, db_path=None: events.append(payload) or {"ok": True},
    )
    calls = {"run": 0, "sync": 0}

    class FlakyApp:
        data_cfg = {
            "report_generation_retries": 2,
            "report_sync_retries": 2,
            "report_retry_delay_seconds": 0,
        }

        def prepare_report_batch(self, jobs):
            return {"requested": len(jobs), "loaded": len(jobs)}

        def run(self, period, scope="all", algorithm=None):
            calls["run"] += 1
            if calls["run"] == 1:
                raise OSError("temporary report write failure")
            return dashboard_server.ROOT / "data" / "reports" / period / f"{scope}_{algorithm}.md"

    def flaky_sync(*_args, **_kwargs):
        calls["sync"] += 1
        if calls["sync"] == 1:
            raise PermissionError("temporary file lock")
        return {"ok": True}

    monkeypatch.setattr(dashboard_server, "QuantApp", FlakyApp)
    monkeypatch.setattr(dashboard_server, "sync_report_files", flaky_sync)

    result = dashboard_server.generate_all_reports(
        task_id="batch-retry-test",
        periods=("daily",),
    )

    assert result["ok"] is True
    assert result["generated"] == 1
    assert result["failed"] == 0
    assert result["reports"][0]["attempts"] == 2
    assert calls == {"run": 2, "sync": 2}
    assert any("第1次失败" in str(event.get("current_step") or "") for event in events)
    assert events[-1]["action"] == "complete"


def test_scheduler_skips_manual_only_reports(monkeypatch):
    availability = {
        "daily": {"enabled": False, "reason": "日报不可用"},
        "weekly": {"enabled": True},
        "monthly": {"enabled": False, "reason": "月报不可用"},
    }
    monkeypatch.setattr(dashboard_server, "algorithm_catalog_payload", lambda root=None: {
        "ok": True,
        "algorithms": [
            {
                "key": "balanced", "label": "综合平衡", "parameters": {},
                "period_availability": availability,
            },
            {
                "key": "manual_research", "label": "人工研究算法",
                "parameters": {"automatic_report_update": False},
                "period_availability": availability,
            },
        ],
    })

    manual_jobs, _ = dashboard_server.all_report_jobs(source="web")
    scheduled_jobs, scheduled_skipped = dashboard_server.all_report_jobs(source="scheduler")

    assert {row["algorithm"] for row in manual_jobs} == {"balanced", "manual_research"}
    assert {row["algorithm"] for row in scheduled_jobs} == {"balanced"}
    assert any(
        row["algorithm"] == "manual_research" and "仅人工更新" in row["reason"]
        for row in scheduled_skipped
    )


def test_fresh_aux_cache_skips_network_and_is_reused(monkeypatch):
    app = QuantApp()
    app.force_data_refresh = False
    frames = {
        "lhb": pd.DataFrame({"value": [1]}),
        "margin": pd.DataFrame({"value": [2]}),
        "announcements": pd.DataFrame({"value": [3]}),
        "northbound": pd.DataFrame({"value": [4]}),
    }
    monkeypatch.setattr(app, "_read_cache", lambda category, *_args, **_kwargs: frames[category])
    monkeypatch.setattr(app, "_load_akshare", lambda: (_ for _ in ()).throw(AssertionError("network should not be used")))

    first = app._load_aux_data()
    second = app._load_aux_data()

    assert first is second
    assert {key: len(value) for key, value in first.items()} == {key: 1 for key in frames}


def test_period_signal_candidates_are_reused(monkeypatch):
    app = QuantApp()
    universe = pd.DataFrame([{"symbol": "000001.SZ", "name": "测试股票"}])
    monkeypatch.setattr(app, "_stock_universe_for_scope", lambda _scope: universe)
    monkeypatch.setattr(app, "_etf_universe", lambda: pd.DataFrame(columns=["symbol", "name"]))
    monkeypatch.setattr(app, "_get_stock_hist", lambda _symbol: pd.DataFrame({"trade_date": [dt.date(2026, 8, 7)], "close": [10.0]}))
    calls = []

    def fake_score(symbol, name, _hist, period):
        calls.append((symbol, period))
        return [SignalRow(
            symbol=symbol,
            name=name,
            asset_type="stock",
            strategy_name="weekly_trend_continuation",
            signal_type="test",
            score=80,
            entry_price=10,
            invalid_price=9,
            stop_loss=9,
            take_profit_rule="test",
            max_position_pct=0.1,
            reason="test",
            risk_note="test",
            predicted_sell_price=12,
        )]

    monkeypatch.setattr(app, "_score_stock_for_period", fake_score)
    first, _ = app._collect_period_signals("weekly", "all")
    second, _ = app._collect_period_signals("weekly", "all")

    assert calls == [("000001.SZ", "weekly")]
    assert first[0] == second[0]
    assert first[0] is not second[0]


def test_history_table_sync_updates_only_recent_rows(tmp_path):
    folder = tmp_path / "stock_hist"
    folder.mkdir()
    first_path = folder / "000001_SZ.csv"
    second_path = folder / "600000_SH.csv"
    columns = ["trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
    pd.DataFrame([
        ["2026-08-06", 10, 11, 9, 10.5, 100, 1000, 1.0],
        ["2026-08-07", 10.5, 12, 10, 11.5, 120, 1300, 1.1],
    ], columns=columns).to_csv(first_path, index=False)
    pd.DataFrame([
        ["2026-08-06", 20, 21, 19, 20.5, 200, 2000, 1.0],
        ["2026-08-07", 20.5, 22, 20, 21.5, 220, 2300, 1.1],
    ], columns=columns).to_csv(second_path, index=False)

    db_path = tmp_path / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        assert update_all_data_script.sync_history_table(conn, "stock_hist", folder, overlap_days=2) == 4

    pd.DataFrame([
        ["2026-08-06", 10, 11, 9, 10.5, 100, 1000, 1.0],
        ["2026-08-07", 10.5, 12, 10, 11.6, 120, 1300, 1.1],
        ["2026-08-10", 11.6, 12.5, 11.4, 12.0, 150, 1800, 1.2],
    ], columns=columns).to_csv(first_path, index=False)

    with sqlite3.connect(db_path) as conn:
        assert update_all_data_script.sync_history_table(conn, "stock_hist", folder, overlap_days=2) == 5
        rows = conn.execute(
            "SELECT symbol, trade_date, close FROM stock_hist ORDER BY symbol, trade_date"
        ).fetchall()
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(stock_hist)")}

    assert rows[-1] == ("600000.SH", "2026-08-07", 21.5)
    assert ("000001.SZ", "2026-08-07", 11.6) in rows
    assert ("000001.SZ", "2026-08-10", 12.0) in rows
    assert "idx_stock_hist_symbol_trade_date" in indexes


def test_task_history_persists_duration_and_failure_step(tmp_path):
    db_path = tmp_path / "tasks.sqlite"
    task_id = "test-task-1"
    dashboard_server.record_task_event({
        "action": "begin", "task_id": task_id, "label": "测试任务", "detail": "开始",
    }, db_path)
    dashboard_server.record_task_event({
        "action": "step", "task_id": task_id, "label": "测试任务", "current_step": "拉取行情",
    }, db_path)
    dashboard_server.record_task_event({
        "action": "failed", "task_id": task_id, "label": "测试任务",
        "detail": "数据源连接失败", "duration_ms": 1234,
    }, db_path)
    payload = dashboard_server.task_history_payload(10, db_path)
    row = payload["runs"][0]
    assert row["status"] == "failed"
    assert row["duration_ms"] == 1234
    assert row["failure_step"] == "拉取行情"
    assert row["error"] == "数据源连接失败"


def test_task_history_paginates_and_deletes_finished_rows(tmp_path):
    db_path = tmp_path / "tasks.sqlite"
    for index in range(25):
        task_id = f"task-{index:02d}"
        dashboard_server.record_task_event({
            "action": "begin", "task_id": task_id, "label": f"任务{index}",
            "started_at": f"2026-08-05T10:{index:02d}:00",
        }, db_path)
        dashboard_server.record_task_event({
            "action": "complete", "task_id": task_id, "label": f"任务{index}",
        }, db_path)
    dashboard_server.record_task_event({
        "action": "begin", "task_id": "running-task", "label": "执行中任务",
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
    }, db_path)

    first_page = dashboard_server.task_history_payload(page=1, page_size=20, db_path=db_path)
    second_page = dashboard_server.task_history_payload(page=2, page_size=20, db_path=db_path)

    assert first_page["total"] == 26
    assert first_page["total_pages"] == 2
    assert len(first_page["runs"]) == 20
    assert len(second_page["runs"]) == 6

    result = dashboard_server.delete_task_history(["task-00", "task-01", "running-task"], db_path)
    after = dashboard_server.task_history_payload(page=1, page_size=20, db_path=db_path)

    assert result["deleted"] == 2
    assert result["skipped_running"] == 1
    assert after["total"] == 24


def test_task_history_recovers_stale_heartbeat_and_can_delete_all(tmp_path):
    db_path = tmp_path / "tasks.sqlite"
    dashboard_server.record_task_event({
        "action": "begin", "task_id": "stale-task", "label": "失联任务", "category": "general",
    }, db_path)
    old = (dt.datetime.now() - dt.timedelta(hours=3)).isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE system_task_runs SET last_event_at=? WHERE task_id='stale-task'", (old,))
    payload = dashboard_server.task_history_payload(db_path=db_path)
    row = payload["runs"][0]
    assert row["status"] == "failed"
    assert "心跳" in row["error"]
    result = dashboard_server.delete_task_history(db_path=db_path, delete_all=True)
    assert result["deleted"] == 1
    assert dashboard_server.task_history_payload(db_path=db_path)["total"] == 0


def test_task_history_concurrent_events_do_not_raise_database_locked(tmp_path):
    db_path = tmp_path / "concurrent-tasks.sqlite"
    errors = []

    def write_task(index):
        try:
            task_id = f"parallel-{index}"
            dashboard_server.record_task_event({
                "action": "begin", "task_id": task_id, "label": f"并发任务{index}",
            }, db_path)
            dashboard_server.record_task_event({
                "action": "complete", "task_id": task_id, "label": f"并发任务{index}",
            }, db_path)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write_task, args=(index,)) for index in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert dashboard_server.task_history_payload(db_path=db_path)["total"] == 12


def test_task_history_terminate_only_running_and_preserves_terminated_status(tmp_path):
    db_path = tmp_path / "terminate-tasks.sqlite"
    assert dashboard_server.terminate_task("missing-task", db_path)["status"] == 404

    dashboard_server.record_task_event({
        "action": "begin", "task_id": "finished-task", "label": "已完成任务",
    }, db_path)
    dashboard_server.record_task_event({
        "action": "complete", "task_id": "finished-task", "label": "已完成任务",
    }, db_path)
    assert dashboard_server.terminate_task("finished-task", db_path)["status"] == 409

    dashboard_server.record_task_event({
        "action": "begin", "task_id": "running-to-stop", "label": "执行中任务",
        "current_step": "执行测试步骤",
    }, db_path)
    result = dashboard_server.terminate_task("running-to-stop", db_path)
    assert result["ok"] is True
    assert result["status"] == "terminated"
    assert dashboard_server._task_cancelled("running-to-stop") is True

    ignored = dashboard_server.record_task_event({
        "action": "complete", "task_id": "running-to-stop", "label": "执行中任务",
    }, db_path)
    row = dashboard_server.task_history_payload(db_path=db_path)["runs"][0]
    assert ignored["ignored"] is True
    assert row["status"] == "terminated"
    assert row["process_id"] is None


def test_dashboard_initialization_serializes_database_modules_and_isolates_failures():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    start = html.index("async function initializeDashboard()")
    end = html.index("initializeDashboard().catch", start)
    initialization = html[start:end]

    assert "await loadStatus({ refreshReport: true });" in initialization
    assert "for (const [label, loader] of modules)" in initialization
    assert "await loader();" in initialization
    assert "Promise.all([" not in initialization
    assert "failOperation('部分模块初始化'" in initialization


def test_etf_classification_covers_common_unclassified_themes():
    assert classify_etf("券商ETF")[:2] == ("行业", "金融")
    assert classify_etf("电网设备ETF")[:2] == ("行业", "公用事业")
    assert classify_etf("纳斯达克ETF")[:2] == ("跨境", "海外")


def test_freshness_flags_stale_quotes_reports_and_models(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True)
    (config_dir / "strategy.yaml").write_text(
        "machine_learning:\n"
        "  models: [gradient_boosting]\n"
        "  periods: [weekly]\n"
        "  retrain_max_age_days: 7\n",
        encoding="utf-8",
    )
    now = dt.datetime(2026, 8, 3, 14, 0, 0)
    for relative, timestamp in [
        ("data/cache/spot/stock_zh_a_spot_em.csv", dt.datetime(2026, 7, 29, 12).timestamp()),
        ("data/cache/spot/fund_etf_spot_em.csv", dt.datetime(2026, 8, 3, 10).timestamp()),
        ("data/reports/daily/report.md", now.timestamp()),
        ("data/reports/weekly/report.md", now.timestamp()),
        ("data/reports/monthly/report.md", now.timestamp()),
    ]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test", encoding="utf-8")
        os.utime(path, (timestamp, timestamp))
    for relative, completed_at in [
        ("data/ml_models/active_manifest.json", "2026-07-01T10:00:00"),
        ("data/cycle_models/active_manifest.json", "2026-08-03T10:00:00"),
    ]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"completed_at": completed_at}), encoding="utf-8")

    payload = dashboard_server.freshness_payload(now=now, root=tmp_path)
    items = {row["key"]: row for row in payload["items"]}
    assert items["stock_spot"]["status"] == "stale"
    assert items["etf_spot"]["status"] == "fresh"
    assert items["report_daily"]["status"] == "fresh"
    assert items["ml_model"]["status"] == "stale"
    assert items["cycle_model"]["status"] == "fresh"


def test_freshness_includes_data_update_list_refresh_errors(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (tmp_path / "lists").mkdir(parents=True)
    for rel in [
        "lists/stocks.csv",
        "lists/etfs.csv",
        "data/cache/spot/stock_zh_a_spot_em.csv",
        "data/cache/spot/fund_etf_spot_em.csv",
    ]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
        os.utime(path, (dt.datetime(2026, 8, 1, 12).timestamp(), dt.datetime(2026, 8, 1, 12).timestamp()))
    (tmp_path / "data" / "data_update_summary.json").write_text(
        json.dumps({
            "list_refresh": {
                "stock": {"ok": False, "error": "ProxyError: 代理失败"},
                "etf": {"ok": True, "error": ""},
            }
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    payload = dashboard_server.freshness_payload(root=tmp_path)
    items = {row["key"]: row for row in payload["items"]}
    assert "ProxyError" in items["stock_list"]["message"]
    assert "ProxyError" in items["stock_spot"]["message"]


def test_dashboard_contains_today_brief_freshness_and_permanent_task_history():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "todayBriefPanel", "todayBriefHeadline", "todayActionCards", "freshnessGrid",
        "taskHistoryPanel", "taskHistorySummary", "taskHistoryTable", "taskHistoryRefreshBtn",
        "taskHistoryDeleteBtn", "taskHistoryDeleteAllBtn", "taskHistoryPager",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/task-history/event" in html
    assert "/api/task-history/delete" in html
    assert "/api/task-history/terminate" in html
    assert 'data-task-terminate-id=' in html
    assert "终止任务" in html
    assert "<th>操作</th>" in html
    assert "失败步骤" in html


def test_platform_branding_is_consistent_in_frontend_and_report_config():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    report_config = (dashboard_server.ROOT / "configs" / "report.yaml").read_text(encoding="utf-8")

    assert "<title>星枢量化</title>" in html
    assert 'id="platformTitle">星枢量化</h1>' in html
    assert "星枢量化数据库" in html
    assert "data.platform?.name || '星枢量化'" in html
    assert "report_title: 星枢量化信号报告" in report_config


def test_update_stocks_falls_back_when_eastmoney_spot_fails(tmp_path):
    class DummyAk:
        def stock_zh_a_spot_em(self):
            raise RuntimeError("ProxyError: eastmoney blocked")

        def stock_zh_a_spot(self):
            return pd.DataFrame({
                "代码": ["sh600001", "sz000001", "sz300001"],
                "名称": ["测试A", "测试B", "测试C"],
                "最新价": [10.5, 11.2, 12.3],
                "涨跌幅": [1.2, -0.4, 3.5],
                "成交额": [120000000, 150000000, 180000000],
            })

        def stock_info_a_code_name(self):
            return pd.DataFrame({"代码": ["600001", "000001", "300001"], "名称": ["测试A", "测试B", "测试C"]})

    out = update_stocks(DummyAk(), root=tmp_path)

    # 备用接口没有总市值时不将未知标的误判为100亿元以上。
    assert out.empty
    assert (tmp_path / "lists" / "stocks.csv").exists()


def test_update_stocks_uses_tencent_market_caps_and_preserves_them_on_later_fallback(tmp_path):
    class TencentAk:
        def stock_zh_a_spot_em(self):
            raise RuntimeError("eastmoney blocked")

        def stock_zh_a_spot_tx(self):
            return pd.DataFrame({
                "code": ["sh600001", "sz000001"],
                "name": ["测试A", "测试B"],
                "zsz": [1200.0, 800.0],
                "ltsz": [900.0, 600.0],
                "turnover": [12345.0, 23456.0],
                "zxj": [10.5, 11.2],
                "zdf": [1.2, -0.4],
                "pe_ttm": [12.0, 15.0],
                "pn": [1.1, 1.3],
            })

    first = update_stocks(TencentAk(), root=tmp_path)
    assert first["market_cap"].tolist() == [120_000_000_000.0, 80_000_000_000.0]
    assert first["float_market_cap"].tolist() == [90_000_000_000.0, 60_000_000_000.0]

    class NameOnlyAk:
        def stock_zh_a_spot_em(self):
            raise RuntimeError("eastmoney blocked")

        def stock_zh_a_spot_tx(self):
            raise RuntimeError("tencent blocked")

        def stock_zh_a_spot(self):
            raise RuntimeError("sina blocked")

        def stock_info_a_code_name(self):
            return pd.DataFrame({"代码": ["600001", "000001"], "名称": ["测试A", "测试B"]})

    second = update_stocks(NameOnlyAk(), root=tmp_path)
    assert second["market_cap"].tolist() == [120_000_000_000.0, 80_000_000_000.0]


def test_update_universe_lists_keep_every_qualified_instrument_without_fixed_caps(tmp_path):
    stock_count = 1005
    etf_count = 105

    class FullUniverseAk:
        def stock_zh_a_spot_em(self):
            raise RuntimeError("eastmoney blocked")

        def stock_zh_a_spot_tx(self):
            return pd.DataFrame({
                "code": [f"sh{600000 + index:06d}" for index in range(stock_count)],
                "name": [f"合格股票{index}" for index in range(stock_count)],
                "zsz": [101.0 + index / 100 for index in range(stock_count)],
                "ltsz": [100.0 for _ in range(stock_count)],
                "turnover": [20_000.0 for _ in range(stock_count)],
                "zxj": [10.0 for _ in range(stock_count)],
                "zdf": [0.0 for _ in range(stock_count)],
            })

        def fund_etf_spot_em(self):
            return pd.DataFrame({
                "代码": [f"{510000 + index:06d}" for index in range(etf_count)],
                "名称": [f"合格ETF{index}" for index in range(etf_count)],
                "总市值": [MIN_ETF_SCALE + index for index in range(etf_count)],
                "成交额": [100_000_000 for _ in range(etf_count)],
                "最新价": [1.0 for _ in range(etf_count)],
                "涨跌幅": [0.0 for _ in range(etf_count)],
            })

    ak = FullUniverseAk()
    stocks = update_stocks(ak, root=tmp_path)
    etfs = update_etfs(ak, root=tmp_path)

    assert len(stocks) == stock_count
    assert len(etfs) == etf_count
    assert stocks["market_cap"].min() >= MIN_STOCK_MARKET_CAP
    assert etfs["scale"].min() >= MIN_ETF_SCALE


def test_update_universe_lists_can_rebuild_from_complete_spot_cache(tmp_path):
    stock_spot = tmp_path / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
    etf_spot = tmp_path / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"
    stock_spot.parent.mkdir(parents=True)
    pd.DataFrame({
        "代码": ["600001", "600002", "600003"],
        "名称": ["合格股", "ST风险股", "小市值股"],
        "总市值": [12_000_000_000, 20_000_000_000, 9_000_000_000],
        "流通市值": [11_000_000_000, 18_000_000_000, 8_000_000_000],
        "成交额": [100_000_000, 100_000_000, 100_000_000],
        "最新价": [10.0, 10.0, 10.0],
        "涨跌幅": [0.0, 0.0, 0.0],
    }).to_csv(stock_spot, index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "代码": ["510001", "510002"], "名称": ["合格ETF", "小规模ETF"],
        "总市值": [12_000_000_000, 9_000_000_000],
        "成交额": [100_000_000, 100_000_000], "最新价": [1.0, 1.0], "涨跌幅": [0.0, 0.0],
    }).to_csv(etf_spot, index=False, encoding="utf-8-sig")

    class OfflineAk:
        def __getattr__(self, _name):
            def unavailable():
                raise RuntimeError("offline")
            return unavailable

    assert update_stocks(OfflineAk(), root=tmp_path)["code"].tolist() == ["600001"]
    assert update_etfs(OfflineAk(), root=tmp_path)["code"].tolist() == ["510001"]


def test_current_pool_uses_full_csv_lists_without_legacy_inline_seeds():
    app = QuantApp()
    assert app.data_cfg["stock_pool_file"] == "lists/stocks.csv"
    assert app.data_cfg["etf_pool_file"] == "lists/etfs.csv"
    assert "stock_seed_universe" not in app.data_cfg
    assert "etf_universe" not in app.data_cfg
    stocks = app._stock_universe_for_scope("all")
    etfs = app._etf_universe()
    assert not stocks.empty
    assert not etfs.empty
    assert (stocks["market_cap"] >= MIN_STOCK_MARKET_CAP).all()
    assert not stocks["name"].str.contains(r"ST|退", case=False, regex=True, na=False).any()
    assert (etfs["scale"] >= MIN_ETF_SCALE).all()


def _write_pool_test_environment(tmp_path):
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "lists").mkdir(parents=True)
    (tmp_path / "data" / "cache" / "spot").mkdir(parents=True)
    (tmp_path / "configs" / "data.yaml").write_text(
        "stock_pool_file: lists/stocks.csv\netf_pool_file: lists/etfs.csv\n",
        encoding="utf-8",
    )
    pd.DataFrame([{
        "code": "600000", "name": "浦发银行", "enabled": True,
        "market_cap": 100.0, "float_market_cap": 90.0, "amount": 10.0,
        "price": 10.0, "pct_change": 0.1, "industry": "银行",
        "category": "金融核心", "note": "自动基础池",
    }]).to_csv(tmp_path / "lists" / "stocks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(columns=[
        "code", "name", "enabled", "type", "category", "tracking", "scale",
        "amount", "price", "pct_change", "note",
    ]).to_csv(tmp_path / "lists" / "etfs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "代码": "600519", "名称": "贵州茅台", "最新价": 1500.0, "涨跌幅": 1.2,
        "成交额": 2_000_000_000, "总市值": 1_900_000_000_000,
        "流通市值": 1_900_000_000_000,
    }]).to_csv(tmp_path / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "代码": "510300", "名称": "沪深300ETF华泰柏瑞", "最新价": 4.5, "涨跌幅": 0.5,
        "成交额": 3_000_000_000, "总市值": 120_000_000_000,
    }]).to_csv(tmp_path / "data" / "cache" / "spot" / "fund_etf_spot_em.csv", index=False, encoding="utf-8-sig")
    return tmp_path / "data" / "quant_data.sqlite"


def test_frontend_can_search_and_add_stock_to_csv_and_database(tmp_path):
    db_path = _write_pool_test_environment(tmp_path)

    search_by_name = dashboard_server.search_pool_candidates("贵州茅台", "stock", tmp_path, db_path)
    search_by_code = dashboard_server.search_pool_candidates("600519", "stock", tmp_path, db_path)
    assert [(row["code"], row["name"]) for row in search_by_name["candidates"]] == [("600519", "贵州茅台")]
    assert search_by_code["candidates"][0]["code"] == "600519"

    result = dashboard_server.add_pool_instrument("贵州茅台", "stock", tmp_path, db_path)
    assert result["ok"] is True
    assert result["added"] is True
    assert result["manual_preserved"] is True
    stocks = pd.read_csv(tmp_path / "lists" / "stocks.csv", dtype={"code": str})
    added = stocks[stocks["code"] == "600519"].iloc[0]
    assert bool(added["enabled"]) is True
    assert bool(added["manual_added"]) is True
    with sqlite3.connect(db_path) as conn:
        database_row = conn.execute(
            "SELECT code, name, enabled, manual_added FROM stock_list WHERE code = ?",
            ("600519",),
        ).fetchone()
    assert database_row == ("600519", "贵州茅台", 1, 1)

    duplicate = dashboard_server.add_pool_instrument("600519", "stock", tmp_path, db_path)
    assert duplicate["ok"] is True
    assert duplicate["added"] is False
    assert duplicate["already_exists"] is True
    assert (pd.read_csv(tmp_path / "lists" / "stocks.csv", dtype={"code": str})["code"] == "600519").sum() == 1


def test_frontend_can_add_etf_to_its_own_csv_and_database(tmp_path):
    db_path = _write_pool_test_environment(tmp_path)

    result = dashboard_server.add_pool_instrument("沪深300ETF华泰柏瑞", "etf", tmp_path, db_path)
    assert result["ok"] is True
    assert result["instrument"]["code"] == "510300"
    etfs = pd.read_csv(tmp_path / "lists" / "etfs.csv", dtype={"code": str})
    added = etfs.iloc[0]
    assert added["code"] == "510300"
    assert bool(added["manual_added"]) is True
    assert added["type"] == "宽基"
    with sqlite3.connect(db_path) as conn:
        database_row = conn.execute(
            "SELECT code, name, manual_added FROM etf_list WHERE code = ?",
            ("510300",),
        ).fetchone()
    assert database_row == ("510300", "沪深300ETF华泰柏瑞", 1)


def test_pool_add_rejects_ambiguous_or_missing_names(tmp_path):
    db_path = _write_pool_test_environment(tmp_path)
    pd.DataFrame([
        {"代码": "560001", "名称": "新能源ETF甲", "最新价": 1.0},
        {"代码": "560002", "名称": "新能源ETF乙", "最新价": 1.1},
    ]).to_csv(tmp_path / "data" / "cache" / "spot" / "fund_etf_spot_em.csv", index=False, encoding="utf-8-sig")

    ambiguous = dashboard_server.add_pool_instrument("新能源ETF", "etf", tmp_path, db_path)
    missing = dashboard_server.add_pool_instrument("完全不存在的标的", "stock", tmp_path, db_path)
    assert ambiguous["ok"] is False
    assert ambiguous["status"] == 409
    assert len(ambiguous["candidates"]) == 2
    assert missing["ok"] is False
    assert missing["status"] == 404
    assert len(pd.read_csv(tmp_path / "lists" / "etfs.csv")) == 0


def test_automatic_pool_rebuild_preserves_frontend_manual_rows(tmp_path):
    target = tmp_path / "lists" / "stocks.csv"
    target.parent.mkdir(parents=True)
    pd.DataFrame([
        {"code": "600519", "name": "贵州茅台", "enabled": True, "manual_added": True, "note": "前端手动加入"},
    ]).to_csv(target, index=False, encoding="utf-8-sig")
    generated = pd.DataFrame([
        {"code": "600000", "name": "浦发银行", "enabled": True, "manual_added": False, "note": "自动基础池"},
    ])

    merged = preserve_manual_rows(generated, target)
    assert merged["code"].tolist() == ["600000", "600519"]
    assert bool(merged.loc[merged["code"] == "600519", "manual_added"].iloc[0]) is True


def test_stock_pool_rebuild_never_preserves_beijing_manual_rows(tmp_path):
    target = tmp_path / "lists" / "stocks.csv"
    target.parent.mkdir(parents=True)
    pd.DataFrame([
        {"code": "920045", "name": "北交所测试股", "enabled": True, "manual_added": True, "market_cap": 20_000_000_000, "amount": 1},
    ]).to_csv(target, index=False, encoding="utf-8-sig")
    generated = pd.DataFrame([
        {"code": "600000", "name": "浦发银行", "enabled": True, "manual_added": False, "market_cap": 20_000_000_000, "amount": 1},
    ])
    merged = finalize_stock_pool(generated, target)
    assert "920045" not in set(merged["code"])
    assert not is_beijing_stock("600000")


def test_pool_search_and_manual_add_reject_beijing_stock(tmp_path):
    db_path = _write_pool_test_environment(tmp_path)
    with pytest.raises(ValueError, match="不支持北交所"):
        dashboard_server.search_pool_candidates("920045.BJ", "stock", tmp_path, db_path)
    added = dashboard_server.add_pool_instrument("920045", "stock", tmp_path, db_path)
    assert added["ok"] is False
    assert "不支持北交所" in added["error"]


def test_dashboard_contains_pool_search_and_add_controls():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in ["poolAssetType", "poolSearchInput", "poolSearchBtn", "poolSearchResults", "poolSearchStatus"]:
        assert f'id="{element_id}"' in html
    assert "/api/pool/search?" in html
    assert "'/api/pool/add'" in html
    assert "手工加入的标的会在自动重建基础名单时继续保留" in html


def _write_historical_experiment_environment(tmp_path):
    for folder in ["configs", "lists", "data/cache/stock_hist", "data/cache/etf_hist"]:
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "data.yaml").write_text(
        "stock_pool_file: lists/stocks.csv\netf_pool_file: lists/etfs.csv\ncache_dir: data/cache\n",
        encoding="utf-8",
    )
    (tmp_path / "configs" / "strategy.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "configs" / "risk.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "configs" / "report.yaml").write_text("{}\n", encoding="utf-8")
    pd.DataFrame([{"code": "600001", "name": "趋势测试股", "enabled": True}]).to_csv(
        tmp_path / "lists" / "stocks.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([{"code": "510300", "name": "趋势测试ETF", "enabled": True}]).to_csv(
        tmp_path / "lists" / "etfs.csv", index=False, encoding="utf-8-sig"
    )
    dates = pd.bdate_range("2025-01-02", periods=280)
    close = pd.Series([10.0 + index * 0.04 for index in range(len(dates))])
    history = pd.DataFrame({
        "trade_date": dates.strftime("%Y-%m-%d"),
        "open": close * 1.001,
        "high": close * 1.025,
        "low": close * 0.985,
        "close": close,
        "volume": 1_000_000,
        "amount": 200_000_000,
    })
    history.to_csv(tmp_path / "data" / "cache" / "stock_hist" / "600001_SH.csv", index=False, encoding="utf-8-sig")
    etf_history = history.copy()
    for column in ["open", "high", "low", "close"]:
        etf_history[column] = etf_history[column] / 4
    etf_history.to_csv(tmp_path / "data" / "cache" / "etf_hist" / "510300_SH.csv", index=False, encoding="utf-8-sig")


def test_random_cutoff_historical_experiment_hides_future_and_saves_results(tmp_path):
    _write_historical_experiment_environment(tmp_path)
    progress = []
    result = run_historical_experiment(
        tmp_path,
        {
            "rounds": 3,
            "training_trade_days": 180,
            "stock_sample_size": 0,
            "etf_sample_size": 0,
            "periods": ["daily"],
            "algorithms": ["balanced", "momentum"],
            "random_seed": 17,
        },
        progress=progress.append,
    )

    assert result["status"] == "complete"
    assert result["completed_rounds"] == 3
    assert {row["algorithm_key"] for row in result["algorithm_ranking"]} == {"balanced", "momentum"}
    assert len(result["pairwise_comparison"]) == 1
    output_dir = tmp_path / result["output_dir_relative"]
    for filename in [
        "历史盲测报告.md",
        "summary.json",
        "config.json",
        "algorithm_ranking.csv",
        "pairwise_comparison.csv",
        "round_results.csv",
        "trade_results.csv",
        "period_ranking.csv",
        "asset_ranking.csv",
    ]:
        assert (output_dir / filename).exists()
    trades = pd.read_csv(output_dir / "trade_results.csv")
    assert not trades.empty
    assert (pd.to_datetime(trades["training_end"]) <= pd.to_datetime(trades["cutoff_date"])).all()
    assert (pd.to_datetime(trades["future_first_date"]) > pd.to_datetime(trades["cutoff_date"])).all()
    assert progress[-1]["phase"] == "complete"

    listed = list_historical_experiments(tmp_path)
    loaded = load_historical_experiment(tmp_path, result["experiment_id"])
    assert listed[0]["experiment_id"] == result["experiment_id"]
    assert loaded["trade_count"] == result["trade_count"]


def test_historical_experiment_rejects_excessive_work_units(tmp_path):
    _write_historical_experiment_environment(tmp_path)
    pd.DataFrame({
        "code": [f"{600000 + index:06d}" for index in range(201)],
        "name": [f"合格股票{index}" for index in range(201)],
        "enabled": True,
        "market_cap": 20_000_000_000,
        "float_market_cap": 18_000_000_000,
        "industry": "测试",
        "category": "测试",
    }).to_csv(tmp_path / "lists" / "stocks.csv", index=False, encoding="utf-8-sig")
    try:
        validate_historical_experiment_config(tmp_path, {
            "rounds": 500,
            "stock_sample_size": 1000,
            "etf_sample_size": 100,
            "periods": ["daily", "weekly", "monthly"],
        })
    except ValueError as exc:
        assert "实验规模过大" in str(exc)
    else:
        raise AssertionError("oversized historical experiment should be rejected")


def test_dashboard_removes_retired_historical_blind_test_controls():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for retired_marker in [
        'id="historicalExperimentPanel"', 'id="historicalRounds"',
        'id="historicalAlgorithms"', 'id="historicalRunBtn"',
        "/api/historical-experiments/run", "/api/historical-experiments/status",
    ]:
        assert retired_marker not in html
    assert 'id="currentAlgorithmsPanel"' in html
    assert "最近报告生成记录" in html


def test_all_displayed_config_parameters_have_chinese_comments():
    for path in dashboard_server.CONFIG_PATHS.values():
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            assert "#" in line, f"{path.name}:{line_number} 缺少中文参数说明"


def test_report_period_buttons_only_select_until_generate_is_confirmed():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    assert html.count("data-report-period=") == 3
    assert 'data-command="run_daily"' not in html
    assert 'data-command="run_weekly"' not in html
    assert 'data-command="run_monthly"' not in html
    assert "setSelectedReportPeriod(btn.dataset.reportPeriod)" in html
    assert "runCommand(commandByReport[selectedReportPeriod] || 'run_daily')" in html
    assert "报告类型（这里只选择，不会立即生成）" in html


def test_dashboard_operations_have_visible_terminal_notifications_and_system_logs():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    assert 'id="operationToastContainer"' in html
    for helper in [
        "function appendSystemLog(",
        "function showOperationToast(",
        "function completeOperation(",
        "function failOperation(",
        "function settleAsyncOperation(",
    ]:
        assert helper in html
    for label in [
        "检查并更新增量数据", "补齐历史缺口（手动）", "生成日报", "生成周报", "生成月报",
        "数据更新并重新验证机器学习模型", "数据更新并重新验证周期顶底模型", "周期顶底训练",
    ]:
        assert label in html
    for retired_label in ["一键更新回测结果", "历史随机截点盲测", "机器学习训练中心"]:
        assert retired_label not in html
    assert "appendSystemLog('完成'" in html
    assert "appendSystemLog('失败'" in html


def test_cycle_lab_multiple_selects_use_dropdown_chips_with_remove_buttons():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for element_id in ["cycleModels", "cycleCycles", "cycleAssets"]:
        assert f'id="{element_id}"' in html
    for retired_id in ["mlModels", "mlPeriods", "historicalAlgorithms"]:
        assert f'id="{retired_id}"' not in html
    assert "function initMultiSelect(" in html
    assert "function refreshMultiSelect(" in html
    assert "multi-select-menu" in html
    assert "multi-select-chip" in html
    assert "multi-select-remove" in html
    assert "remove.textContent = '×'" in html
    assert "select.dispatchEvent(new Event('change', { bubbles: true }))" in html


def test_current_algorithm_page_replaces_retired_backtest_and_governance_panels():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for element_id in [
        "currentAlgorithmsPanel", "currentAlgorithmCards", "currentAlgorithmsRefreshBtn",
        "currentAlgorithmsHelpBtn", "currentAlgorithmGenerateBtn",
        "currentAlgorithmPortfolioBtn", "currentAlgorithmCycleBtn",
    ]:
        assert f'id="{element_id}"' in html
    for marker in [
        "data-current-algorithm", "function applySelectedAlgorithm(",
        "现在实际使用的数据与决策链路", "最近报告生成记录",
        "'/api/algorithms'", "'/api/ml/status'", "'/api/ml/update-and-revalidate'",
        "'/api/cycle/update-and-revalidate'",
    ]:
        assert marker in html
    for retired_marker in [
        'id="backtestPanel"', 'id="backtestUpdateBtn"',
        'id="modelGovernancePanel"', 'id="mlTrainingPanel"',
        'id="historicalExperimentPanel"', "/api/backtest-analysis?",
        "'/api/backtest/update'", "'/api/model-governance'", "'/api/ml/train'",
        "'/api/historical-experiments/run'",
    ]:
        assert retired_marker not in html


def test_stock_scope_filter():
    app = QuantApp()
    df = pd.DataFrame({
        "symbol": ["600519.SH", "000001.SZ", "300750.SZ", "688001.SH"],
        "name": ["贵州茅台", "平安银行", "宁德时代", "华兴源创"],
    })
    assert app._filter_stock_scope(df, "sh")["symbol"].tolist() == ["600519.SH", "000001.SZ"]
    assert app._filter_stock_scope(df, "cyb")["symbol"].tolist() == ["300750.SZ"]
    assert app._filter_stock_scope(df, "kcb")["symbol"].tolist() == ["688001.SH"]
    assert len(app._filter_stock_scope(df, "all")) == 4


def test_collect_period_signals_does_not_apply_fixed_limit(monkeypatch):
    app = QuantApp()
    app.data_cfg["stock_scan_limit"] = 1
    universe = pd.DataFrame({
        "symbol": ["600001.SH", "600002.SH", "600003.SH"],
        "name": ["甲", "乙", "丙"],
    })
    monkeypatch.setattr(app, "_stock_universe_for_scope", lambda scope: universe)
    monkeypatch.setattr(app, "_etf_universe", lambda: pd.DataFrame(columns=["symbol", "name"]))
    monkeypatch.setattr(app, "_get_stock_hist", lambda symbol: pd.DataFrame({"close": [1.0]}))

    def signal(symbol, name, hist, period):
        return [SignalRow(
            symbol=symbol,
            name=name,
            asset_type="stock",
            strategy_name="daily_trigger",
            signal_type="watch",
            score=1.0,
            entry_price=1.0,
            invalid_price=0.9,
            stop_loss=0.8,
            take_profit_rule="test",
            max_position_pct=0.1,
            reason="test",
            risk_note="test",
        )]

    monkeypatch.setattr(app, "_score_stock_for_period", signal)
    stock_signals, etf_signals = app._collect_period_signals("daily", "all")
    assert [item.symbol for item in stock_signals] == universe["symbol"].tolist()
    assert etf_signals == []


def test_daily_run_uses_period_signal_engine_instead_of_legacy_collectors(tmp_path, monkeypatch):
    app = QuantApp()
    app.today = dt.date(2026, 7, 29)
    app.data_cfg["force_refresh_daily"] = True
    signal = SignalRow(
        symbol="600001.SH",
        name="新版日报",
        asset_type="stock",
        strategy_name="daily_trigger",
        signal_type="短线触发观察",
        score=80,
        entry_price=10,
        invalid_price=9.5,
        stop_loss=9,
        take_profit_rule="test",
        max_position_pct=0.08,
        reason="test",
        risk_note="test",
        predicted_sell_price=11,
    )
    calls = []
    monkeypatch.setattr(app, "_market_regime_for_period", lambda period: {"regime": "test", "position": 0.3, "reason": "test"})
    monkeypatch.setattr(app, "_collect_period_signals", lambda period, scope: (calls.append((period, scope)) or ([signal], [])))
    monkeypatch.setattr(app, "_collect_legacy_daily_stock_signals", lambda *args: (_ for _ in ()).throw(AssertionError("legacy stock collector called")))
    monkeypatch.setattr(app, "_collect_legacy_daily_etf_signals", lambda *args: (_ for _ in ()).throw(AssertionError("legacy ETF collector called")))
    monkeypatch.setattr(app, "_load_aux_data", lambda: {})
    monkeypatch.setattr(app, "_save_snapshot", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "_apply_recommendation_algorithm", lambda signals, period, algorithm: ("balanced", {"key": "balanced", "label": "综合平衡", "version": "2.1"}, signals))
    monkeypatch.setattr(app, "_build_summary", lambda *args, **kwargs: "新版日报")
    report_path = tmp_path / "daily.md"
    monkeypatch.setattr(app, "_write_report", lambda *args, **kwargs: report_path)
    monkeypatch.setattr(app, "_record_recommendation_run", lambda *args, **kwargs: None)

    assert app.run("daily", scope="all") == report_path
    assert calls == [("daily", "all")]


def test_force_data_refresh_bypasses_fresh_history_cache_and_merges_incrementally(tmp_path, monkeypatch):
    app = QuantApp()
    app.cache_dir = tmp_path / "cache"
    app.today = dt.date(2026, 7, 29)
    app.force_data_refresh = True
    app.data_cfg["history_start_date"] = "2026-04-01"
    dates = pd.bdate_range(end="2026-07-28", periods=90)
    cached = pd.DataFrame({
        "trade_date": dates.date,
        "open": 10.0,
        "high": 10.3,
        "low": 9.8,
        "close": 10.0,
        "volume": 1_000_000,
        "amount": 100_000_000,
        "turnover_rate": 1.0,
    })
    app._write_cache("stock_hist", "600001.SH", cached)
    app._write_history_coverage(
        "stock", "600001.SH", dt.date(2026, 4, 1), cached, "stock_zh_a_hist", "qfq"
    )
    calls = []

    class FakeAk:
        def stock_zh_a_hist(self, **kwargs):
            calls.append(kwargs)
            recent = cached.tail(5).copy()
            recent.loc[recent.index[-1], "close"] = 10.8
            new_row = recent.iloc[-1].copy()
            new_row["trade_date"] = dt.date(2026, 7, 29)
            new_row["close"] = 11.2
            new_row["volume"] = 2_000_000
            return pd.concat([recent, pd.DataFrame([new_row])], ignore_index=True)

    monkeypatch.setattr(app, "_load_akshare", lambda: FakeAk())
    refreshed = app._get_stock_hist("600001.SH")

    assert len(calls) == 1
    assert calls[0]["start_date"] >= "20260701"
    assert len(refreshed) == 91
    assert refreshed.iloc[-1]["trade_date"] == dt.date(2026, 7, 29)
    assert refreshed.iloc[-1]["close"] == 11.2


def test_history_start_date_backfills_and_records_real_source_coverage(tmp_path, monkeypatch):
    app = QuantApp()
    app.cache_dir = tmp_path / "cache"
    app.today = dt.date(2026, 7, 29)
    app.force_data_refresh = True
    app.data_cfg["history_start_date"] = "2019-01-01"
    recent = pd.DataFrame({
        "trade_date": [dt.date(2026, 7, 28)],
        "open": [10.0], "high": [10.2], "low": [9.8], "close": [10.1],
        "volume": [1_000_000], "amount": [10_000_000],
    })
    app._write_cache("stock_hist", "600001.SH", recent)
    calls = []

    class FakeAk:
        def stock_zh_a_hist(self, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame({
                "日期": ["2019-01-02", "2019-01-03"],
                "开盘": [8.0, 8.1], "最高": [8.2, 8.3], "最低": [7.9, 8.0], "收盘": [8.1, 8.2],
                "成交量": [900_000, 950_000], "成交额": [7_200_000, 7_600_000],
            })

    monkeypatch.setattr(app, "_load_akshare", lambda: FakeAk())
    refreshed = app._get_stock_hist("600001.SH")
    meta = json.loads((app.cache_dir / "history_meta" / "stock" / "600001.SH.json").read_text(encoding="utf-8"))

    assert calls[0]["start_date"] == "20190101"
    assert refreshed.iloc[0]["trade_date"] == dt.date(2019, 1, 2)
    assert meta["requested_start"] == "2019-01-01"
    assert meta["earliest_available"] == "2019-01-02"
    assert meta["source"] == "AkShare.stock_zh_a_hist"
    assert meta["synthetic_rows"] == 0


def test_manual_data_updates_are_serialized_but_each_request_executes(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    calls = []
    calls_lock = threading.Lock()

    def fake_runner(*_args, **_kwargs):
        with calls_lock:
            index = len(calls)
            calls.append(index)
        if index == 0:
            first_started.set()
            assert release_first.wait(2)
        else:
            second_started.set()
        return SimpleNamespace(returncode=0, stdout=f"run-{index}")

    results = []
    first = threading.Thread(target=lambda: results.append(dashboard_server.execute_data_update(
        "update_all_data", "manual", db_path=db_path, runner=fake_runner,
    )))
    second = threading.Thread(target=lambda: results.append(dashboard_server.execute_data_update(
        "update_all_data", "manual", db_path=db_path, runner=fake_runner,
    )))
    first.start()
    assert first_started.wait(1)
    second.start()
    assert not second_started.wait(0.1)
    release_first.set()
    first.join(2)
    second.join(2)

    assert second_started.is_set()
    assert len(calls) == 2
    assert len(results) == 2 and all(result["ok"] for result in results)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT status FROM data_update_runs ORDER BY requested_at, run_id").fetchall()
    assert rows == [("complete",), ("complete",)]


def test_data_update_timeout_is_recorded_with_actionable_progress(tmp_path):
    db_path = tmp_path / "timeout.sqlite"

    def timeout_runner(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(
            cmd=["python", "update_all_data.py"],
            timeout=7200,
            output="stock_history_progress=1200/1792 success=1198",
        )

    result = dashboard_server.execute_data_update(
        "update_all_data", "manual", db_path=db_path, runner=timeout_runner,
        auto_generate_reports=False,
    )

    assert result["ok"] is False
    assert "行情源响应缓慢或限流" in result["output"]
    assert "stock_history_progress=1200/1792" in result["output"]
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status, return_code, output, error FROM data_update_runs"
        ).fetchone()
    assert row[0] == "failed"
    assert row[1] == 124
    assert "stock_history_progress=1200/1792" in row[2]


def test_scheduled_data_update_runs_once_per_schedule_key(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    calls = []

    def fake_runner(*_args, **_kwargs):
        calls.append(1)
        return SimpleNamespace(returncode=0, stdout="scheduled")

    first = dashboard_server.execute_data_update(
        "update_all_data",
        "scheduled@15:40",
        schedule_key="2026-07-29@15:40",
        db_path=db_path,
        runner=fake_runner,
    )
    second = dashboard_server.execute_data_update(
        "update_all_data",
        "scheduled@15:40",
        schedule_key="2026-07-29@15:40",
        db_path=db_path,
        runner=fake_runner,
    )
    assert first["ok"] is True
    assert second["skipped"] is True
    assert len(calls) == 1


def test_startup_catchup_retries_a_failed_schedule_key(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    calls = []

    def failed_runner(*_args, **_kwargs):
        calls.append("failed")
        return SimpleNamespace(returncode=1, stdout="temporary failure")

    def successful_runner(*_args, **_kwargs):
        calls.append("complete")
        return SimpleNamespace(returncode=0, stdout="recovered")

    first = dashboard_server.execute_data_update(
        "update_all_data", "scheduled@15:40", schedule_key="2026-08-11@15:40",
        db_path=db_path, runner=failed_runner,
    )
    second = dashboard_server.execute_data_update(
        "update_all_data", "scheduled@15:40/startup-catchup", schedule_key="2026-08-11@15:40",
        db_path=db_path, runner=successful_runner, retry_failed_schedule=True,
    )

    assert first["ok"] is False
    assert second["ok"] is True
    assert calls == ["failed", "complete"]
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT status, schedule_key FROM data_update_runs ORDER BY requested_at, run_id"
        ).fetchall()
    assert sorted(rows) == [("complete", "2026-08-11@15:40"), ("failed", None)]


def test_recover_interrupted_background_tasks_clears_schedule_for_catchup(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    dashboard_server.ensure_data_update_schema(db_path)
    dashboard_server.ensure_task_history_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO data_update_runs (
                run_id, command, trigger, schedule_key, requested_at, started_at, status
            ) VALUES ('orphan-data', 'update_all_data', 'scheduled@12:00', '2026-08-17@12:00',
                      '2026-08-17T12:00:00', '2026-08-17T12:00:00', 'running')
        """)
        conn.execute("""
            INSERT INTO system_task_runs (
                task_id, label, category, source, status, requested_at, started_at, current_step
            ) VALUES ('orphan-task', '测试任务', 'data', 'scheduler', 'running',
                      '2026-08-17T12:00:00', '2026-08-17T12:00:00', '生成报告')
        """)
    result = dashboard_server.recover_interrupted_background_tasks(db_path)
    assert result["data_updates"] == 1
    assert result["system_tasks"] == 1
    with sqlite3.connect(db_path) as conn:
        data_row = conn.execute(
            "SELECT status, schedule_key, return_code, error FROM data_update_runs WHERE run_id='orphan-data'"
        ).fetchone()
        task_row = conn.execute(
            "SELECT status, failure_step, error FROM system_task_runs WHERE task_id='orphan-task'"
        ).fetchone()
    assert data_row[0:3] == ("failed", None, 1)
    assert "常驻服务已重启" in data_row[3]
    assert task_row[0] == "failed"
    assert task_row[1] == "生成报告"
    assert "常驻服务已重启" in task_row[2]


def test_failed_schedule_retries_only_after_cooldown(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    timezone = dashboard_server.ZoneInfo("Asia/Shanghai")
    config = {
        "enabled": True,
        "times": ["12:30", "15:40"],
        "weekdays_only": True,
        "run_missed_after_start": True,
        "timezone": timezone,
        "failed_retry_minutes": 30,
    }
    dashboard_server.ensure_data_update_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO data_update_runs (
                run_id, command, trigger, schedule_key, requested_at, started_at,
                completed_at, status, return_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'failed', 1)
        """, (
            "failed-midday", "update_all_data", "scheduled@12:30",
            "2026-08-11@12:30", "2026-08-11T12:30:00",
            "2026-08-11T12:30:05", "2026-08-11T12:32:00",
        ))
    before = dashboard_server._failed_schedule_retry_batch(
        config, db_path, dt.datetime(2026, 8, 11, 12, 45, tzinfo=timezone),
    )
    after = dashboard_server._failed_schedule_retry_batch(
        config, db_path, dt.datetime(2026, 8, 11, 13, 3, tzinfo=timezone),
    )
    assert before is None
    assert after["schedule_key"] == "2026-08-11@12:30"
    assert after["retry_failed_schedule"] is True


def test_scheduled_full_update_triggers_all_available_reports(monkeypatch, tmp_path):
    db_path = tmp_path / "quant.sqlite"
    report_calls = []
    calls = []

    monkeypatch.setattr(dashboard_server, "ROOT", tmp_path)
    monkeypatch.setattr(dashboard_server, "DB_PATH", db_path)
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *_args, **_kwargs: calls.append("data") or SimpleNamespace(returncode=0, stdout="scheduled update complete"),
    )
    monkeypatch.setattr(
        dashboard_server,
        "algorithm_catalog_payload",
        lambda *_args, **_kwargs: {"algorithms": [
            {"key": "balanced", "label": "综合平衡"},
            {"key": "cycle_turning", "label": "周期顶底轮回"},
        ]},
    )
    monkeypatch.setattr(
        dashboard_server,
        "build_executable_portfolio",
        lambda _root, _db, _scope, algorithm: calls.append(f"portfolio:{algorithm}") or {
            "algorithm_label": algorithm,
            "decision_id": f"decision-{algorithm}",
            "conclusion": "执行组合",
            "selected_items": [{"symbol": "600001.SH"}],
        },
    )
    monkeypatch.setattr(
        dashboard_server,
        "update_portfolio_validation",
        lambda *_args, **_kwargs: calls.append("validation") or {
            "processed_trades": 1, "changed_trades": 1, "newly_completed": 0, "data_through": "2026-08-08",
        },
    )

    def fake_generate_all_reports(**kwargs):
        calls.append("reports")
        report_calls.append(kwargs)
        return {
            "ok": True, "generated": 3, "failed": 0, "skipped": 1,
            "reports": [
                {"algorithm": "balanced", "period": "daily", "scope": "all"},
                {"algorithm": "balanced", "period": "weekly", "scope": "all"},
                {"algorithm": "cycle_turning", "period": "daily", "scope": "all"},
            ],
        }

    monkeypatch.setattr(dashboard_server, "generate_all_reports", fake_generate_all_reports)

    result = dashboard_server.execute_data_update(
        "update_all_data",
        "scheduled@15:40",
        schedule_key="2026-08-09@15:40",
    )

    assert result["ok"] is True
    assert result["auto_reports"]["generated"] == 3
    assert result["portfolio_refresh"]["algorithm_count"] == 2
    assert result["portfolio_validation"]["changed_trades"] == 1
    assert len(report_calls) == 1
    assert report_calls[0]["source"] == "scheduler"
    assert report_calls[0]["detail_prefix"] == "检查并更新增量数据完成后自动执行"
    assert report_calls[0]["periods"] == dashboard_server.REPORT_PERIODS
    assert calls == ["data", "reports", "portfolio:balanced", "portfolio:cycle_turning", "validation"]

    with sqlite3.connect(db_path) as conn:
        completed_at = conn.execute(
            "SELECT completed_at FROM data_update_runs WHERE run_id = ?", (result["run_id"],)
        ).fetchone()[0]
    assert completed_at == result["completed_at"]
    assert completed_at >= result["portfolio_refresh"]["created_at"]


def test_daily_snapshot_rejects_legacy_signal_engine(tmp_path):
    app = QuantApp()
    app.cache_dir = tmp_path
    app.today = dt.date(2026, 7, 29)
    path = app._snapshot_path("all")
    path.write_text(json.dumps({"date": "2026-07-29", "scope": "all", "signals": []}), encoding="utf-8")
    assert app._load_snapshot("all") == {}

    app._save_snapshot({"regime": "test", "position": 0.3, "reason": "test"}, [], {}, "all")
    loaded = app._load_snapshot("all")
    assert loaded["signal_engine_version"] == SIGNAL_ENGINE_VERSION


def test_period_v2_daily_rules_reject_far_trigger_and_cap_risk(monkeypatch):
    app = QuantApp()
    metrics = {
        "close": 100.0,
        "ma5": 98.0,
        "ma20": 95.0,
        "ma60": 90.0,
        "ma120": 88.0,
        "atr": 10.0,
        "ret5": 0.01,
        "ret20": 0.05,
        "ret60": 0.10,
        "rsi": 40.0,
        "amount_ratio": 1.2,
        "high20": 120.0,
        "low20": 70.0,
        "high60": 125.0,
        "low60": 65.0,
        "high120": 130.0,
        "volatility20": 0.02,
        "drawdown60": -0.05,
    }
    monkeypatch.setattr(app, "_instrument_metrics", lambda hist: metrics)

    assert app._score_stock_for_period("600001.SH", "远触发", pd.DataFrame({"close": [1]}), "daily") == []

    metrics["high20"] = 102.0
    trigger = app._score_stock_for_period("600001.SH", "正常触发", pd.DataFrame({"close": [1]}), "daily")[0]
    assert trigger.strategy_name == "daily_trigger"
    assert (trigger.entry_price - trigger.stop_loss) / trigger.entry_price <= 0.1001

    metrics["ret5"] = -0.02
    low_buy = app._score_stock_for_period("600002.SH", "低吸", pd.DataFrame({"close": [1]}), "daily")[0]
    assert low_buy.strategy_name == "daily_low_buy"
    assert (low_buy.entry_price - low_buy.stop_loss) / low_buy.entry_price <= 0.0801
    assert (low_buy.entry_price - low_buy.invalid_price) / low_buy.entry_price <= 0.1001


def test_report_files_are_separated_by_scope(tmp_path):
    app = QuantApp()
    app.report_dir = tmp_path
    app.today = dt.date(2026, 7, 29)

    all_path = app._write_report("all", "daily", "all")
    cyb_path = app._write_report("cyb", "daily", "cyb")
    momentum_path = app._write_report("momentum", "daily", "cyb", "momentum")

    assert all_path.name == "daily_recommendation_2026-07-29_all.md"
    assert cyb_path.name == "daily_recommendation_2026-07-29_cyb.md"
    assert momentum_path.name == "daily_recommendation_2026-07-29_cyb_momentum.md"
    assert all_path.read_text(encoding="utf-8") == "all"
    assert cyb_path.read_text(encoding="utf-8") == "cyb"


def test_latest_report_only_returns_requested_scope(tmp_path, monkeypatch):
    report_dir = tmp_path / "data" / "reports" / "weekly"
    report_dir.mkdir(parents=True)
    (report_dir / "weekly_recommendation_2026-W31_all.md").write_text("all", encoding="utf-8")
    (report_dir / "weekly_recommendation_2026-W31_kcb.md").write_text("kcb", encoding="utf-8")
    (report_dir / "weekly_recommendation_2026-W31_kcb_momentum.md").write_text("momentum", encoding="utf-8")
    monkeypatch.setattr(dashboard_server, "ROOT", tmp_path)

    assert dashboard_server.latest_report("weekly", "all").name.endswith("_all.md")
    assert dashboard_server.latest_report("weekly", "kcb").name.endswith("_kcb.md")
    assert dashboard_server.latest_report("weekly", "kcb", "momentum").name.endswith("_kcb_momentum.md")
    assert dashboard_server.latest_report("weekly", "cyb") is None


def test_recommendation_algorithms_rerank_and_filter_signals():
    app = QuantApp()
    app.ml_predictions_enabled = False
    _, balanced_profile = app._algorithm_profile("balanced")
    assert balanced_profile["period_overrides"]["daily"]["min_base_score"] == 90
    assert balanced_profile["period_overrides"]["weekly"]["min_base_score"] == 90
    signals = [
        SignalRow(
            symbol="600001.SH",
            name="趋势股",
            asset_type="stock",
            strategy_name="daily_trigger",
            signal_type="buy_watch",
            score=95,
            entry_price=10,
            invalid_price=9.5,
            stop_loss=9,
            take_profit_rule="test",
            max_position_pct=0.1,
            reason="test",
            risk_note="test",
            predicted_sell_price=12,
            data_trade_date="2026-07-29",
            daily_volume=2_000_000,
            daily_amount=500_000_000,
            volume_ratio_5=1.2,
            volume_ratio_20=1.3,
            amount_ratio_5=1.1,
            amount_ratio_20=1.25,
            turnover_rate=2.5,
            volume_score=2.4,
            volume_state="温和放量",
        ),
        SignalRow(
            symbol="600002.SH",
            name="低吸股",
            asset_type="stock",
            strategy_name="daily_low_buy",
            signal_type="watch",
            score=90,
            entry_price=10,
            invalid_price=9.5,
            stop_loss=9.2,
            take_profit_rule="test",
            max_position_pct=0.06,
            reason="test",
            risk_note="test",
            predicted_sell_price=11,
        ),
        SignalRow(
            symbol="600003.SH",
            name="低于基础分底线",
            asset_type="stock",
            strategy_name="daily_trigger",
            signal_type="buy_watch",
            score=89,
            entry_price=10,
            invalid_price=9.5,
            stop_loss=9,
            take_profit_rule="test",
            max_position_pct=0.1,
            reason="test",
            risk_note="test",
            predicted_sell_price=12,
        ),
    ]

    _, _, balanced = app._apply_recommendation_algorithm(signals, "daily", "balanced")
    assert [item.strategy_name for item in balanced] == ["daily_trigger"]
    assert all(item.base_score > 0 for item in balanced)


def test_recommendation_run_records_backtest_ready_data(tmp_path):
    app = QuantApp()
    app.root = tmp_path
    app.db_path = tmp_path / "data" / "quant_data.sqlite"
    app.today = dt.date(2026, 7, 29)
    report_path = tmp_path / "data" / "reports" / "daily" / "sample.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("sample", encoding="utf-8")
    signal = SignalRow(
        symbol="600001.SH",
        name="测试股",
        asset_type="stock",
        strategy_name="trend_following",
        signal_type="buy_watch",
        score=88,
        base_score=80,
        entry_price=10,
        invalid_price=9.5,
        stop_loss=9,
        take_profit_rule="test",
        max_position_pct=0.1,
        reason="test",
        risk_note="test",
        predicted_sell_price=12,
        data_trade_date="2026-07-29",
        daily_volume=1_234_567,
        daily_amount=345_678_901,
        volume_ratio_5=1.25,
        volume_ratio_20=1.40,
        amount_ratio_5=1.20,
        amount_ratio_20=1.35,
        turnover_rate=2.3,
        volume_strength=1.30,
        volume_score=3.6,
        volume_state="温和放量",
    )
    _, profile = app._algorithm_profile("balanced")

    app._record_recommendation_run(
        "run-test",
        "daily",
        "all",
        "balanced",
        profile,
        {"regime": "test", "position": 0.3, "reason": "test"},
        [signal],
        [signal],
        report_path,
    )

    with sqlite3.connect(app.db_path) as conn:
        run = conn.execute("SELECT algorithm_key, recommendation_count FROM recommendation_runs").fetchone()
        item = conn.execute("""
            SELECT base_score, algorithm_score, outcome_status, buy_start, sell_end,
                   data_trade_date, daily_volume, daily_amount, volume_ratio_20,
                   amount_ratio_20, volume_score, volume_state
            FROM recommendation_items
        """).fetchone()
        columns = {row[1] for row in conn.execute("PRAGMA table_info(recommendation_items)").fetchall()}
    assert run == ("balanced", 1)
    assert item[:3] == (80.0, 88.0, "pending")
    assert item[3] == "2026-07-30"
    assert item[4] == "2026-08-10"
    assert item[5:] == ("2026-07-29", 1234567.0, 345678901.0, 1.4, 1.35, 3.6, "温和放量")
    assert {"return_pct", "max_gain_pct", "max_drawdown_pct", "evaluated_at"}.issubset(columns)
    assert {
        "data_trade_date", "daily_volume", "daily_amount", "volume_ratio_5",
        "volume_ratio_20", "amount_ratio_5", "amount_ratio_20", "turnover_rate",
        "volume_strength", "volume_score", "volume_state",
    }.issubset(columns)


def test_daily_report_renders_all_base_strategy_groups():
    app = QuantApp()
    app.today = dt.date(2026, 7, 29)

    def make_signal(symbol, asset_type, strategy_name):
        return SignalRow(
            symbol=symbol,
            name=strategy_name,
            asset_type=asset_type,
            strategy_name=strategy_name,
            signal_type="watch",
            score=60,
            entry_price=10,
            invalid_price=9.5,
            stop_loss=9,
            take_profit_rule="test",
            max_position_pct=0.1,
            reason="test",
            risk_note="test",
            predicted_sell_price=12,
        )

    text = app._build_summary(
        [
            make_signal("600001.SH", "stock", "daily_trigger"),
            make_signal("600002.SH", "stock", "daily_low_buy"),
            make_signal("510300.SH", "etf", "daily_etf_trigger"),
        ],
        {"regime": "test", "position": 0.3, "reason": "test"},
        "daily",
        aux={},
    )

    assert "今日触发点（1）" in text
    assert "今日低吸观察（1）" in text
    assert "大市值个股观察（0）" in text
    assert "ETF实时观察（1）" in text


def test_config_validation_rejects_unknown_default_algorithm():
    bundle = dashboard_server.config_bundle_payload()
    _, parsed = dashboard_server.parse_config_texts({key: item["content"] for key, item in bundle["configs"].items()})
    parsed["strategy"]["recommendation_algorithms"]["default"] = "missing_algorithm"

    try:
        dashboard_server.validate_config_values(parsed)
    except ValueError as exc:
        assert "default必须指向已定义算法" in str(exc)
    else:
        raise AssertionError("unknown default algorithm should be rejected")


def test_config_validation_ignores_retired_algorithm_model_keys_but_checks_active_algorithms():
    bundle = dashboard_server.config_bundle_payload()
    configs = {key: item["content"] for key, item in bundle["configs"].items()}
    _, parsed = dashboard_server.parse_config_texts(configs)

    # ml_online_sgd 已停用，旧模型键只用于历史追溯，不能阻断全部报告生成。
    parsed["strategy"]["recommendation_algorithms"]["definitions"]["ml_online_sgd"]["ml_model_key"] = "retired_model_key"
    dashboard_server.validate_config_values(parsed)

    parsed["strategy"]["recommendation_algorithms"]["definitions"]["balanced"]["ml_model_key"] = "unknown_active_model"
    try:
        dashboard_server.validate_config_values(parsed)
    except ValueError as exc:
        assert "balanced.ml_model_key不受支持" in str(exc)
    else:
        raise AssertionError("active algorithm model key should still be validated")


def test_forecast_sell_price_is_above_entry_and_uses_etf_precision():
    stock_target = _forecast_sell_price(100, 94, "stock", "daily")
    etf_target = _forecast_sell_price(1.234, 1.19, "etf", "weekly")

    assert stock_target > 100
    assert etf_target > 1.234
    assert etf_target == round(etf_target, 3)


def test_report_includes_predicted_sell_price_and_exit_rule():
    app = QuantApp()
    app.today = dt.date(2026, 7, 29)
    signal = SignalRow(
        symbol="300001.SZ",
        name="测试股",
        asset_type="stock",
        strategy_name="weekly_trend_continuation",
        signal_type="watch",
        score=80.0,
        entry_price=10.0,
        invalid_price=9.5,
        stop_loss=9.0,
        take_profit_rule="跌破20日线卖出",
        max_position_pct=0.1,
        reason="test",
        risk_note="test",
    )

    text = app._build_summary(
        [signal],
        {"regime": "test", "position": 0.3, "reason": "test"},
        "weekly",
        scope="cyb",
        aux={},
    )

    assert "预测卖出" in text
    assert "卖出规则：跌破20日线卖出" in text
    assert "推荐 2026-07-29" in text
    assert "买入 2026-07-30 至 2026-08-05" in text
    assert "有效 2026-07-30 至 2026-08-05" in text
    assert signal.predicted_sell_price > signal.entry_price


def test_report_date_window_skips_weekends():
    config = {
        "date_windows": {
            "daily": {
                "buy_start_trade_days": 1,
                "buy_end_trade_days": 3,
                "sell_start_trade_days": 2,
                "sell_end_trade_days": 8,
                "valid_trade_days": 3,
            }
        }
    }
    window = _report_date_window(config, dt.date(2026, 7, 31), "daily")

    assert window["recommendation_date"] == "2026-07-31"
    assert window["buy_start"] == "2026-08-03"
    assert window["buy_end"] == "2026-08-05"
    assert window["valid_until"] == "2026-08-05"


def test_market_business_date_uses_latest_common_stock_and_etf_history(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_hist (symbol TEXT, trade_date TEXT)")
        conn.execute("CREATE TABLE etf_hist (symbol TEXT, trade_date TEXT)")
        conn.executemany("INSERT INTO stock_hist VALUES ('600001.SH', ?)", [
            ("2026-08-26",), ("2026-08-27",),
        ])
        conn.executemany("INSERT INTO etf_hist VALUES ('510300.SH', ?)", [
            ("2026-08-25",), ("2026-08-26",),
        ])

    resolved = latest_common_market_date(
        db_path,
        tmp_path,
        today=dt.date(2026, 8, 27),
    )
    portfolio = build_executable_portfolio(
        tmp_path,
        db_path,
        "all",
        "balanced",
    )

    assert resolved == dt.date(2026, 8, 26)
    assert portfolio["as_of_date"] == "2026-08-26"


def test_portfolio_validation_marks_expired_window_without_history_as_no_data(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant.sqlite"
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        conn.execute(
            "CREATE TABLE stock_hist (symbol TEXT, trade_date TEXT, open REAL, high REAL, low REAL, close REAL)"
        )
        conn.execute(
            "INSERT INTO stock_hist VALUES ('600001.SH', '2026-08-07', 10, 10, 10, 10)"
        )
        conn.execute("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, symbol, asset_type, target_weight_pct,
                recommended_entry_price, stop_loss, predicted_sell_price,
                buy_start, buy_end, sell_start, sell_end, status
            ) VALUES (
                'expired-no-data', 'decision-1', '2026-08-10T10:00:00', '2026-08-10', 'all',
                'balanced', '600001.SH', 'stock', 0.05,
                10, 9, 12, '2026-08-10', '2026-08-12', '2026-08-11', '2026-08-20', 'pending'
            )
        """)

    update_portfolio_validation(root, db_path, dt.date(2026, 8, 26))

    with sqlite3.connect(db_path) as conn:
        status, data_through = conn.execute(
            "SELECT status, data_through FROM portfolio_simulated_trades WHERE trade_id = 'expired-no-data'"
        ).fetchone()
    assert status == "no_data"
    assert data_through == "2026-08-07"


def test_backfill_preview_marks_missing_dates_and_validates_selection(tmp_path, monkeypatch):
    calendar_dir = tmp_path / "data" / "cache" / "calendar"
    calendar_dir.mkdir(parents=True)
    pd.DataFrame({"trade_date": ["2026-08-25", "2026-08-26", "2026-08-27"]}).to_csv(
        calendar_dir / "trade_dates.csv", index=False
    )
    monkeypatch.setattr(dashboard_server, "all_report_jobs", lambda *_args, **_kwargs: (
        [{"algorithm": "balanced", "period": "daily", "scope": "all"}], []
    ))
    preview = dashboard_server.data_report_backfill_preview_payload(
        tmp_path, tmp_path / "quant.sqlite", dt.date(2026, 8, 27)
    )
    assert preview["missing_dates"] == ["2026-08-26"]
    assert [item["date"] for item in preview["dates"] if item["missing"]] == preview["missing_dates"]

    monkeypatch.setattr(dashboard_server, "missing_data_report_dates", lambda *_args, **_kwargs: [dt.date(2026, 8, 26)])
    result = dashboard_server.start_data_report_backfill(
        task_id="invalid-backfill", selected_dates=["2026-08-24"]
    )
    assert result["ok"] is False
    assert result["status"] == 400


def test_current_portfolio_does_not_mix_older_period_reports(tmp_path):
    root = tmp_path
    db_path = root / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE recommendation_runs (
                run_id TEXT PRIMARY KEY, created_at TEXT, report_date TEXT, period TEXT,
                scope TEXT, algorithm_key TEXT, algorithm_label TEXT, status TEXT,
                market_regime TEXT, market_position REAL, market_reason TEXT,
                recommendation_count INTEGER
            );
            CREATE TABLE recommendation_items (run_id TEXT, rank INTEGER, symbol TEXT);
        """)
        conn.executemany("""
            INSERT INTO recommendation_runs (
                run_id, created_at, report_date, period, scope, algorithm_key,
                algorithm_label, status, market_regime, market_position,
                market_reason, recommendation_count
            ) VALUES (?, ?, ?, ?, 'all', 'balanced', '综合平衡', 'complete', '震荡', 0.5, '', 0)
        """, [
            ("daily-new", "2026-08-26T20:30:00", "2026-08-26", "daily"),
            ("weekly-old", "2026-08-25T20:30:00", "2026-08-25", "weekly"),
            ("monthly-old", "2026-08-25T20:30:00", "2026-08-25", "monthly"),
        ])

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        runs, _items = _latest_runs_and_items(conn, "all", "balanced", dt.date(2026, 8, 26))
    assert set(runs) == {"daily"}
    assert runs["daily"]["report_date"] == "2026-08-26"


def test_config_validation_rejects_invalid_date_window():
    bundle = dashboard_server.config_bundle_payload()
    configs = {key: item["content"] for key, item in bundle["configs"].items()}
    configs["report"] = """
report_title: test
date_windows:
  daily:
    buy_start_trade_days: 1
    buy_end_trade_days: 5
    sell_start_trade_days: 2
    sell_end_trade_days: 8
    valid_trade_days: 3
"""
    _, parsed = dashboard_server.parse_config_texts(configs)

    try:
        dashboard_server.validate_config_values(parsed)
    except ValueError as exc:
        assert "有效天数不能早于买入区间结束" in str(exc)
    else:
        raise AssertionError("invalid date window should be rejected")


def test_report_data_payload_returns_structured_items_for_table_view(tmp_path):
    app = QuantApp()
    app.root = tmp_path
    app.db_path = tmp_path / "data" / "quant_data.sqlite"
    app.today = dt.date(2026, 7, 29)
    report_path = tmp_path / "data" / "reports" / "daily" / "sample.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("sample", encoding="utf-8")
    rows = [
        SignalRow(
            symbol="600001.SH",
            name="测试个股",
            asset_type="stock",
            strategy_name="trend_following",
            signal_type="buy_watch",
            score=88,
            base_score=80,
            entry_price=10,
            invalid_price=9.5,
            stop_loss=9,
            take_profit_rule="test",
            max_position_pct=0.1,
            reason="test",
            risk_note="test",
            predicted_sell_price=12,
            data_trade_date="2026-07-29",
            daily_volume=2_000_000,
            daily_amount=500_000_000,
            volume_ratio_5=1.2,
            volume_ratio_20=1.3,
            amount_ratio_5=1.1,
            amount_ratio_20=1.25,
            turnover_rate=2.5,
            volume_score=2.4,
            volume_state="温和放量",
        ),
        SignalRow(
            symbol="510300.SH",
            name="测试ETF",
            asset_type="etf",
            strategy_name="grid",
            signal_type="grid_watch",
            score=82,
            base_score=78,
            entry_price=4,
            invalid_price=3.8,
            stop_loss=3.7,
            take_profit_rule="test",
            max_position_pct=0.2,
            reason="test",
            risk_note="test",
            predicted_sell_price=4.3,
        ),
    ]
    _, profile = app._algorithm_profile("balanced")
    app._record_recommendation_run(
        "table-view-run",
        "daily",
        "all",
        "balanced",
        profile,
        {"regime": "test", "position": 0.3, "reason": "test"},
        rows,
        rows,
        report_path,
    )

    payload = dashboard_server.report_data_payload("daily", "all", "balanced", app.db_path)
    assert payload["run"]["run_id"] == "table-view-run"
    assert len(payload["items"]) == 2
    assert payload["items"][0]["asset_type_label"] == "个股"
    assert payload["items"][0]["strategy_label"] == "趋势跟随"
    assert payload["items"][0]["signal_type_label"] == "买入观察"
    assert payload["items"][0]["data_trade_date"] == "2026-07-29"
    assert payload["items"][0]["daily_amount"] == 500_000_000
    assert payload["items"][0]["volume_ratio_20"] == 1.3
    assert payload["items"][0]["volume_state"] == "温和放量"
    assert payload["items"][1]["asset_type_label"] == "ETF"
    assert payload["items"][1]["strategy_label"] == "ETF 网格"
    assert payload["items"][1]["signal_type_label"] == "网格观察"
    assert payload["available"][0]["recommendation_count"] == 2

    missing = dashboard_server.report_data_payload("weekly", "all", "balanced", app.db_path)
    assert missing["run"] is None
    assert missing["items"] == []


def _markdown_report(report_date, symbol, name, strategy, score, sell_price):
    return f"""# 星枢量化信号报告
推荐日期：{report_date}

## 市场状态
- 选股范围：全部
- 结论：测试状态
- 建议总仓位：35%
- 说明：测试说明

## 测试推荐（1）
- {symbol} {name} | {strategy} | 分数 {score} | 买入 10.0 | 预测卖出 {sell_price} | 失效 9.2 | 止损 9.0 | 仓位 8%
  - 日期：推荐 {report_date} | 买入 2026-07-30 至 2026-08-03 | 预计卖出 2026-08-04 至 2026-08-12 | 有效 2026-07-30 至 2026-08-03
  - 量能：数据日 {report_date} | 成交量 1,234,567 | 成交额 345,678,901 | 量比5 1.20 | 量比20 1.35 | 成交额比5 1.18 | 成交额比20 1.31 | 换手率 2.50% | 综合强度 1.26 | 状态 温和放量 | 量能分 +2.40
  - 卖出规则：达到预测卖出位后分批止盈
  - 理由：测试推荐理由
  - 风险：测试风险说明
"""


def test_markdown_reports_sync_incrementally_for_daily_monthly_and_run_view(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    daily_path = root / "data" / "reports" / "daily" / "daily_recommendation_2026-07-29_all.md"
    monthly_path = root / "data" / "reports" / "monthly" / "monthly_recommendation_2026-07_all.md"
    daily_path.parent.mkdir(parents=True)
    monthly_path.parent.mkdir(parents=True)
    daily_path.write_text(
        _markdown_report("2026-07-29", "600001.SH", "日报测试", "daily_trigger", 88.5, 12.0),
        encoding="utf-8",
    )
    monthly_path.write_text(
        _markdown_report("2026-07-29", "510300.SH", "月报ETF", "monthly_etf_allocation", 82.0, 11.5),
        encoding="utf-8",
    )
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()

    first_sync = dashboard_server.sync_report_files(db_path, root)
    second_sync = dashboard_server.sync_report_files(db_path, root)

    assert first_sync == {"ok": True, "scanned": 2, "synced": 2, "skipped": 0}
    assert second_sync == {"ok": True, "scanned": 2, "synced": 0, "skipped": 2}

    daily = dashboard_server.report_data_payload("daily", "all", "balanced", db_path, root=root)
    monthly = dashboard_server.report_data_payload("monthly", "all", "balanced", db_path, root=root)
    assert daily["run"]["report_date"] == "2026-07-29"
    assert daily["items"][0]["symbol"] == "600001.SH"
    assert daily["items"][0]["strategy_label"] == "日报趋势触发"
    assert daily["items"][0]["buy_start"] == "2026-07-30"
    assert daily["items"][0]["sell_end"] == "2026-08-12"
    assert daily["items"][0]["predicted_sell_price"] == 12.0
    assert daily["items"][0]["data_trade_date"] == "2026-07-29"
    assert daily["items"][0]["daily_volume"] == 1_234_567
    assert daily["items"][0]["daily_amount"] == 345_678_901
    assert daily["items"][0]["volume_ratio_20"] == 1.35
    assert daily["items"][0]["volume_score"] == 2.4
    assert daily["items"][0]["volume_state"] == "温和放量"
    assert monthly["items"][0]["symbol"] == "510300.SH"
    assert monthly["items"][0]["asset_type_label"] == "ETF"
    assert monthly["items"][0]["strategy_label"] == "月报 ETF 配置"

    daily_run_id = daily["run"]["run_id"]
    by_run = dashboard_server.report_data_payload("", "", "", db_path, run_id=daily_run_id, root=root)
    assert by_run["run"]["run_id"] == daily_run_id
    assert by_run["items"] == daily["items"]

    deleted = dashboard_server.delete_recommendation_run(daily_run_id, db_path)
    suppressed_sync = dashboard_server.sync_report_files(db_path, root)
    assert deleted["ok"] is True
    assert suppressed_sync["synced"] == 0
    assert dashboard_server.report_data_payload("daily", "all", "balanced", db_path, root=root)["run"] is None

    daily_path.write_text(
        _markdown_report("2026-07-30", "600002.SH", "更新日报", "daily_trigger", 91.0, 12.5),
        encoding="utf-8",
    )
    updated_sync = dashboard_server.sync_report_files(db_path, root)
    updated = dashboard_server.report_data_payload("daily", "all", "balanced", db_path, root=root)
    assert updated_sync["synced"] == 1
    assert updated["run"]["report_date"] == "2026-07-30"
    assert updated["items"][0]["symbol"] == "600002.SH"
    assert updated["items"][0]["predicted_sell_price"] == 12.5


def test_report_center_and_algorithm_modal_share_table_viewer_logic():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for element_id in [
        "reportDocumentView",
        "reportTableView",
        "reportDataTable",
        "reportVolumeFilter",
        "algorithmReportDocumentView",
        "algorithmReportTableView",
        "algorithmReportDataTable",
        "algorithmReportVolumeFilter",
    ]:
        assert f'id="{element_id}"' in html
    assert "const algorithmReportTableState = createReportTableState({ runId: '' });" in html
    assert "function loadReportData(viewerKey = 'center')" in html
    assert "function renderReportDataTable(viewerKey = 'center')" in html
    assert "function setReportViewMode(mode, viewerKey = 'center')" in html
    assert "`/api/report-data?run_id=${encodeURIComponent(state.runId)}`" in html
    assert "bindReportViewerControls('center');" in html
    assert "bindReportViewerControls('algorithm');" in html
    assert "当日成交量" in html
    assert "当日成交额" in html
    assert "量能状态 / 评分" in html
    assert html.count('class="table-wrap report-data-table-wrap"') == 2
    assert html.count('class="report-data-table"') == 2
    assert "function renderReportReasonCell(value)" in html
    assert "report-reason-preview" in html
    assert "report-reason-open-label" in html
    assert "report-reason-close-label" in html
    assert "reportNumericColumns" in html


def _backtest_history(rows):
    frame = pd.DataFrame(rows, columns=["trade_date", "open", "high", "low", "close"])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.date
    return frame


def _backtest_item(**overrides):
    item = {
        "asset_type": "stock",
        "entry_price": 10.0,
        "predicted_sell_price": 12.0,
        "stop_loss": 9.0,
        "invalid_price": 8.5,
        "buy_start": "2026-07-01",
        "buy_end": "2026-07-02",
        "sell_start": "2026-07-03",
        "sell_end": "2026-07-07",
    }
    item.update(overrides)
    return item


def _zero_cost_backtest_config():
    return {
        **DEFAULT_BACKTEST_CONFIG,
        "commission_pct": 0.0,
        "slippage_pct": 0.0,
        "stock_stamp_duty_pct": 0.0,
        "etf_stamp_duty_pct": 0.0,
        "ranking_min_samples": 1,
    }


def test_backtest_evaluates_target_stop_conflict_open_and_not_filled():
    cfg = _zero_cost_backtest_config()
    target_result = evaluate_recommendation(
        _backtest_item(),
        _backtest_history([
            ("2026-07-01", 10.5, 10.6, 9.9, 10.2),
            ("2026-07-02", 10.3, 10.8, 9.6, 10.5),
            ("2026-07-03", 11.0, 12.2, 10.8, 12.0),
        ]),
        dt.date(2026, 7, 3),
        cfg,
    )
    assert target_result["outcome_status"] == "evaluated"
    assert target_result["entry_fill_price"] == 10.0
    assert target_result["exit_price"] == 12.0
    assert target_result["exit_reason"] == "predicted_sell"
    assert target_result["return_pct"] == 20.0

    conflict_result = evaluate_recommendation(
        _backtest_item(),
        _backtest_history([
            ("2026-07-01", 10.0, 10.4, 9.8, 10.2),
            ("2026-07-03", 10.2, 12.4, 8.8, 11.5),
        ]),
        dt.date(2026, 7, 3),
        cfg,
    )
    assert conflict_result["exit_reason"] == "stop_loss"
    assert conflict_result["return_pct"] == -10.0

    open_result = evaluate_recommendation(
        _backtest_item(sell_end="2026-07-10"),
        _backtest_history([
            ("2026-07-01", 10.0, 10.4, 9.8, 10.2),
            ("2026-07-03", 10.2, 10.7, 9.7, 10.5),
        ]),
        dt.date(2026, 7, 3),
        cfg,
    )
    assert open_result["outcome_status"] == "open"
    assert open_result["unrealized_return_pct"] == 5.0

    not_filled_result = evaluate_recommendation(
        _backtest_item(),
        _backtest_history([
            ("2026-07-01", 10.8, 11.0, 10.5, 10.7),
            ("2026-07-02", 10.6, 10.9, 10.2, 10.4),
        ]),
        dt.date(2026, 7, 2),
        cfg,
    )
    assert not_filled_result["outcome_status"] == "not_filled"


def test_midday_defers_window_end_but_keeps_stop_and_target_exits_active():
    cfg = _zero_cost_backtest_config()
    item = _backtest_item(sell_end="2026-07-03")
    ordinary_history = _backtest_history([
        ("2026-07-01", 10.0, 10.4, 9.8, 10.2),
        ("2026-07-03", 10.2, 10.7, 9.7, 10.5),
    ])

    deferred = evaluate_recommendation(
        item,
        ordinary_history,
        dt.date(2026, 7, 3),
        cfg,
        defer_window_end_date=dt.date(2026, 7, 3),
    )
    assert deferred["outcome_status"] == "open"
    assert deferred["exit_reason"] is None
    assert deferred["mark_date"] == "2026-07-03"
    assert deferred["unrealized_return_pct"] == 5.0

    after_close = evaluate_recommendation(
        item,
        ordinary_history,
        dt.date(2026, 7, 3),
        cfg,
    )
    assert after_close["outcome_status"] == "evaluated"
    assert after_close["exit_reason"] == "window_end"
    assert after_close["exit_price"] == 10.5

    stopped = evaluate_recommendation(
        item,
        _backtest_history([
            ("2026-07-01", 10.0, 10.4, 9.8, 10.2),
            ("2026-07-03", 10.2, 10.7, 8.8, 9.4),
        ]),
        dt.date(2026, 7, 3),
        cfg,
        defer_window_end_date=dt.date(2026, 7, 3),
    )
    assert stopped["outcome_status"] == "evaluated"
    assert stopped["exit_reason"] == "stop_loss"

    targeted = evaluate_recommendation(
        _backtest_item(predicted_sell_price=10.6, sell_end="2026-07-03"),
        ordinary_history,
        dt.date(2026, 7, 3),
        cfg,
        defer_window_end_date=dt.date(2026, 7, 3),
    )
    assert targeted["outcome_status"] == "evaluated"
    assert targeted["exit_reason"] == "predicted_sell"


def test_cycle_top_warning_backtest_scores_avoided_loss_instead_of_buying():
    result = evaluate_recommendation(
        _backtest_item(cycle_signal="top", entry_price=5.0),
        _backtest_history([
            ("2026-07-01", 10.0, 10.4, 9.8, 10.2),
            ("2026-07-03", 9.6, 9.8, 8.8, 9.0),
            ("2026-07-07", 8.2, 8.4, 7.8, 8.0),
        ]),
        dt.date(2026, 7, 7),
        _zero_cost_backtest_config(),
    )
    assert result["outcome_status"] == "evaluated"
    assert result["entry_fill_price"] == 10.0
    assert result["exit_price"] == 8.0
    assert result["exit_reason"] == "cycle_top_window_end"
    assert result["return_pct"] == 25.0
    assert result["max_gain_pct"] > 0


def test_one_click_backtest_updates_real_returns_ranking_and_history(tmp_path):
    root = tmp_path
    db_path = root / "data" / "quant_data.sqlite"
    strategy_path = root / "configs" / "strategy.yaml"
    strategy_path.parent.mkdir(parents=True)
    strategy_path.write_text("""
backtest:
  commission_pct: 0
  slippage_pct: 0
  stock_stamp_duty_pct: 0
  etf_stamp_duty_pct: 0
  ranking_min_samples: 1
""", encoding="utf-8")

    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    with sqlite3.connect(db_path) as conn:
        run_sql = """
            INSERT INTO recommendation_runs (
                run_id, created_at, report_date, period, scope, algorithm_key,
                algorithm_label, algorithm_version, algorithm_description,
                config_hash, config_snapshot, algorithm_config, market_regime,
                market_position, market_reason, base_candidate_count,
                recommendation_count, report_path, status
            ) VALUES (?, ?, ?, 'daily', 'all', ?, ?, '1.0', '', ?, '{}', '{}',
                      '', 0, '', 1, 1, '', 'complete')
        """
        conn.execute(run_sql, ("alpha-run", "2026-07-01T10:00:00", "2026-07-01", "alpha", "算法甲", "alpha-hash"))
        conn.execute(run_sql, ("beta-run", "2026-07-01T10:01:00", "2026-07-01", "beta", "算法乙", "beta-hash"))
        item_sql = """
            INSERT INTO recommendation_items (
                run_id, rank, symbol, name, asset_type, entry_price,
                predicted_sell_price, invalid_price, stop_loss,
                buy_start, buy_end, sell_start, sell_end, valid_until,
                outcome_status
            ) VALUES (?, 1, ?, ?, 'stock', 10, 12, 8.5, 9,
                      '2026-07-01', '2026-07-02', '2026-07-03',
                      '2026-07-07', '2026-07-02', 'pending')
        """
        conn.execute(item_sql, ("alpha-run", "600001.SH", "盈利样本"))
        conn.execute(item_sql, ("beta-run", "600002.SH", "亏损样本"))
        conn.execute("""
            CREATE TABLE stock_hist (
                symbol TEXT, trade_date TEXT, open REAL, high REAL, low REAL, close REAL
            )
        """)
        conn.executemany(
            "INSERT INTO stock_hist VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("600001.SH", "2026-07-01", 10.0, 10.4, 9.8, 10.2),
                ("600001.SH", "2026-07-03", 11.0, 12.2, 10.8, 12.0),
                ("600002.SH", "2026-07-01", 10.0, 10.4, 9.8, 10.2),
                ("600002.SH", "2026-07-03", 9.8, 10.0, 8.8, 9.0),
            ],
        )

    first = update_backtest_results(root, db_path, dt.date(2026, 7, 3))
    assert first["processed_items"] == 2
    assert first["newly_evaluated"] == 2
    assert first["ranking"][0]["algorithm_key"] == "alpha"
    assert first["ranking"][0]["avg_return_pct"] == 20.0
    assert first["ranking"][1]["avg_return_pct"] == -10.0

    first_payload = backtest_dashboard_payload(root, db_path)
    assert first_payload["ranking"][0]["evaluated_change"] == 1
    assert first_payload["ranking"][0]["avg_return_change_pct"] == 20.0
    assert len(first_payload["current_items"]) == 2
    assert len(first_payload["historical_items"]) == 2

    second = update_backtest_results(root, db_path, dt.date(2026, 7, 3))
    assert second["changed_items"] == 0
    second_payload = backtest_dashboard_payload(root, db_path)
    assert len(second_payload["update_history"]) == 2
    assert all(row["evaluated_change"] == 0 for row in second_payload["ranking"])
    assert all(row["avg_return_change_pct"] == 0 for row in second_payload["ranking"])


def test_backtest_analysis_filters_visual_metrics_and_server_pagination(tmp_path):
    root = tmp_path
    db_path = root / "data" / "quant_data.sqlite"
    strategy_path = root / "configs" / "strategy.yaml"
    strategy_path.parent.mkdir(parents=True)
    strategy_path.write_text("backtest:\n  ranking_min_samples: 2\n", encoding="utf-8")

    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()

    runs = [
        ("daily-alpha", "2026-07-01", "daily", "all", "alpha", "算法甲", [
            ("600001.SH", "测试甲", "stock", "evaluated", 10.0, None, -2.0, 3),
            ("510001.SH", "测试ETF", "etf", "evaluated", -4.0, None, -5.0, 5),
        ]),
        ("weekly-alpha", "2026-07-08", "weekly", "cyb", "alpha", "算法甲", [
            ("300001.SZ", "测试周报", "stock", "open", None, 3.0, -1.0, 2),
        ]),
        ("monthly-beta", "2026-07-15", "monthly", "all", "beta", "算法乙", [
            ("600001.SH", "测试甲", "stock", "evaluated", 20.0, None, -3.0, 8),
        ]),
        ("daily-beta", "2026-07-20", "daily", "kcb", "beta", "算法乙", [
            ("588000.SH", "科创ETF", "etf", "not_filled", None, None, None, None),
            *[
                (f"58810{index}.SH", f"待回测ETF{index}", "etf", "pending", None, None, None, None)
                for index in range(1, 8)
            ],
        ]),
    ]

    with sqlite3.connect(db_path) as conn:
        for run_id, report_date, period, scope, algorithm, label, items in runs:
            conn.execute("""
                INSERT INTO recommendation_runs (
                    run_id, created_at, report_date, period, scope, algorithm_key,
                    algorithm_label, algorithm_version, algorithm_description,
                    config_hash, config_snapshot, algorithm_config, market_regime,
                    market_position, market_reason, base_candidate_count,
                    recommendation_count, report_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, '1.0', '', ?, '{}', '{}', '', 0, '', ?, ?, '', 'complete')
            """, (
                run_id, f"{report_date}T10:00:00", report_date, period, scope,
                algorithm, label, f"hash-{run_id}", len(items), len(items),
            ))
            conn.executemany("""
                INSERT INTO recommendation_items (
                    run_id, rank, symbol, name, asset_type, outcome_status,
                    return_pct, unrealized_return_pct, max_drawdown_pct,
                    holding_trade_days, entry_date, exit_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (
                    run_id, rank, symbol, name, asset_type, status, return_pct,
                    unrealized, drawdown, holding_days,
                    report_date if status in {"evaluated", "open"} else None,
                    report_date if status == "evaluated" else None,
                )
                for rank, (symbol, name, asset_type, status, return_pct, unrealized, drawdown, holding_days)
                in enumerate(items, start=1)
            ])

    all_data = backtest_analysis_payload(root, db_path, page=2, page_size=10)
    assert all_data["summary"]["recommendation_count"] == 12
    assert all_data["summary"]["evaluated_count"] == 3
    assert all_data["summary"]["open_count"] == 1
    assert all_data["summary"]["not_filled_count"] == 1
    assert all_data["summary"]["avg_return_pct"] == 8.6667
    assert all_data["summary"]["win_rate"] == 66.67
    assert all_data["summary"]["fill_rate"] == 80.0
    assert all_data["items"]["page"] == 2
    assert all_data["items"]["total_pages"] == 2
    assert len(all_data["items"]["rows"]) == 2
    assert {row["algorithm_key"] for row in all_data["algorithm_comparison"]} == {"alpha", "beta"}
    assert {row["period"] for row in all_data["period_comparison"]} == {"daily", "weekly", "monthly"}
    assert {row["asset_type"] for row in all_data["asset_comparison"]} == {"stock", "etf"}
    assert len(all_data["trend"]) == 2
    assert sum(row["count"] for row in all_data["distribution"]) == 3
    assert all_data["options"]["symbol_count"] == 11

    filtered = backtest_analysis_payload(
        root,
        db_path,
        period="daily",
        algorithm="alpha",
        asset_type="stock",
        outcome_status="evaluated",
        symbol="测试甲",
        page=1,
        page_size=20,
    )
    assert filtered["items"]["total"] == 1
    assert filtered["summary"]["avg_return_pct"] == 10.0
    assert filtered["summary"]["win_rate"] == 100.0
    assert filtered["items"]["rows"][0]["symbol"] == "600001.SH"
    assert filtered["items"]["rows"][0]["period_label"] == "日报"
    assert filtered["items"]["rows"][0]["asset_type_label"] == "个股"

    symbol_comparison = backtest_analysis_payload(root, db_path, symbol="600001")
    assert symbol_comparison["items"]["total"] == 2
    assert symbol_comparison["summary"]["avg_return_pct"] == 15.0
    assert {row["algorithm_key"] for row in symbol_comparison["algorithm_comparison"]} == {"alpha", "beta"}


def _insert_dashboard_recommendation_run(
    conn,
    run_id,
    created_at,
    report_path,
    outcome_status="pending",
    return_pct=None,
):
    conn.execute("""
        INSERT INTO recommendation_runs (
            run_id, created_at, report_date, period, scope, algorithm_key,
            algorithm_label, algorithm_version, algorithm_description,
            config_hash, config_snapshot, algorithm_config, market_regime,
            market_position, market_reason, base_candidate_count,
            recommendation_count, report_path, status
        ) VALUES (?, ?, '2026-07-29', 'daily', 'all', 'balanced',
                  '综合平衡', '1.0', '', ?, '{}', '{}', '', 0, '', 5, 1, ?, 'complete')
    """, (run_id, created_at, f"hash-{run_id}", report_path))
    conn.execute("""
        INSERT INTO recommendation_items (
            run_id, rank, symbol, name, asset_type, outcome_status, return_pct
        ) VALUES (?, 1, ?, ?, 'stock', ?, ?)
    """, (run_id, f"600{run_id[-1]}01.SH", run_id, outcome_status, return_pct))


def test_platform_brand_migration_updates_database_without_duplicate_reports(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    report_path = root / "data" / "reports" / "daily" / "daily_recommendation_2026-07-29_all.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(
        _markdown_report("2026-07-29", "600001.SH", "品牌测试", "daily_trigger", 88.0, 12.0),
        encoding="utf-8",
    )
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    legacy_snapshot = json.dumps(
        {"report": {"report_title": "A股自用量化信号报告"}},
        ensure_ascii=False,
        sort_keys=True,
    )
    with sqlite3.connect(db_path) as conn:
        _insert_dashboard_recommendation_run(
            conn,
            "legacy-brand-run",
            "2026-07-29T10:00:00",
            "data/reports/daily/daily_recommendation_2026-07-29_all.md",
        )
        conn.execute(
            "UPDATE recommendation_runs SET config_snapshot = ?, config_hash = 'legacy' WHERE run_id = ?",
            (legacy_snapshot, "legacy-brand-run"),
        )
        dashboard_server._ensure_report_sync_state(conn)
        conn.execute(
            """
            INSERT INTO report_sync_state (
                report_path, source_mtime_ns, source_size, content_hash,
                parser_version, run_id, synced_at, suppressed
            ) VALUES (?, 0, 0, 'legacy', ?, ?, '2026-07-29T10:00:00', 0)
            """,
            (
                "data/reports/daily/daily_recommendation_2026-07-29_all.md",
                dashboard_server.REPORT_SYNC_PARSER_VERSION,
                "legacy-brand-run",
            ),
        )

    first = migrate_platform_brand(db_path, root)
    second = migrate_platform_brand(db_path, root)
    sync = dashboard_server.sync_report_files(db_path, root)

    with sqlite3.connect(db_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        config_snapshot, config_hash = conn.execute(
            "SELECT config_snapshot, config_hash FROM recommendation_runs WHERE run_id = ?",
            ("legacy-brand-run",),
        ).fetchone()
        state_hash = conn.execute(
            "SELECT content_hash FROM report_sync_state WHERE run_id = ?",
            ("legacy-brand-run",),
        ).fetchone()[0]
        run_count = conn.execute("SELECT COUNT(*) FROM recommendation_runs").fetchone()[0]

    assert first["recommendation_runs_updated"] == 1
    assert first["report_sync_states_aligned"] == 1
    assert second["recommendation_runs_updated"] == 0
    assert meta["platform_name"] == PLATFORM_NAME
    assert meta["report_title"] == DEFAULT_REPORT_TITLE
    assert meta["database_display_name"] == DATABASE_DISPLAY_NAME
    assert json.loads(config_snapshot)["report"]["report_title"] == DEFAULT_REPORT_TITLE
    assert config_hash == hashlib.sha256(config_snapshot.encode("utf-8")).hexdigest()
    assert state_hash == hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert sync["synced"] == 0
    assert sync["skipped"] == 1
    assert run_count == 1


def test_algorithm_history_server_side_pagination_and_metrics(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    report_path = root / "data" / "reports" / "daily" / "sample.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# 分页测试报告", encoding="utf-8")
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    with sqlite3.connect(db_path) as conn:
        _insert_dashboard_recommendation_run(conn, "run-1", "2026-07-29T09:00:00", "data/reports/daily/sample.md")
        _insert_dashboard_recommendation_run(conn, "run-2", "2026-07-29T10:00:00", "data/reports/daily/sample.md", "open")
        _insert_dashboard_recommendation_run(conn, "run-3", "2026-07-29T11:00:00", "data/reports/daily/sample.md", "evaluated", 12.5)

    first = dashboard_server.recommendation_history_payload(1, 2, db_path, root)
    second = dashboard_server.recommendation_history_payload(2, 2, db_path, root)

    assert first["total"] == 3
    assert first["total_pages"] == 2
    assert first["page"] == 1
    assert first["page_size"] == 2
    assert [row["run_id"] for row in first["runs"]] == ["run-3", "run-2"]
    assert first["runs"][0]["evaluated_count"] == 1
    assert first["runs"][0]["avg_return_pct"] == 12.5
    assert first["runs"][0]["win_rate"] == 100.0
    assert first["runs"][0]["report_exists"] is True
    assert first["runs"][1]["open_count"] == 1
    assert [row["run_id"] for row in second["runs"]] == ["run-1"]
    assert sum(row["run_count"] for row in first["summary"]) == 3


def test_algorithm_run_report_uses_safe_markdown_path(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    report_path = root / "data" / "reports" / "daily" / "safe.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# 安全报告\n- 可查看", encoding="utf-8")
    outside_path = tmp_path / "outside.md"
    outside_path.write_text("# 不应读取", encoding="utf-8")
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    with sqlite3.connect(db_path) as conn:
        _insert_dashboard_recommendation_run(conn, "safe-run", "2026-07-29T10:00:00", "data/reports/daily/safe.md")
        _insert_dashboard_recommendation_run(conn, "unsafe-run", "2026-07-29T11:00:00", "../outside.md")

    safe = dashboard_server.recommendation_run_report_payload("safe-run", db_path, root)
    unsafe = dashboard_server.recommendation_run_report_payload("unsafe-run", db_path, root)
    history = dashboard_server.recommendation_history_payload(1, 10, db_path, root)
    history_by_id = {row["run_id"]: row for row in history["runs"]}

    assert safe["ok"] is True
    assert safe["report_path"] == "data/reports/daily/safe.md"
    assert "<h1>安全报告</h1>" in safe["html"]
    assert unsafe["ok"] is False
    assert "路径不安全" in unsafe["error"]
    assert history_by_id["safe-run"]["report_exists"] is True
    assert history_by_id["unsafe-run"]["report_exists"] is False
    assert dashboard_server.resolve_markdown_path("../outside.md", root=root) is None


def test_delete_algorithm_run_removes_database_rows_but_keeps_report(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    report_path = root / "data" / "reports" / "daily" / "kept-after-delete.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# 删除数据库后仍保留", encoding="utf-8")
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    with sqlite3.connect(db_path) as conn:
        _insert_dashboard_recommendation_run(conn, "delete-run", "2026-07-29T10:00:00", "data/reports/daily/kept-after-delete.md")
        _insert_dashboard_recommendation_run(conn, "keep-run", "2026-07-29T11:00:00", "data/reports/daily/kept-after-delete.md")

    result = dashboard_server.delete_recommendation_run("delete-run", db_path)

    with sqlite3.connect(db_path) as conn:
        deleted_run_count = conn.execute(
            "SELECT COUNT(*) FROM recommendation_runs WHERE run_id = 'delete-run'"
        ).fetchone()[0]
        deleted_item_count = conn.execute(
            "SELECT COUNT(*) FROM recommendation_items WHERE run_id = 'delete-run'"
        ).fetchone()[0]
        kept_run_count = conn.execute(
            "SELECT COUNT(*) FROM recommendation_runs WHERE run_id = 'keep-run'"
        ).fetchone()[0]
        kept_item_count = conn.execute(
            "SELECT COUNT(*) FROM recommendation_items WHERE run_id = 'keep-run'"
        ).fetchone()[0]

    assert result["ok"] is True
    assert result["deleted_items"] == 1
    assert result["report_file_deleted"] is False
    assert deleted_run_count == 0
    assert deleted_item_count == 0
    assert kept_run_count == 1
    assert kept_item_count == 1
    assert report_path.exists()


def test_delete_algorithm_run_removes_unshared_report_file(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    report_path = root / "data" / "reports" / "daily" / "delete-with-run.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# 跟随实验一起删除", encoding="utf-8")
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    with sqlite3.connect(db_path) as conn:
        _insert_dashboard_recommendation_run(conn, "delete-run", "2026-07-29T10:00:00", "data/reports/daily/delete-with-run.md")

    result = dashboard_server.delete_recommendation_run("delete-run", db_path, root=root)

    with sqlite3.connect(db_path) as conn:
        run_count = conn.execute("SELECT COUNT(*) FROM recommendation_runs").fetchone()[0]
        item_count = conn.execute("SELECT COUNT(*) FROM recommendation_items").fetchone()[0]
    assert result["ok"] is True
    assert result["deleted_runs"] == 1
    assert result["deleted_report_files"] == 1
    assert run_count == 0
    assert item_count == 0
    assert not report_path.exists()


def test_delete_markdown_report_removes_linked_algorithm_record(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    report_path = root / "data" / "reports" / "weekly" / "linked.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# 删除文档并清记录", encoding="utf-8")
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app._ensure_recommendation_tables()
    with sqlite3.connect(db_path) as conn:
        _insert_dashboard_recommendation_run(conn, "linked-run", "2026-07-29T10:00:00", "data/reports/weekly/linked.md")

    result = dashboard_server.delete_markdown_doc("data/reports/weekly/linked.md", root=root, db_path=db_path)

    with sqlite3.connect(db_path) as conn:
        run_count = conn.execute("SELECT COUNT(*) FROM recommendation_runs").fetchone()[0]
        item_count = conn.execute("SELECT COUNT(*) FROM recommendation_items").fetchone()[0]
    assert result["ok"] is True
    assert result["linked_runs_deleted"] == 1
    assert run_count == 0
    assert item_count == 0
    assert not report_path.exists()


def test_delete_historical_experiment_removes_local_result_directory(tmp_path):
    root = tmp_path / "project"
    output = root / "data" / "historical_experiments" / "hist_20260805T120000_abcd1234"
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps({"experiment_id": output.name}, ensure_ascii=False), encoding="utf-8")

    result = dashboard_server.delete_historical_experiments([output.name], root=root)

    assert result["ok"] is True
    assert result["deleted_experiments"] == 1
    assert not output.exists()


def test_dashboard_exposes_delete_buttons_only_for_current_reports_and_cycle_records():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for marker in [
        "algorithmRunsDeleteAllBtn", "/api/algorithm-runs/delete",
        "cycleDeleteAllBtn", "/api/cycle-training/delete",
        "mdDeleteBtn", "mdDeleteCategoryBtn", "/api/md/delete",
        "/api/md/delete-all", "data-md-delete",
    ]:
        assert marker in html
    for retired_marker in [
        "historicalDeleteAllBtn", "/api/historical-experiments/delete",
        "mlDeleteAllBtn", "/api/ml-training/delete",
    ]:
        assert retired_marker not in html


def test_executable_portfolio_arbitrates_period_conflicts_and_records_real_holdings(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    (root / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "600001", "name": "同向标的", "industry": "电子", "enabled": True},
        {"code": "600002", "name": "冲突标的", "industry": "银行", "enabled": True},
    ]).to_csv(root / "lists" / "stocks.csv", index=False)
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "risk.yaml").write_text(
        "portfolio_risk_per_trade_pct: 0.006\n"
        "portfolio_max_industry_pct: 0.25\n"
        "portfolio_correlation_threshold: 0.75\n"
        "portfolio_max_correlated_group_pct: 0.25\n"
        "portfolio_min_confirming_periods: 2\n"
        "portfolio_position_tolerance_pct: 0.02\n"
        "portfolio_min_position_pct: 0.01\n"
        "max_stock_position_pct: 0.12\n"
        "max_etf_position_pct: 0.30\n"
        "max_single_stock_position_pct: 0.15\n",
        encoding="utf-8",
    )
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app.today = dt.date(2026, 8, 3)
    app._ensure_recommendation_tables()
    _, profile = app._algorithm_profile("balanced")

    def signal(symbol, name, negative=False):
        return SignalRow(
            symbol=symbol,
            name=name,
            asset_type="stock",
            strategy_name="cycle_short_top" if negative else "daily_trigger",
            signal_type="cycle_top_risk" if negative else "buy_watch",
            score=90 if not negative else 95,
            base_score=86,
            entry_price=10,
            invalid_price=9.5,
            stop_loss=9.4,
            take_profit_rule="分批止盈",
            max_position_pct=0.12,
            reason="测试裁决",
            risk_note="跌破止损退出",
            predicted_sell_price=12,
        )

    reports = root / "data" / "reports"
    for period in ["daily", "weekly", "monthly"]:
        report_path = reports / period / f"{period}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# 测试", encoding="utf-8")
        rows = [signal("600001.SH", "同向标的")]
        rows.append(signal("600002.SH", "冲突标的", negative=period == "weekly"))
        app._record_recommendation_run(
            f"portfolio-{period}", period, "all", "balanced", profile,
            {"regime": "震荡", "position": 0.30, "reason": "测试仓位"},
            rows, rows, report_path,
        )

    first = build_executable_portfolio(root, db_path, "all", "balanced", dt.date(2026, 8, 3))
    by_symbol = {row["symbol"]: row for row in first["all_signals"]}
    assert first["conclusion"] == "执行组合"
    assert [row["symbol"] for row in first["selected_items"]] == ["600001.SH"]
    assert by_symbol["600001.SH"]["arbitration_status"] == "纳入组合"
    assert by_symbol["600002.SH"]["arbitration_status"] == "冲突等待"
    assert first["target_total_weight_pct"] <= first["total_position_cap_pct"]
    assert first["decision_id"].startswith("portfolio_20260803_")

    saved = upsert_portfolio_holding(db_path, {
        "symbol": "600001", "name": "同向标的", "asset_type": "stock",
        "current_weight_pct": 0.01, "average_cost": 9.8, "quantity": 1000,
    })
    second = build_executable_portfolio(root, db_path, "all", "balanced", dt.date(2026, 8, 3))
    assert saved["symbol"] == "600001.SH"
    assert second["holdings_recorded"] is True
    assert second["holding_actions"][0]["action"] == "加仓"
    assert list_portfolio_holdings(db_path)[0]["symbol"] == "600001.SH"
    assert delete_portfolio_holding(db_path, "600001") is True
    assert list_portfolio_holdings(db_path) == []


def test_multi_timeframe_zero_market_cap_uses_existing_risk_allocation_for_arbitrated_stocks(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    (root / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "600001", "name": "裁决标的一", "industry": "电子", "enabled": True},
        {"code": "600002", "name": "裁决标的二", "industry": "医药", "enabled": True},
    ]).to_csv(root / "lists" / "stocks.csv", index=False)
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "risk.yaml").write_text(
        "portfolio_risk_per_trade_pct: 0.006\n"
        "portfolio_max_industry_pct: 0.25\n"
        "portfolio_correlation_threshold: 0.75\n"
        "portfolio_max_correlated_group_pct: 0.25\n"
        "portfolio_min_confirming_periods: 2\n"
        "portfolio_position_tolerance_pct: 0.02\n"
        "portfolio_min_position_pct: 0.01\n"
        "max_stock_position_pct: 0.12\n"
        "max_etf_position_pct: 0.30\n"
        "max_single_stock_position_pct: 0.15\n",
        encoding="utf-8",
    )
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app.today = dt.date(2026, 8, 3)
    app._ensure_recommendation_tables()
    _, profile = app._algorithm_profile("multi_timeframe_rotation")

    def signal(symbol, name):
        return SignalRow(
            symbol=symbol, name=name, asset_type="stock",
            strategy_name="mtf_stock_daily_setup", signal_type="个股今日可买",
            score=90, base_score=86, entry_price=10, invalid_price=9.5,
            stop_loss=9.4, take_profit_rule="分批止盈", max_position_pct=0.0,
            reason="测试裁决", risk_note="跌破止损退出", predicted_sell_price=12,
        )

    rows = [signal("600001.SH", "裁决标的一"), signal("600002.SH", "裁决标的二")]
    reports = root / "data" / "reports"
    for period in ["daily", "weekly", "monthly"]:
        report_path = reports / period / f"{period}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# 测试", encoding="utf-8")
        app._record_recommendation_run(
            f"zero-cap-{period}", period, "all", "multi_timeframe_rotation", profile,
            {"regime": "防守", "position": 0.0, "reason": "市场总仓位为0"},
            rows, rows, report_path,
        )

    payload = build_executable_portfolio(
        root, db_path, "all", "multi_timeframe_rotation", dt.date(2026, 8, 3),
    )

    assert payload["total_position_cap_pct"] == 0.0
    assert payload["zero_cap_stock_override"] is True
    assert {row["symbol"] for row in payload["selected_items"]} == {"600001.SH", "600002.SH"}
    assert all(0 < row["target_weight_pct"] <= 0.12 for row in payload["selected_items"])
    assert all(row["market_reason"] == "市场总仓位为0" for row in payload["source_reports"])


def test_multi_timeframe_zero_market_cap_stays_empty_without_arbitrated_stock(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    (root / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "600001", "name": "仅周月标的", "industry": "电子", "enabled": True},
    ]).to_csv(root / "lists" / "stocks.csv", index=False)
    (root / "configs").mkdir(parents=True)
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app.today = dt.date(2026, 8, 3)
    app._ensure_recommendation_tables()
    _, profile = app._algorithm_profile("multi_timeframe_rotation")
    row = SignalRow(
        symbol="600001.SH", name="仅周月标的", asset_type="stock",
        strategy_name="mtf_stock_weekly_rank", signal_type="个股周度目标持仓",
        score=90, base_score=86, entry_price=10, invalid_price=9.5,
        stop_loss=9.4, take_profit_rule="分批止盈", max_position_pct=0.0,
        reason="测试裁决", risk_note="等待日报买点", predicted_sell_price=12,
    )
    reports = root / "data" / "reports"
    for period in ["weekly", "monthly"]:
        report_path = reports / period / f"{period}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# 测试", encoding="utf-8")
        app._record_recommendation_run(
            f"zero-empty-{period}", period, "all", "multi_timeframe_rotation", profile,
            {"regime": "防守", "position": 0.0, "reason": "市场总仓位为0"},
            [row], [row], report_path,
        )

    set_portfolio_manual_selection(db_path, {
        "as_of_date": "2026-08-03", "scope": "all",
        "algorithm": "multi_timeframe_rotation", "symbol": "600001.SH", "enabled": True,
    })

    payload = build_executable_portfolio(
        root, db_path, "all", "multi_timeframe_rotation", dt.date(2026, 8, 3),
    )

    assert payload["zero_cap_stock_override"] is False
    assert payload["selected_items"] == []
    assert payload["target_total_weight_pct"] == 0.0
    assert payload["manual_selection_symbols"] == []


def test_multi_timeframe_restores_stock_cap_when_defensive_total_cap_is_nonzero(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    (root / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "002653", "name": "海思科", "industry": "医药", "enabled": True},
    ]).to_csv(root / "lists" / "stocks.csv", index=False)
    (root / "configs").mkdir(parents=True)
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app.today = dt.date(2026, 8, 17)
    app._ensure_recommendation_tables()
    _, profile = app._algorithm_profile("multi_timeframe_rotation")
    signal = SignalRow(
        symbol="002653.SZ", name="海思科", asset_type="stock",
        strategy_name="mtf_stock_daily_setup", signal_type="个股今日可买",
        score=95, base_score=95, entry_price=31.0, invalid_price=29.8,
        stop_loss=29.5, take_profit_rule="分批止盈", max_position_pct=0.0,
        reason="测试裁决", risk_note="跌破止损退出", predicted_sell_price=34.0,
    )
    for period in ["daily", "monthly"]:
        report_path = root / "data" / "reports" / period / f"{period}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# 测试", encoding="utf-8")
        app._record_recommendation_run(
            f"defensive-cap-{period}", period, "all", "multi_timeframe_rotation", profile,
            {"regime": "防守", "position": 1.0, "reason": "100%防守仓位，个股仓位为0"},
            [signal], [signal], report_path,
        )

    payload = build_executable_portfolio(
        root, db_path, "all", "multi_timeframe_rotation", dt.date(2026, 8, 17),
    )

    assert payload["total_position_cap_pct"] == 1.0
    assert payload["zero_cap_stock_override"] is True
    assert payload["zero_total_cap_stock_override"] is False
    assert [row["symbol"] for row in payload["selected_items"]] == ["002653.SZ"]
    assert 0 < payload["selected_items"][0]["target_weight_pct"] <= 0.12


def test_multi_timeframe_manual_selection_prioritizes_eligible_stock(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    (root / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "600001", "name": "自动优先股", "industry": "电子", "enabled": True},
        {"code": "600002", "name": "人工选择股", "industry": "医药", "enabled": True},
    ]).to_csv(root / "lists" / "stocks.csv", index=False)
    (root / "configs").mkdir(parents=True)
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app.today = dt.date(2026, 8, 17)
    app._ensure_recommendation_tables()
    _, profile = app._algorithm_profile("multi_timeframe_rotation")

    def signal(symbol, name, target):
        return SignalRow(
            symbol=symbol, name=name, asset_type="stock",
            strategy_name="mtf_stock_daily_setup", signal_type="个股今日可买",
            score=95, base_score=95, entry_price=10, invalid_price=9.5,
            stop_loss=9.4, take_profit_rule="分批止盈", max_position_pct=0.12,
            reason="测试裁决", risk_note="跌破止损退出", predicted_sell_price=target,
        )

    rows = [
        signal("600001.SH", "自动优先股", 13.0),
        signal("600002.SH", "人工选择股", 11.0),
    ]
    for period in ["daily", "weekly", "monthly"]:
        report_path = root / "data" / "reports" / period / f"{period}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# 测试", encoding="utf-8")
        app._record_recommendation_run(
            f"manual-priority-{period}", period, "all", "multi_timeframe_rotation", profile,
            {"regime": "震荡", "position": 0.1, "reason": "测试总仓位"},
            rows, rows, report_path,
        )

    automatic = build_executable_portfolio(
        root, db_path, "all", "multi_timeframe_rotation", dt.date(2026, 8, 17),
    )
    assert [row["symbol"] for row in automatic["selected_items"]] == ["600001.SH"]

    set_portfolio_manual_selection(db_path, {
        "as_of_date": "2026-08-17", "scope": "all",
        "algorithm": "multi_timeframe_rotation", "symbol": "600002.SH", "enabled": True,
    })
    manual = build_executable_portfolio(
        root, db_path, "all", "multi_timeframe_rotation", dt.date(2026, 8, 17),
    )

    assert manual["manual_selection_symbols"] == ["600002.SH"]
    assert [row["symbol"] for row in manual["selected_items"]] == ["600002.SH"]
    assert manual["selected_items"][0]["manual_selection_enabled"] is True
    assert manual["selected_items"][0]["selection_reason"].startswith("人工确认买入；")
    assert automatic["decision_id"] != manual["decision_id"]


def test_multi_timeframe_manual_selection_does_not_bypass_missing_stop(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    (root / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "600001", "name": "无止损标的", "industry": "电子", "enabled": True},
    ]).to_csv(root / "lists" / "stocks.csv", index=False)
    (root / "configs").mkdir(parents=True)
    app = QuantApp()
    app.root = root
    app.db_path = db_path
    app.today = dt.date(2026, 8, 17)
    app._ensure_recommendation_tables()
    _, profile = app._algorithm_profile("multi_timeframe_rotation")
    signal = SignalRow(
        symbol="600001.SH", name="无止损标的", asset_type="stock",
        strategy_name="mtf_stock_daily_setup", signal_type="个股今日可买",
        score=95, base_score=95, entry_price=10, invalid_price=0,
        stop_loss=0, take_profit_rule="分批止盈", max_position_pct=0.12,
        reason="测试裁决", risk_note="暂无止损", predicted_sell_price=12,
    )
    for period in ["daily", "monthly"]:
        report_path = root / "data" / "reports" / period / f"{period}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# 测试", encoding="utf-8")
        app._record_recommendation_run(
            f"manual-no-stop-{period}", period, "all", "multi_timeframe_rotation", profile,
            {"regime": "震荡", "position": 0.3, "reason": "测试总仓位"},
            [signal], [signal], report_path,
        )
    set_portfolio_manual_selection(db_path, {
        "as_of_date": "2026-08-17", "scope": "all",
        "algorithm": "multi_timeframe_rotation", "symbol": "600001.SH", "enabled": True,
    })

    payload = build_executable_portfolio(
        root, db_path, "all", "multi_timeframe_rotation", dt.date(2026, 8, 17),
    )
    row = next(item for item in payload["all_signals"] if item["symbol"] == "600001.SH")
    assert payload["selected_items"] == []
    assert row["manual_selection_enabled"] is True
    assert row["arbitration_status"] == "风险不可验证"
    assert "人工选择仍需通过核心风控" in row["arbitration_reason"]


def test_executable_portfolio_frontend_has_no_trade_holdings_and_arbitration_views():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "executablePortfolioPanel", "portfolioDecision", "portfolioSelectedTable",
        "portfolioSignalsTable", "portfolioMarketPositionReason", "holdingForm", "holdingActionsTable",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/executable-portfolio" in html
    assert "/api/executable-portfolio/manual-selection" in html
    assert "/api/portfolio-holdings/save" in html
    assert "不交易" in html
    assert "日报定执行点" in html
    assert "市场总仓位判断为 0 的具体原因" in html
    assert "选择买入" in html
    assert "人工操作" in html


def test_portfolio_validation_uses_100_trade_gate_and_tail_metrics(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant_data.sqlite"
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        rows = []
        for index in range(100):
            value = -5.0 if index < 10 else (1.0 if index % 2 else -0.5)
            exit_date = (dt.date(2026, 8, 10) + dt.timedelta(days=index)).isoformat()
            rows.append((
                f"trade-{index}", f"decision-{index}", "2026-08-03T10:00:00", "2026-08-03",
                "all", "balanced", "综合平衡", f"{index:06d}.SZ", "测试", "stock", "电子",
                0.01, "evaluated", "2026-08-04", 10.0, exit_date, 10.0 * (1 + value / 100),
                "window_end", value, value * 0.8, value * 0.6, value * 0.4,
            ))
        conn.executemany("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type, industry,
                target_weight_pct, status, actual_entry_date, actual_entry_price,
                actual_exit_date, actual_exit_price, exit_reason, net_return_pct,
                benchmark_hs300_pct, benchmark_csi500_pct, benchmark_csi1000_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)
        conn.executemany("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type, industry,
                target_weight_pct, status, actual_entry_date, actual_entry_price,
                mark_date, mark_price, unrealized_return_pct
            ) VALUES (?, ?, '2026-08-03T10:00:00', '2026-08-03', 'all',
                      'balanced', '综合平衡', ?, '持仓测试', 'stock', '电子',
                      ?, 'open', '2026-08-04', 10.0, '2026-08-11', ?, ?)
        """, [
            ("open-1", "open-decision-1", "600901.SH", 0.06, 10.4, 4.0),
            ("open-2", "open-decision-2", "600902.SH", 0.04, 9.9, -1.0),
        ])

    payload = portfolio_validation_payload(root, db_path, "balanced", "all")

    assert payload["assessment"]["stage"] == "preliminary"
    assert payload["assessment"]["eligible"] is True
    assert payload["summary"]["completed_count"] == 100
    assert payload["summary"]["ci95_low_pct"] is not None
    assert payload["summary"]["ci95_high_pct"] is not None
    assert payload["summary"]["median_return_pct"] is not None
    assert payload["summary"]["worst_10pct_return_pct"] == -5.0
    assert payload["summary"]["max_consecutive_losses"] >= 10
    assert payload["summary"]["current_total_position_pct"] == 10.0
    assert payload["summary"]["sold_win_rate_pct"] == 45.0
    assert payload["summary"]["including_open_win_rate_pct"] == 45.1
    assert payload["summary"]["sold_total_return_pct"] is not None
    assert payload["summary"]["including_open_total_return_pct"] is not None
    assert payload["summary"]["sold_total_return_direct_pct"] is not None
    assert payload["summary"]["sold_total_return_weighted_pct"] is not None
    assert payload["summary"]["including_open_total_return_direct_pct"] is not None
    assert payload["summary"]["including_open_total_return_weighted_pct"] is not None
    assert payload["summary"]["sold_profitable_count_pct"] == 45.0
    assert payload["summary"]["including_open_profitable_count_pct"] == 45.1
    assert payload["summary"]["sold_profitable_count"] == 45
    assert payload["summary"]["including_open_profitable_count"] == 46
    assert payload["summary"]["profit_loss_ratio"] is not None
    assert payload["summary"]["sharpe_ratio"] is not None
    assert payload["filters"]["status"] == ""
    assert len(payload["comparison"]) == 5
    assert payload["equity_curve"]
    assert payload["comparison"][0]["average_return_pct"] != payload["comparison"][1]["average_return_pct"]
    assert payload["equity_curve"][-1]["strategy"] != payload["equity_curve"][-1]["equal_weight"]


def test_portfolio_validation_frontend_has_metrics_benchmarks_and_trade_details():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "portfolioValidationAssessment", "portfolioValidationStats",
        "portfolioValidationComparisonTable", "portfolioValidationEquityChart",
        "portfolioValidationTradesTable", "portfolioValidationUpdateBtn",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/portfolio-validation" in html
    assert "95% 置信区间" in html
    assert "最差10%" in html
    assert "最大连亏" in html
    assert "当前全部持仓仓位" in html
    assert "已卖出盈利成功率" in html
    assert "含持仓盈利成功率" in html
    assert "已卖出总盈利收益率" in html
    assert "含持仓总盈利收益率" in html
    assert "直接加和 / 按仓位加权" in html
    assert "已卖出盈利单数" in html
    assert "含持仓盈利单数" in html
    assert "个股平均持仓天数" in html
    assert "ETF平均持仓天数" in html
    assert "盈亏比" in html
    assert "最大连续亏损天数" in html
    assert "夏普比率" in html
    assert "持仓天数" in html
    assert "评分（1-100）" in html
    assert "推荐等级" in html
    assert "沪深300" in html
    assert "中证500" in html
    assert "中证1000" in html
    assert "目标价 / 涨幅" in html
    assert "止损价 / 跌幅" in html
    assert "计划买入价格" in html
    assert "当前价格 / 当日涨跌" in html
    assert "actual_entry_price ?? row.recommended_entry_price" in html
    assert "function pollDashboardStatus()" in html
    assert "function refreshOpenPortfolioTradeDetail()" in html
    assert "loadPortfolioTradeDetail(portfolioTradeState.tradeId" in html
    assert "setInterval(() => pollDashboardStatus()" in html


def test_portfolio_profit_ranking_orders_all_completed_cycles_and_excludes_archived(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        conn.executemany("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type, industry,
                target_weight_pct, buy_start, buy_end, sell_start, sell_end,
                status, actual_entry_date, actual_entry_price, actual_exit_date,
                actual_exit_price, exit_reason, net_return_pct, data_through,
                updated_at, is_superseded
            ) VALUES (?, ?, '2026-08-01T10:00:00', '2026-08-01', 'all',
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      'window_end', ?, '2026-08-14', '2026-08-14T16:00:00', ?)
        """, [
            (
                "win-stock", "decision-1", "balanced", "综合平衡", "600001.SH", "盈利股票",
                "stock", "电子", 0.10, "2026-08-01", "2026-08-02", "2026-08-03", "2026-08-04",
                "evaluated", "2026-08-02", 10.0, "2026-08-04", 11.2, 12.0, 0,
            ),
            (
                "win-etf", "decision-2", "multi_timeframe_rotation", "多周期轮动", "510300.SH", "沪深300ETF",
                "etf", "宽基ETF", 0.05, "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06",
                "evaluated", "2026-08-04", 4.0, "2026-08-06", 4.2, 5.0, 0,
            ),
            (
                "loss-stock-next-cycle", "decision-3", "balanced", "综合平衡", "600001.SH", "盈利股票",
                "stock", "电子", 0.20, "2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13",
                "evaluated", "2026-08-11", 10.0, "2026-08-13", 9.7, -3.0, 0,
            ),
            (
                "archived-high-return", "decision-4", "balanced", "综合平衡", "300001.SZ", "归档股票",
                "stock", "计算机", 0.50, "2026-08-01", "2026-08-02", "2026-08-03", "2026-08-04",
                "evaluated", "2026-08-02", 10.0, "2026-08-04", 19.9, 99.0, 1,
            ),
            (
                "still-open", "decision-5", "balanced", "综合平衡", "600002.SH", "尚未卖出",
                "stock", "银行", 0.10, "2026-08-12", "2026-08-13", "2026-08-14", "2026-08-15",
                "open", "2026-08-13", 10.0, None, None, 50.0, 0,
            ),
        ])
        conn.execute("""
            INSERT INTO portfolio_validation_updates (
                update_id, created_at, as_of_date, processed_trades,
                changed_trades, newly_completed, data_through, status
            ) VALUES ('update-1', '2026-08-14T16:05:00', '2026-08-14', 5, 3, 2, '2026-08-14', 'complete')
        """)

    payload = portfolio_profit_ranking_payload(db_path)

    assert [row["trade_id"] for row in payload["rows"]] == [
        "win-stock", "win-etf", "loss-stock-next-cycle",
    ]
    assert [row["rank"] for row in payload["rows"]] == [1, 2, 3]
    assert payload["rows"][0]["portfolio_contribution_pct"] == 1.2
    assert payload["summary"]["completed_count"] == 3
    assert payload["summary"]["profitable_count"] == 2
    assert payload["summary"]["losing_count"] == 1
    assert payload["summary"]["win_rate_pct"] == 66.67
    assert payload["summary"]["total_portfolio_contribution_pct"] == 0.85
    assert payload["data_through"] == "2026-08-14"
    assert len([row for row in payload["rows"] if row["symbol"] == "600001.SH"]) == 2

    etf_only = portfolio_profit_ranking_payload(db_path, asset_type="etf")
    assert [row["trade_id"] for row in etf_only["rows"]] == ["win-etf"]


def test_portfolio_pnl_calendar_groups_periods_filters_status_and_excludes_archived(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    rows = [
        {
            "trade_id": "sold-previous-week", "decision_id": "decision-1",
            "algorithm_key": "balanced", "algorithm_label": "综合平衡",
            "symbol": "600001.SH", "name": "上周盈利", "weight": 0.10,
            "status": "evaluated", "entry_date": "2026-08-03", "entry_price": 10.0,
            "exit_date": "2026-08-09", "exit_price": 11.0, "net_return": 10.0,
            "mark_date": "2026-08-09", "mark_price": 11.0, "unrealized_return": None,
            "archived": 0,
        },
        {
            "trade_id": "sold-selected-day", "decision_id": "decision-2",
            "algorithm_key": "quality", "algorithm_label": "质量优先",
            "symbol": "600002.SH", "name": "当日亏损", "weight": 0.25,
            "status": "evaluated", "entry_date": "2026-08-06", "entry_price": 20.0,
            "exit_date": "2026-08-10", "exit_price": 19.2, "net_return": -4.0,
            "mark_date": "2026-08-10", "mark_price": 19.2, "unrealized_return": None,
            "archived": 0,
        },
        {
            "trade_id": "open-selected-day", "decision_id": "decision-3",
            "algorithm_key": "balanced", "algorithm_label": "综合平衡",
            "symbol": "510300.SH", "name": "当日持仓", "weight": 0.20,
            "status": "open", "entry_date": "2026-08-07", "entry_price": 4.0,
            "exit_date": None, "exit_price": None, "net_return": None,
            "mark_date": "2026-08-10", "mark_price": 4.24, "unrealized_return": 6.0,
            "archived": 0,
        },
        {
            "trade_id": "sold-previous-month", "decision_id": "decision-4",
            "algorithm_key": "quality", "algorithm_label": "质量优先",
            "symbol": "600004.SH", "name": "上月盈利", "weight": 0.10,
            "status": "evaluated", "entry_date": "2026-07-20", "entry_price": 10.0,
            "exit_date": "2026-07-31", "exit_price": 10.8, "net_return": 8.0,
            "mark_date": "2026-07-31", "mark_price": 10.8, "unrealized_return": None,
            "archived": 0,
        },
        {
            "trade_id": "archived-selected-day", "decision_id": "decision-5",
            "algorithm_key": "quality", "algorithm_label": "质量优先",
            "symbol": "600005.SH", "name": "归档记录", "weight": 0.50,
            "status": "evaluated", "entry_date": "2026-08-08", "entry_price": 10.0,
            "exit_date": "2026-08-10", "exit_price": 19.9, "net_return": 99.0,
            "mark_date": "2026-08-10", "mark_price": 19.9, "unrealized_return": None,
            "archived": 1,
        },
    ]
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        conn.execute("""
            CREATE TABLE stock_hist (
                symbol TEXT, trade_date TEXT, open REAL, high REAL, low REAL, close REAL
            )
        """)
        conn.execute("""
            INSERT INTO stock_hist VALUES
            ('600002.SH', '2026-08-07', 20.0, 20.5, 19.9, 20.4)
        """)
        conn.executemany("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type, industry,
                target_weight_pct, buy_start, buy_end, sell_start, sell_end,
                status, actual_entry_date, actual_entry_price, actual_exit_date,
                actual_exit_price, net_return_pct, mark_date, mark_price,
                unrealized_return_pct, data_through, updated_at, is_superseded
            ) VALUES (
                :trade_id, :decision_id, '2026-07-20T10:00:00', '2026-07-20', 'all',
                :algorithm_key, :algorithm_label, :symbol, :name,
                CASE WHEN :symbol LIKE '51%' THEN 'etf' ELSE 'stock' END, '测试分类',
                :weight, :entry_date, :entry_date, :entry_date, COALESCE(:exit_date, '2026-08-20'),
                :status, :entry_date, :entry_price, :exit_date,
                :exit_price, :net_return, :mark_date, :mark_price,
                :unrealized_return, '2026-08-10', '2026-08-10T16:00:00', :archived
            )
        """, rows)

    daily = portfolio_pnl_calendar_payload(
        db_path, view="daily", anchor="2026-08-10", status="all",
    )
    assert daily["selected_period"]["summary"]["total_contribution_pct"] == -0.3
    assert daily["selected_period"]["summary"]["realized_contribution_pct"] == -1.5
    assert daily["selected_period"]["summary"]["unrealized_contribution_pct"] == 1.2
    assert daily["selected_period"]["summary"]["holding_count"] == 2
    assert daily["selected_period"]["summary"]["holding_day_count"] == 2
    assert daily["selected_period"]["status_counts"] == {"all": 2, "open": 1, "evaluated": 1}
    assert {row["trade_id"] for row in daily["details"]} == {
        "sold-selected-day", "open-selected-day",
    }
    assert daily["details"][0]["actual_entry_price"] is not None
    assert daily["details"][0]["event_date"] == "2026-08-10"
    assert daily["algorithm"] == ""
    assert daily["algorithm_label"] == "全部算法"
    assert {
        row["algorithm_key"]: row["trade_count"]
        for row in daily["filter_options"]["algorithms"]
    } == {"balanced": 2, "quality": 2}
    assert len(daily["periods"]) % 7 == 0
    selected_day = next(row for row in daily["periods"] if row["is_selected"])
    assert selected_day["summary"]["trade_count"] == 2
    assert selected_day["summary"]["holding_count"] == 2

    held_day = portfolio_pnl_calendar_payload(
        db_path, view="daily", anchor="2026-08-07", status="all",
    )
    assert held_day["selected_period"]["summary"]["holding_count"] == 2
    assert held_day["selected_period"]["summary"]["completed_count"] == 0
    assert held_day["selected_period"]["summary"]["open_count"] == 2
    assert held_day["selected_period"]["summary"]["total_contribution_pct"] == 0.5
    assert {row["trade_id"] for row in held_day["details"]} == {
        "sold-selected-day", "open-selected-day",
    }
    sold_later = next(row for row in held_day["details"] if row["trade_id"] == "sold-selected-day")
    assert sold_later["status"] == "open"
    assert sold_later["return_pct"] == 2.0
    assert sold_later["portfolio_contribution_pct"] == 0.5

    weekly = portfolio_pnl_calendar_payload(db_path, view="weekly", anchor="2026-08-10")
    assert weekly["selected_period"]["start_date"] == "2026-08-10"
    assert weekly["selected_period"]["end_date"] == "2026-08-16"
    assert weekly["selected_period"]["summary"]["total_contribution_pct"] == -0.3

    monthly = portfolio_pnl_calendar_payload(db_path, view="monthly", anchor="2026-08-10")
    assert monthly["selected_period"]["summary"]["total_contribution_pct"] == 1.2
    assert len(monthly["periods"]) == 12

    yearly = portfolio_pnl_calendar_payload(db_path, view="yearly", anchor="2026-08-10")
    assert yearly["selected_period"]["summary"]["total_contribution_pct"] == 2.0
    assert len(yearly["periods"]) == 10

    open_only = portfolio_pnl_calendar_payload(
        db_path, view="daily", anchor="2026-08-10", status="open",
    )
    assert [row["trade_id"] for row in open_only["details"]] == ["open-selected-day"]
    assert open_only["selected_period"]["summary"]["total_contribution_pct"] == 1.2
    sold_only = portfolio_pnl_calendar_payload(
        db_path, view="daily", anchor="2026-08-10", status="evaluated",
    )
    assert [row["trade_id"] for row in sold_only["details"]] == ["sold-selected-day"]
    assert sold_only["selected_period"]["summary"]["total_contribution_pct"] == -1.5

    balanced_daily = portfolio_pnl_calendar_payload(
        db_path, view="daily", anchor="2026-08-10", algorithm="balanced",
    )
    assert balanced_daily["algorithm"] == "balanced"
    assert balanced_daily["algorithm_label"] == "综合平衡"
    assert balanced_daily["filters"] == {"algorithm": "balanced", "status": "all"}
    assert balanced_daily["selected_period"]["summary"]["total_contribution_pct"] == 1.2
    assert balanced_daily["selected_period"]["status_counts"] == {
        "all": 1, "open": 1, "evaluated": 0,
    }
    assert [row["trade_id"] for row in balanced_daily["details"]] == ["open-selected-day"]

    balanced_weekly = portfolio_pnl_calendar_payload(
        db_path, view="weekly", anchor="2026-08-10", algorithm="balanced",
    )
    assert balanced_weekly["selected_period"]["summary"]["total_contribution_pct"] == 1.2
    balanced_monthly = portfolio_pnl_calendar_payload(
        db_path, view="monthly", anchor="2026-08-10", algorithm="balanced",
    )
    assert balanced_monthly["selected_period"]["summary"]["total_contribution_pct"] == 2.2
    balanced_yearly = portfolio_pnl_calendar_payload(
        db_path, view="yearly", anchor="2026-08-10", algorithm="balanced",
    )
    assert balanced_yearly["selected_period"]["summary"]["total_contribution_pct"] == 2.2

    quality_daily = portfolio_pnl_calendar_payload(
        db_path, view="daily", anchor="2026-08-10", algorithm="quality",
    )
    assert quality_daily["algorithm_label"] == "质量优先"
    assert quality_daily["selected_period"]["summary"]["total_contribution_pct"] == -1.5
    assert [row["trade_id"] for row in quality_daily["details"]] == ["sold-selected-day"]
    assert "日、周、月、年" in daily["methodology"]["algorithm"]
    assert "每个交易日" in daily["methodology"]["unrealized"]
    assert "不会重复累计" in daily["methodology"]["contribution"]
    assert "没有可靠的盘中成交时刻" in daily["methodology"]["time_precision"]


def test_portfolio_pnl_calendar_uses_last_real_trading_day_for_weekend_mark(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        conn.execute("""
            CREATE TABLE stock_hist (
                symbol TEXT, trade_date TEXT, open REAL, high REAL, low REAL, close REAL
            )
        """)
        conn.executemany("INSERT INTO stock_hist VALUES (?, ?, ?, ?, ?, ?)", [
            ("600001.SH", "2026-08-13", 10.0, 10.3, 9.9, 10.2),
            ("600001.SH", "2026-08-14", 10.2, 10.6, 10.1, 10.5),
        ])
        conn.execute("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, algorithm_label, symbol, name, asset_type,
                target_weight_pct, buy_start, buy_end, sell_start, sell_end,
                status, actual_entry_date, actual_entry_price, mark_date,
                mark_price, unrealized_return_pct, data_through, updated_at
            ) VALUES (
                'weekend-mark', 'weekend-decision', '2026-08-13T10:00:00',
                '2026-08-13', 'all', 'balanced', '综合平衡', '600001.SH',
                '周末标记测试', 'stock', 0.10, '2026-08-13', '2026-08-13',
                '2026-08-14', '2026-08-20', 'open', '2026-08-13', 10.0,
                '2026-08-16', 10.5, 5.0, '2026-08-16', '2026-08-16T18:00:00'
            )
        """)

    friday = portfolio_pnl_calendar_payload(db_path, view="daily", anchor="2026-08-14")
    assert friday["selected_period"]["summary"]["holding_count"] == 1
    assert friday["selected_period"]["summary"]["total_contribution_pct"] == 0.3
    assert friday["data_through"] == "2026-08-14"

    sunday = portfolio_pnl_calendar_payload(db_path, view="daily", anchor="2026-08-16")
    default_day = portfolio_pnl_calendar_payload(db_path, view="daily")
    assert sunday["selected_period"]["summary"]["holding_count"] == 0
    assert default_day["anchor_date"] == "2026-08-14"
    assert default_day["navigation"]["today_anchor"] == "2026-08-14"
    assert sunday["selected_period"]["summary"]["total_contribution_pct"] is None
    assert sunday["details"] == []


def test_industry_volume_ranking_compares_daily_and_same_week_progress(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    stocks = [
        ("600001", "科技股", 1, "计算机"),
        ("000001", "银行股", 1, "银行"),
        ("300001", "医药股", 1, "医药生物"),
        ("600999", "待分类", 1, "未分类"),
    ]
    volumes = {
        "2026-08-03": [100, 300, 100, 500],
        "2026-08-04": [100, 300, 100, 500],
        "2026-08-05": [10000, 300, 100, 500],
        "2026-08-10": [400, 200, 50, 600],
        "2026-08-11": [500, 100, 300, 700],
    }
    symbols = ["600001.SH", "000001.SZ", "300001.SZ", "600999.SH"]
    volume_storage = {
        "600001.SH": "shares",
        "000001.SZ": "hands",
        "300001.SZ": "shares",
        "600999.SH": "shares_x100",
    }
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE stock_list (code TEXT, name TEXT, enabled INTEGER, industry TEXT)")
        conn.execute("CREATE TABLE stock_hist (symbol TEXT, trade_date TEXT, volume REAL, amount REAL, close REAL)")
        conn.execute("CREATE INDEX idx_stock_hist_symbol_trade_date ON stock_hist(symbol, trade_date)")
        conn.executemany("INSERT INTO stock_list VALUES (?, ?, ?, ?)", stocks)
        history_rows = []
        for trade_date, day_volumes in volumes.items():
            for symbol, volume in zip(symbols, day_volumes):
                storage = volume_storage[symbol]
                raw_volume = volume if storage == "hands" else volume * (100 if storage == "shares" else 10000)
                close = 10.0
                amount = volume * 100.0 * close
                history_rows.append((symbol, trade_date, raw_volume, amount, close))
        conn.executemany("INSERT INTO stock_hist VALUES (?, ?, ?, ?, ?)", history_rows)
        conn.execute(
            "INSERT INTO stock_hist VALUES ('600001.SH', '2026-08-12', 50000, 500000, 10)"
        )
        conn.execute("CREATE TABLE meta (key TEXT, value TEXT)")
        conn.execute("INSERT INTO meta VALUES ('updated_at', '2026-08-11T16:00:00')")

    payload = industry_volume_ranking_payload(db_path)

    assert payload["data_through"] == "2026-08-11"
    assert payload["coverage"]["raw_latest_date"] == "2026-08-12"
    assert payload["coverage"]["raw_latest_stock_count"] == 1
    assert payload["coverage"]["incomplete_latest_skipped"] is True
    assert payload["coverage"]["enabled_stock_count"] == 4
    assert payload["coverage"]["classified_stock_count"] == 3
    assert payload["coverage"]["unclassified_stock_count"] == 1
    assert payload["coverage"]["classification_coverage_pct"] == 75.0
    assert payload["coverage"]["latest_unclassified_volume_share_pct"] == 43.75
    assert payload["daily"]["market_volume"] == 1600.0
    assert payload["units"]["volume"] == "手"
    assert "统一换算成“手”" in payload["methodology"]["volume_unit"]
    assert [row["industry"] for row in payload["daily"]["rows"]] == ["计算机", "医药生物", "银行"]
    assert "未分类" not in {row["industry"] for row in payload["daily"]["rows"]}
    assert payload["daily"]["previous_date"] == "2026-08-10"
    medical_daily = next(row for row in payload["daily"]["rows"] if row["industry"] == "医药生物")
    assert medical_daily["rank"] == 2
    assert medical_daily["rank_change"] == 1

    assert payload["weekly"]["current_session_count"] == 2
    assert payload["weekly"]["previous_session_count"] == 2
    assert payload["weekly"]["previous_trading_dates"] == ["2026-08-03", "2026-08-04"]
    technology_week = next(row for row in payload["weekly"]["rows"] if row["industry"] == "计算机")
    assert technology_week["volume"] == 900.0
    assert technology_week["previous_volume"] == 200.0
    assert technology_week["volume_change_pct"] == 350.0
    medical_comparison = next(row for row in payload["comparison"]["rows"] if row["industry"] == "医药生物")
    assert medical_comparison["today_vs_weekly_average_pct"] == 71.4286
    assert medical_comparison["trend"] == "今日升温"


def test_portfolio_validation_frontend_has_profit_and_industry_volume_rankings():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "portfolioProfitRankingBtn", "portfolioProfitRankingModal", "portfolioProfitRankingTable",
        "industryVolumeRankingBtn", "industryVolumeRankingModal", "industryVolumeRankingTable",
        "industryVolumeRankingTabs",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/portfolio-validation/profit-ranking" in html
    assert "/api/industry-volume-ranking" in html
    assert "日周对比" in html
    assert "今日榜" in html
    assert "本周榜" in html
    assert 'data-industry-volume-view="comparison"' in html
    assert "相同交易进度比较" in html
    assert "每次打开都会重新计算" in html
    assert "volume_unit" in html


def test_portfolio_validation_frontend_has_interactive_pnl_calendar():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "portfolioPnlCalendarBtn", "portfolioPnlCalendarModal",
        "portfolioPnlCalendarViewTabs", "portfolioPnlCalendarGrid",
        "portfolioPnlCalendarDetails", "portfolioPnlCalendarStatusTabs",
        "portfolioPnlCalendarAlgorithm",
        "portfolioPnlCalendarPrevBtn", "portfolioPnlCalendarNextBtn",
        "portfolioPnlCalendarTodayBtn", "portfolioPnlCalendarRefreshBtn",
    ]:
        assert f'id="{element_id}"' in html
    assert html.index('id="portfolioValidationAnalyticsBtn"') < html.index('id="portfolioPnlCalendarBtn"')
    assert "/api/portfolio-validation/pnl-calendar" in html
    assert '<option value="">全部算法</option>' in html
    assert "algorithm: portfolioPnlCalendarState.algorithm" in html
    assert "loadPortfolioPnlCalendar({ algorithm: event.target.value || '' })" in html
    for view in ["daily", "weekly", "monthly", "yearly"]:
        assert f'data-pnl-calendar-view="{view}"' in html
    for status in ["all", "open", "evaluated"]:
        assert f'data-pnl-calendar-status="{status}"' in html
    assert "买入价格 / 时间" in html
    assert "卖出价格 / 时间" in html
    assert "当前价格 / 标记时间" in html
    assert "没有可靠的盘中成交时刻" in html
    assert "期内持仓标的 / 持仓交易日" in html
    assert "无持仓" in html
    assert "loadPortfolioPnlCalendar()" in html
    assert "refreshOpenRankingModals()" in html


def test_portfolio_validation_archives_duplicate_cycles_and_blocks_overlapping_active_trade(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        base = (
            "2026-08-03T10:00:00", "2026-08-03", "all", "balanced", "综合平衡",
            "600001.SH", "测试股票", "stock", 0.05, "2026-08-04", "2026-08-06",
            "2026-08-07", "2026-08-14",
        )
        conn.execute("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope, algorithm_key,
                algorithm_label, symbol, name, asset_type, target_weight_pct,
                buy_start, buy_end, sell_start, sell_end, status
            ) VALUES ('old-1', 'decision-1', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')
        """, base)
        conn.execute("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope, algorithm_key,
                algorithm_label, symbol, name, asset_type, target_weight_pct,
                buy_start, buy_end, sell_start, sell_end, status,
                actual_entry_date, actual_entry_price, actual_exit_date, actual_exit_price
            ) VALUES ('old-2', 'decision-2', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'evaluated',
                      '2026-08-04', 10.0, '2026-08-11', 11.0)
        """, base)
        ensure_portfolio_validation_schema(conn)
        visible = conn.execute(
            "SELECT trade_id FROM portfolio_simulated_trades WHERE is_superseded = 0"
        ).fetchall()
        assert visible == [("old-2",)]

        payload = {
            "as_of_date": "2026-08-12", "scope": "all", "algorithm_key": "balanced",
            "algorithm_label": "综合平衡", "selected_items": [{
                "symbol": "600002.SH", "name": "持仓测试", "asset_type": "stock",
                "target_weight_pct": 0.05, "buy_start": "2026-08-12", "buy_end": "2026-08-14",
                "sell_start": "2026-08-17", "sell_end": "2026-08-24",
            }],
        }
        assert register_portfolio_trades(conn, payload, "decision-3") == 1
        shifted = json.loads(json.dumps(payload))
        shifted["as_of_date"] = "2026-08-13"
        shifted["selected_items"][0].update({
            "buy_start": "2026-08-13", "buy_end": "2026-08-17",
            "sell_start": "2026-08-18", "sell_end": "2026-08-25",
        })
        assert register_portfolio_trades(conn, shifted, "decision-4") == 0


def test_portfolio_trade_detail_returns_real_candles_and_execution_markers(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant.sqlite"
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        conn.execute("""
            CREATE TABLE stock_hist (
                symbol TEXT, trade_date TEXT, open REAL, high REAL, low REAL, close REAL
            )
        """)
        conn.executemany(
            "INSERT INTO stock_hist VALUES ('600001.SH', ?, ?, ?, ?, ?)",
            [("2026-08-03", 9.8, 10.2, 9.7, 10.0), ("2026-08-04", 10.0, 10.8, 9.9, 10.6),
             ("2026-08-05", 10.6, 11.2, 10.5, 11.0)],
        )
        conn.execute("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope, algorithm_key,
                symbol, name, asset_type, target_weight_pct, buy_start, buy_end, sell_start,
                sell_end, status, actual_entry_date, actual_entry_price, actual_exit_date,
                actual_exit_price, recommended_entry_price, predicted_sell_price, stop_loss
            ) VALUES (
                'detail-1', 'decision-1', '2026-08-03T10:00:00', '2026-08-03', 'all',
                'balanced', '600001.SH', '测试股票', 'stock', 0.05, '2026-08-03',
                '2026-08-04', '2026-08-05', '2026-08-05', 'evaluated', '2026-08-04',
                10.1, '2026-08-05', 11.0, 10.0, 11.2, 9.5
            )
        """)

    detail = portfolio_trade_detail_payload(root, db_path, "detail-1")
    assert detail["ok"] is True
    assert len(detail["candles"]) == 3
    assert detail["markers"]["buy"] == {"date": "2026-08-04", "price": 10.1}
    assert detail["markers"]["sell"] == {"date": "2026-08-05", "price": 11.0}
    assert detail["markers"]["recommended_buy"] == {"date": "2026-08-03", "price": 10.0}
    assert detail["markers"]["recommended_sell"] == {"date": "2026-08-05", "price": 11.2}
    assert detail["markers"]["stop_loss"] == {"date": "2026-08-03", "price": 9.5}
    assert detail["markers"]["actual_buy"] == {"date": "2026-08-04", "price": 10.1}
    assert detail["markers"]["actual_sell"] == {"date": "2026-08-05", "price": 11.0}
    assert detail["candles"][1]["change_pct"] == 6.0
    assert detail["candles"][2]["change_pct"] == 3.7736
    assert detail["trade"]["status_label"] == "已卖出"
    assert detail["quote"]["current_price"] == 11.0
    assert detail["quote"]["change_pct"] == 3.7736


def test_portfolio_validation_uses_intraday_spot_as_temporary_today_bar(tmp_path):
    root = tmp_path / "project"
    db_path = root / "data" / "quant.sqlite"
    (root / "data" / "cache" / "spot").mkdir(parents=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        ensure_portfolio_validation_schema(conn)
        conn.execute("CREATE TABLE stock_hist (symbol TEXT, trade_date TEXT, open REAL, high REAL, low REAL, close REAL)")
        conn.execute("INSERT INTO stock_hist VALUES ('600001.SH', '2026-08-12', 10, 10.2, 9.8, 10)")
        conn.execute("""
            CREATE TABLE stock_spot (
                code TEXT, zxj REAL, zdf REAL, "代码" INTEGER,
                "开盘价" REAL, "最高价" REAL, "最低价" REAL, "昨收" REAL,
                "数据日期" TEXT, "更新时间" TEXT
            )
        """)
        conn.execute("""
            INSERT INTO stock_spot VALUES (
                'sh600001', 10.8, 8.0, 600001, 10.1, 10.9, 10.0, 10.0,
                '2026-08-13', '2026-08-13T12:30:00+08:00'
            )
        """)
        conn.execute("""
            INSERT INTO portfolio_simulated_trades (
                trade_id, decision_id, created_at, recommendation_date, scope,
                algorithm_key, symbol, name, asset_type, target_weight_pct,
                recommended_entry_price, stop_loss, predicted_sell_price,
                buy_start, buy_end, sell_start, sell_end, status
            ) VALUES ('intraday-1', 'decision-1', '2026-08-13T12:00:00', '2026-08-13',
                      'all', 'balanced', '600001.SH', '测试股票', 'stock', 0.05,
                      10.5, 9.5, 11.5, '2026-08-13', '2026-08-13', '2026-08-14', '2026-08-18', 'pending')
        """)
    spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
    spot_path.write_text("code,zxj,zdf\nsh600001,10.8,8.0\n", encoding="utf-8")
    import os
    os.utime(spot_path, (pd.Timestamp("2026-08-13 12:30").timestamp(),) * 2)

    update = update_portfolio_validation(root, db_path, dt.date(2026, 8, 13))
    assert update["data_through"] == "2026-08-13"
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT mark_date, mark_price, data_through FROM portfolio_simulated_trades WHERE trade_id='intraday-1'"
        ).fetchone()
    assert row == ("2026-08-13", 10.8, "2026-08-13")

    detail = portfolio_trade_detail_payload(root, db_path, "intraday-1")
    assert detail["candles"][-1]["date"] == "2026-08-13"
    assert detail["quote"]["quote_date"] == "2026-08-13"


def test_stock_spot_without_real_ohlc_does_not_fabricate_intraday_candle(tmp_path):
    root = tmp_path / "project"
    spot_path = root / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
    spot_path.parent.mkdir(parents=True)
    spot_path.write_text("code,zxj,zdf\nsh600001,10.8,8.0\n", encoding="utf-8")
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('CREATE TABLE stock_spot (code TEXT, zxj REAL, zdf REAL, "代码" INTEGER)')
        conn.execute("INSERT INTO stock_spot VALUES ('sh600001', 10.8, 8.0, 600001)")
        bar = _spot_bar(conn, root, "stock", "600001.SH", dt.date.today())

    assert bar.empty


def test_portfolio_trade_chart_supports_candle_details_and_toggleable_price_levels():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    assert "data-trade-level-toggle" in html
    assert "portfolioTradeCandleReadout" in html
    assert "点击任意一天的 K 线柱" in html
    for label in ["推荐买入", "推荐卖出", "止损", "实际买入", "实际卖出"]:
        assert label in html


def _prepare_governance_fixture(root, sample_count):
    db_path = root / "data" / "quant_data.sqlite"
    model_dir = root / "data" / "ml_models"
    model_dir.mkdir(parents=True)
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "strategy.yaml").write_text(
        "machine_learning:\n  shadow_min_completed: 100\n  shadow_min_days: 20\n"
        "  shadow_min_excess_return_pct: 0.15\n  shadow_min_win_rate_improvement: 0.0\n",
        encoding="utf-8",
    )
    (model_dir / "active_manifest.json").write_text(
        json.dumps({"training_run_id": "ml_active"}), encoding="utf-8"
    )
    (model_dir / "challenger_manifest.json").write_text(
        json.dumps({"training_run_id": "ml_challenger", "periods": {}}), encoding="utf-8"
    )
    with sqlite3.connect(db_path) as conn:
        ensure_ml_schema(conn)
        conn.executescript("""
            CREATE TABLE recommendation_items (
                run_id TEXT, rank INTEGER, return_pct REAL, outcome_status TEXT,
                ml_meta_label_available INTEGER, ml_trade_decision TEXT,
                ml_uncertainty_rejected INTEGER
            );
            CREATE TABLE recommendation_runs (
                report_date TEXT, market_regime TEXT, market_position REAL,
                status TEXT, created_at TEXT
            );
        """)
        conn.execute(
            "INSERT INTO recommendation_runs VALUES (?, ?, ?, ?, ?)",
            ("2026-08-03", "偏多可交易", 0.6, "complete", "2026-08-03T10:00:00"),
        )
        for index in range(sample_count):
            report_date = (dt.date(2026, 1, 1) + dt.timedelta(days=index % 20)).isoformat()
            conn.execute("""
                INSERT INTO ml_prediction_log (
                    recommendation_run_id, rank, symbol, report_date, period,
                    asset_type, expected_return_pct, win_probability,
                    actual_return_pct, outcome_status, created_at
                ) VALUES (?, ?, ?, ?, 'daily', 'stock', ?, ?, ?, 'evaluated', ?)
            """, (f"run-{index}", 1, f"{index:06d}.SZ", report_date, -0.5, 0.4, -0.5, report_date))
            conn.execute("""
                INSERT INTO ml_shadow_predictions (
                    recommendation_run_id, rank, symbol, report_date, period,
                    challenger_training_run_id, expected_return_pct, win_probability,
                    meta_trade_probability, uncertainty_pct, confidence, would_trade,
                    actual_return_pct, outcome_status, created_at
                ) VALUES (?, ?, ?, ?, 'daily', 'ml_challenger', ?, ?, ?, 1, 0.8, 1, ?, 'evaluated', ?)
            """, (f"run-{index}", 1, f"{index:06d}.SZ", report_date, 1.0, 0.7, 0.7, 1.0, report_date))
    return db_path


def test_challenger_cannot_promote_before_100_completed_trades(tmp_path):
    root = tmp_path / "project"
    db_path = _prepare_governance_fixture(root, 99)

    result = evaluate_challenger_promotion(root, db_path)

    assert result["promoted"] is False
    assert result["promotion"]["eligible"] is False
    assert (root / "data" / "ml_models" / "active_manifest.json").exists()
    assert (root / "data" / "ml_models" / "challenger_manifest.json").exists()


def test_challenger_promotes_only_after_all_shadow_thresholds(tmp_path):
    root = tmp_path / "project"
    db_path = _prepare_governance_fixture(root, 100)

    before = model_governance_payload(root, db_path)
    result = evaluate_challenger_promotion(root, db_path)

    assert before["promotion"]["eligible"] is True
    assert result["promoted"] is True
    active = json.loads((root / "data" / "ml_models" / "active_manifest.json").read_text(encoding="utf-8"))
    assert active["training_run_id"] == "ml_challenger"
    assert not (root / "data" / "ml_models" / "challenger_manifest.json").exists()
    assert list((root / "data" / "ml_models" / "archive").glob("*.json"))


def test_ml_overlay_ranks_same_day_and_rejects_weak_meta_or_uncertainty(monkeypatch):
    app = QuantApp()
    app.ml_predictions_enabled = True
    app.ml_predictor = SimpleNamespace(available=True, training_run_id="active-test")
    app.ml_challenger_predictor = SimpleNamespace(available=False)
    monkeypatch.setattr(app, "_get_stock_hist", lambda symbol: pd.DataFrame({"close": [10, 11]}))

    predictions = {
        "600001.SH": (5.0, 0.70, 2.0, 0.80),
        "600002.SH": (2.0, 0.30, 2.0, 0.80),
        "600003.SH": (1.0, 0.70, 10.0, 0.10),
    }

    def predict(history, period, asset_type, signal, model_key):
        expected, meta_probability, uncertainty, confidence = predictions[signal.symbol]
        return {
            "available": True, "model_key": "ensemble", "model_label": "测试集成",
            "model_version": "3.0", "feature_version": "3.0",
            "expected_return_pct": expected, "win_probability": 0.60,
            "expected_upside_pct": expected + 1, "expected_drawdown_pct": -2,
            "uncertainty_pct": uncertainty, "quality_score": 0.8, "confidence": confidence,
            "return_signal_available": True, "probability_signal_available": True,
            "meta_label_available": True, "meta_trade_probability": meta_probability,
            "probability_calibration_sample_count": 500, "calibrated": True,
        }

    app.ml_predictor.predict = predict
    signals = [SignalRow(
        symbol=symbol, name=symbol, asset_type="stock", strategy_name="daily_trigger",
        signal_type="buy_watch", score=85, entry_price=10, invalid_price=9.5,
        stop_loss=9.3, take_profit_rule="test", max_position_pct=0.1,
        reason="test", risk_note="test", predicted_sell_price=11,
    ) for symbol in predictions]
    _, profile = app._algorithm_profile("balanced")

    rows, runtime = app._apply_machine_learning_overlay(signals, "daily", profile)
    by_symbol = {row.symbol: row for row in rows}

    assert runtime["predicted_count"] == 3
    assert runtime["meta_passed_count"] == 1
    assert runtime["meta_rejected_count"] == 1
    assert runtime["uncertainty_rejected_count"] == 1
    assert runtime["cross_sectional_ranked_count"] == 3
    assert by_symbol["600001.SH"].ml_cross_sectional_percentile == 1.0
    assert by_symbol["600001.SH"].ml_trade_decision == "通过ML交易门禁"
    assert by_symbol["600002.SH"].ml_trade_decision == "拒绝：Meta-label不通过"
    assert by_symbol["600003.SH"].ml_uncertainty_rejected is True
    assert by_symbol["600003.SH"].ml_trade_decision == "拒绝：不确定性过高"


def test_market_regime_routes_strategy_and_scales_position():
    app = QuantApp()
    app.ml_predictions_enabled = False
    signal = SignalRow(
        symbol="600001.SH", name="趋势测试", asset_type="stock",
        strategy_name="daily_trigger", signal_type="buy_watch", score=90,
        entry_price=10, invalid_price=9.5, stop_loss=9.3,
        take_profit_rule="test", max_position_pct=0.1, reason="test",
        risk_note="test", predicted_sell_price=12,
    )

    _, _, trend = app._apply_recommendation_algorithm(
        [signal], "daily", "balanced", {"regime": "偏多可交易"}
    )
    _, _, decline = app._apply_recommendation_algorithm(
        [signal], "daily", "balanced", {"regime": "下跌防守"}
    )

    assert trend[0].market_regime_bucket == "trend"
    assert decline[0].market_regime_bucket == "decline"
    assert decline[0].max_position_pct == trend[0].max_position_pct * 0.5
    assert decline[0].score < trend[0].score


def test_retired_model_governance_frontend_is_replaced_by_current_algorithm_catalog():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for retired_marker in [
        'id="modelGovernancePanel"', 'id="modelGovernanceCapabilities"',
        'id="modelGovernanceComparison"', 'id="modelGovernanceCalibration"',
        'id="modelGovernanceEvaluateBtn"', "/api/model-governance",
    ]:
        assert retired_marker not in html
    assert 'id="currentAlgorithmsPanel"' in html
    assert 'id="currentAlgorithmCards"' in html
    assert 'id="currentAlgorithmPortfolioBtn"' in html


def _wait_for_ml_data_revalidation(timeout_seconds: float = 3.0) -> dict:
    attempts = max(1, int(timeout_seconds / 0.01))
    for _ in range(attempts):
        state = dashboard_server.ml_data_revalidation_status_payload()
        if (
            not state.get("running")
            and not dashboard_server.ML_DATA_REVALIDATION_RUN_LOCK.locked()
            and not dashboard_server.ML_TRAINING_RUN_LOCK.locked()
        ):
            return state
        threading.Event().wait(0.01)
    raise AssertionError("数据更新并重新验证任务未在测试时限内结束")


def test_ml_data_revalidation_updates_before_training_with_small_sample(monkeypatch, tmp_path):
    db_path = tmp_path / "data" / "quant_data.sqlite"
    calls = []
    latest_data = {"date": "2026-08-14"}

    def fake_update(*_args, **kwargs):
        calls.append((
            "update",
            kwargs.get("command"),
            kwargs.get("trigger"),
            kwargs.get("auto_generate_reports"),
        ))
        latest_data["date"] = "2026-08-15"
        return {
            "ok": True,
            "run_id": "data-small-001",
            "completed_at": "2026-08-16T09:01:00",
            "output": "已写入 6 条小样本行情",
        }

    def fake_training(root, selected_db, config, progress=None):
        assert root == tmp_path.resolve()
        assert selected_db == db_path.resolve()
        assert latest_data["date"] == "2026-08-15"
        assert config["models"] == list(dashboard_server.MODEL_LABELS)
        assert config["periods"] == list(dashboard_server.PERIOD_HORIZONS)
        assert config["max_training_rows"] == dashboard_server.FULL_TRAINING_MAX_ROWS == 500_000
        assert config["max_validation_rows"] == dashboard_server.FULL_VALIDATION_MAX_ROWS == 200_000
        assert config["evaluation_only"] is False
        assert config["random_validation_cutoffs"] is False
        assert config["training_scope"] == "full"
        calls.append(("train", latest_data["date"]))
        result = {
            "ok": True,
            "status": "complete",
            "training_run_id": "ml_small_001",
            "completed_at": "2026-08-16T09:02:00",
            "data_start": "2026-08-08",
            "data_end": latest_data["date"],
            "history_rows": 6,
            "outcome_rows": 3,
            "output_dir": str(tmp_path / "data" / "ml_models" / "ml_small_001"),
            "periods": [{
                "period": "daily",
                "models": [{
                    "model_key": "random_forest",
                    "validation_rows": 2,
                    "is_usable": True,
                }],
            }],
            "promotion": {
                "promoted_any": False,
                "calibrator_status": "挑战者影子运行中",
            },
        }
        if progress:
            progress({
                "phase": "training",
                "message": "正在用 6 条小样本验证流程",
                "percent": 55.0,
                "training_run_id": result["training_run_id"],
            })
            progress({
                "phase": "complete",
                "message": "小样本验证完成",
                "percent": 100.0,
                "training_run_id": result["training_run_id"],
                "result": result,
            })
        return result

    monkeypatch.setattr(dashboard_server, "execute_data_update", fake_update)
    monkeypatch.setattr(dashboard_server, "run_ml_training", fake_training)

    started = dashboard_server.start_ml_data_revalidation(
        raw_config={
            "models": ["random_forest"],
            "periods": ["daily"],
            "max_training_rows": 5_000,
            "max_validation_rows": 1_000,
            "evaluation_only": True,
            "random_validation_cutoffs": True,
            "training_scope": "quick",
        },
        task_id="test-small-revalidation",
        root=tmp_path,
        db_path=db_path,
    )
    state = _wait_for_ml_data_revalidation()

    assert started["ok"] is True
    assert calls == [
        ("update", "update_all_data", "manual_ml_revalidation", False),
        ("train", "2026-08-15"),
    ]
    assert state["phase"] == "complete"
    assert state["data_update_run_id"] == "data-small-001"
    assert state["training_run_id"] == "ml_small_001"
    assert state["result"]["data_through"] == "2026-08-15"
    assert state["result"]["validation_rows"] == 2
    assert state["result"]["conclusion"] == "挑战者影子运行中"
    history = dashboard_server.task_history_payload(db_path=db_path)
    top_task = next(row for row in history["runs"] if row["task_id"] == "test-small-revalidation")
    assert top_task["status"] == "complete"


def test_ml_data_revalidation_stops_when_data_update_fails(monkeypatch, tmp_path):
    db_path = tmp_path / "data" / "quant_data.sqlite"
    training_called = []

    monkeypatch.setattr(
        dashboard_server,
        "execute_data_update",
        lambda *_args, **_kwargs: {
            "ok": False,
            "run_id": "data-small-failed",
            "completed_at": "2026-08-16T09:11:00",
            "output": "样例数据源暂时不可用",
        },
    )

    def must_not_train(*_args, **_kwargs):
        training_called.append(True)
        raise AssertionError("数据更新失败后不应启动模型训练")

    monkeypatch.setattr(dashboard_server, "run_ml_training", must_not_train)

    started = dashboard_server.start_ml_data_revalidation(
        raw_config={"models": ["random_forest"], "periods": ["daily"]},
        task_id="test-failed-revalidation",
        root=tmp_path,
        db_path=db_path,
    )
    state = _wait_for_ml_data_revalidation()

    assert started["ok"] is True
    assert training_called == []
    assert state["phase"] == "error"
    assert state["data_update_run_id"] == "data-small-failed"
    assert "样例数据源暂时不可用" in state["error"]
    assert state["message"] == "增量数据检查未完成，未启动机器学习训练与验证"


def test_recent_ml_challenger_validation_keeps_model_fresh(tmp_path):
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "strategy.yaml").write_text(
        "machine_learning:\n"
        "  models: [random_forest]\n"
        "  periods: [daily]\n"
        "  retrain_max_age_days: 7\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "data" / "ml_models"
    model_dir.mkdir(parents=True)
    (model_dir / "active_manifest.json").write_text(
        json.dumps({"training_run_id": "ml_old", "completed_at": "2026-07-30T10:00:00"}),
        encoding="utf-8",
    )
    (model_dir / "challenger_manifest.json").write_text(
        json.dumps({"training_run_id": "ml_new", "completed_at": "2026-08-14T10:00:00"}),
        encoding="utf-8",
    )

    payload = dashboard_server.freshness_payload(
        now=dt.datetime(2026, 8, 16, 12, 0, 0),
        root=tmp_path,
    )
    model = next(row for row in payload["items"] if row["key"] == "ml_model")

    assert model["status"] == "fresh"
    assert model["active_updated_at"] == "2026-07-30 10:00:00"
    assert model["last_validated_at"] == "2026-08-14 10:00:00"
    assert model["last_validation_source"] == "challenger"
    assert "最近一次重新验证" in model["message"]


def test_dashboard_contains_ml_data_update_and_revalidation_action():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    assert "数据更新并重新验证" in html
    assert "/api/ml/update-and-revalidate" in html
    assert "data-today-ml-revalidate" in html
    assert "startMLDataRevalidation" in html
    assert "data.data_revalidation?.running" in html


def test_data_update_for_ml_revalidation_skips_old_model_reports(monkeypatch, tmp_path):
    db_path = tmp_path / "data" / "quant_data.sqlite"
    calls = []
    monkeypatch.setattr(dashboard_server, "ROOT", tmp_path)
    monkeypatch.setattr(dashboard_server, "DB_PATH", db_path)
    monkeypatch.setattr(
        dashboard_server.subprocess,
        "run",
        lambda *_args, **_kwargs: calls.append("data") or SimpleNamespace(
            returncode=0,
            stdout="已接入 6 条最新样例行情",
        ),
    )
    monkeypatch.setattr(
        dashboard_server,
        "generate_all_reports",
        lambda **_kwargs: calls.append("reports") or {"ok": True},
    )
    monkeypatch.setattr(
        dashboard_server,
        "update_portfolio_validation",
        lambda *_args, **_kwargs: calls.append("validation") or {
            "processed_trades": 0,
            "changed_trades": 0,
            "data_through": "2026-08-15",
        },
    )

    result = dashboard_server.execute_data_update(
        command="update_all_data",
        trigger="manual_ml_revalidation",
        db_path=db_path,
        root=tmp_path,
        auto_generate_reports=False,
    )

    assert result["ok"] is True
    assert result["auto_reports"] is None
    assert calls == ["data", "validation"]


def _wait_for_cycle_data_revalidation(timeout_seconds: float = 3.0) -> dict:
    attempts = max(1, int(timeout_seconds / 0.01))
    for _ in range(attempts):
        state = dashboard_server.cycle_data_revalidation_status_payload()
        if (
            not state.get("running")
            and not dashboard_server.CYCLE_DATA_REVALIDATION_RUN_LOCK.locked()
            and not dashboard_server.CYCLE_TRAINING_RUN_LOCK.locked()
        ):
            return state
        threading.Event().wait(0.01)
    raise AssertionError("周期顶底数据更新并重新验证任务未在测试时限内结束")


def test_cycle_data_revalidation_updates_before_training_with_small_sample(monkeypatch, tmp_path):
    db_path = tmp_path / "data" / "quant_data.sqlite"
    calls = []
    latest_data = {"date": "2026-08-14"}

    def fake_update(*_args, **kwargs):
        calls.append((
            "update",
            kwargs.get("command"),
            kwargs.get("trigger"),
            kwargs.get("auto_generate_reports"),
        ))
        latest_data["date"] = "2026-08-15"
        return {
            "ok": True,
            "run_id": "data-cycle-small-001",
            "completed_at": "2026-08-16T10:01:00",
            "output": "已写入 6 条周期顶底小样本行情",
        }

    def fake_training(root, selected_db, config, progress=None):
        assert root == tmp_path.resolve()
        assert selected_db == db_path.resolve()
        assert latest_data["date"] == "2026-08-15"
        assert config["models"] == list(dashboard_server.CYCLE_MODEL_LABELS)
        assert config["cycles"] == list(dashboard_server.CYCLE_LABELS)
        assert config["asset_types"] == ["stock", "etf"]
        assert config["stock_sample_size"] == 0
        assert config["etf_sample_size"] == 0
        assert config["max_training_rows"] == dashboard_server.FULL_TRAINING_MAX_ROWS == 500_000
        assert config["max_validation_rows"] == dashboard_server.FULL_VALIDATION_MAX_ROWS == 200_000
        assert config["evaluation_only"] is False
        assert config["random_validation_cutoffs"] is False
        assert config["training_scope"] == "full"
        calls.append(("train", latest_data["date"]))
        result = {
            "ok": True,
            "training_run_id": "cycle_small_001",
            "completed_at": "2026-08-16T10:02:00",
            "data_start": "2026-08-08",
            "data_end": latest_data["date"],
            "symbol_count": 2,
            "history_rows": 6,
            "output_dir": "data/cycle_models/cycle_small_001",
            "cycles": [
                {
                    "cycle_key": "short",
                    "cycle_label": "短线小周期",
                    "models": [
                        {"model_key": "logistic_regression", "validation_rows": 3, "is_usable": True},
                        {"model_key": "random_forest", "validation_rows": 3, "is_usable": False},
                    ],
                },
                {
                    "cycle_key": "long",
                    "cycle_label": "长线大周期",
                    "models": [
                        {"model_key": "logistic_regression", "validation_rows": 2, "is_usable": False},
                    ],
                },
            ],
            "promotion": {
                "promoted_any": True,
                "decisions": [
                    {"cycle_key": "short", "status": "晋级上线"},
                    {"cycle_key": "long", "status": "保留现役：挑战者质量提升不足"},
                ],
            },
        }
        if progress:
            progress({
                "phase": "training",
                "message": "正在用 6 条小样本验证周期顶底流程",
                "percent": 55.0,
                "training_run_id": result["training_run_id"],
            })
            progress({
                "phase": "complete",
                "message": "周期顶底小样本验证完成",
                "percent": 100.0,
                "training_run_id": result["training_run_id"],
                "result": result,
            })
        return result

    monkeypatch.setattr(dashboard_server, "execute_data_update", fake_update)
    monkeypatch.setattr(dashboard_server, "run_cycle_training", fake_training)

    started = dashboard_server.start_cycle_data_revalidation(
        raw_config={
            "models": ["logistic_regression"],
            "cycles": ["short"],
            "asset_types": ["stock"],
            "stock_sample_size": 1,
            "etf_sample_size": 1,
            "max_training_rows": 1_000,
            "max_validation_rows": 250,
            "evaluation_only": True,
            "random_validation_cutoffs": True,
            "training_scope": "quick",
        },
        task_id="test-cycle-small-revalidation",
        root=tmp_path,
        db_path=db_path,
    )
    state = _wait_for_cycle_data_revalidation()

    assert started["ok"] is True
    assert calls == [
        ("update", "update_all_data", "manual_cycle_revalidation", False),
        ("train", "2026-08-15"),
    ]
    assert state["phase"] == "complete"
    assert state["data_update_run_id"] == "data-cycle-small-001"
    assert state["training_run_id"] == "cycle_small_001"
    assert state["result"]["data_through"] == "2026-08-15"
    assert state["result"]["validated_cycles"] == 2
    assert state["result"]["validation_rows"] == 5
    assert state["result"]["usable_models"] == 1
    assert state["result"]["conclusion"] == "1 个周期模型通过验证并更新"
    history = dashboard_server.task_history_payload(db_path=db_path)
    top_task = next(row for row in history["runs"] if row["task_id"] == "test-cycle-small-revalidation")
    assert top_task["status"] == "complete"


def test_cycle_data_revalidation_stops_when_data_update_fails(monkeypatch, tmp_path):
    db_path = tmp_path / "data" / "quant_data.sqlite"
    training_called = []

    monkeypatch.setattr(
        dashboard_server,
        "execute_data_update",
        lambda *_args, **_kwargs: {
            "ok": False,
            "run_id": "data-cycle-small-failed",
            "completed_at": "2026-08-16T10:11:00",
            "output": "周期顶底样例数据源暂时不可用",
        },
    )

    def must_not_train(*_args, **_kwargs):
        training_called.append(True)
        raise AssertionError("数据更新失败后不应启动周期顶底模型训练")

    monkeypatch.setattr(dashboard_server, "run_cycle_training", must_not_train)

    started = dashboard_server.start_cycle_data_revalidation(
        raw_config={"models": ["logistic_regression"], "cycles": ["short"]},
        task_id="test-cycle-failed-revalidation",
        root=tmp_path,
        db_path=db_path,
    )
    state = _wait_for_cycle_data_revalidation()

    assert started["ok"] is True
    assert training_called == []
    assert state["phase"] == "error"
    assert state["data_update_run_id"] == "data-cycle-small-failed"
    assert "周期顶底样例数据源暂时不可用" in state["error"]
    assert state["message"] == "增量数据检查未完成，未启动周期顶底模型训练与验证"


def test_recent_cycle_training_validation_keeps_model_fresh(tmp_path):
    model_dir = tmp_path / "data" / "cycle_models"
    model_dir.mkdir(parents=True)
    (model_dir / "active_manifest.json").write_text(
        json.dumps({"training_run_id": "cycle_old", "completed_at": "2026-06-30T10:00:00"}),
        encoding="utf-8",
    )
    db_path = tmp_path / "data" / "quant_data.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE cycle_training_runs (
                training_run_id TEXT PRIMARY KEY,
                created_at TEXT,
                completed_at TEXT,
                status TEXT
            )
        """)
        conn.execute(
            "INSERT INTO cycle_training_runs VALUES (?, ?, ?, ?)",
            ("cycle_recent", "2026-08-14T09:00:00", "2026-08-14T10:00:00", "complete"),
        )

    payload = dashboard_server.freshness_payload(
        now=dt.datetime(2026, 8, 16, 12, 0, 0),
        root=tmp_path,
    )
    model = next(row for row in payload["items"] if row["key"] == "cycle_model")

    assert model["status"] == "fresh"
    assert model["active_updated_at"] == "2026-06-30 10:00:00"
    assert model["last_validated_at"] == "2026-08-14 10:00:00"
    assert model["last_validation_source"] == "training_run"
    assert "最近一次训练/验证" in model["message"]


def test_dashboard_contains_cycle_data_update_and_revalidation_action():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    assert "/api/cycle/update-and-revalidate" in html
    assert "data-today-cycle-revalidate" in html
    assert "startCycleDataRevalidation" in html
    assert "cycleRevalidation" in html
    assert "cycleTrainingState.payload?.data_revalidation?.running" in html
    assert "data.task?.running || data.data_revalidation?.running" in html
