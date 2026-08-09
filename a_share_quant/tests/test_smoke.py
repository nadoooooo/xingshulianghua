import datetime as dt
import hashlib
import json
import os
import sqlite3
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts import dashboard_server
from scripts.migrate_platform_brand import migrate_platform_brand
from scripts.update_universe_lists import preserve_manual_rows, update_stocks
from src.backtest_engine import (
    DEFAULT_BACKTEST_CONFIG,
    backtest_analysis_payload,
    backtest_dashboard_payload,
    evaluate_recommendation,
    update_backtest_results,
)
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
from src.portfolio_engine import (
    build_executable_portfolio,
    delete_portfolio_holding,
    list_portfolio_holdings,
    upsert_portfolio_holding,
)
from src.portfolio_validation import (
    ensure_portfolio_validation_schema,
    portfolio_validation_payload,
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


def test_machine_learning_algorithms_are_registered_and_rule_algorithms_are_upgraded():
    catalog = QuantApp().recommendation_algorithm_catalog()
    profiles = {row["key"]: row["parameters"] for row in catalog["algorithms"]}
    assert {"ml_random_forest", "ml_extra_trees"}.issubset(profiles)
    assert {
        "momentum", "reversal", "defensive", "ml_online_sgd", "ml_lightgbm",
        "ml_catboost", "ml_robust_hist_gradient_boosting", "ml_voting_ensemble",
        "ml_ensemble", "ml_gradient_boosting", "ml_xgboost",
    }.isdisjoint(profiles)
    assert profiles["balanced"]["ml_enabled"] is True
    assert profiles["balanced"]["version"] == "3.3"
    assert profiles["ml_random_forest"]["ml_required"] is True
    assert profiles["ml_extra_trees"]["ml_required"] is True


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
        for key in ["extra_trees", "xgboost", "gradient_boosting", "random_forest"]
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
    for key in ["ml_random_forest", "ml_extra_trees"]:
        assert rows[key]["available_periods"] == ["weekly"]
    for key in ["ml_ensemble", "ml_gradient_boosting", "ml_xgboost"]:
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
        "models": ["random_forest", "gradient_boosting"],
        "periods": ["daily", "monthly"],
        "validation_folds": 2,
        "max_training_rows": 10000,
    })
    assert config["models"] == ["random_forest", "gradient_boosting"]
    assert config["periods"] == ["daily", "monthly"]


def test_ml_status_only_exposes_configured_models_and_periods(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True)
    (config_dir / "strategy.yaml").write_text(
        "machine_learning:\n"
        "  models: [random_forest, extra_trees]\n"
        "  periods: [weekly]\n",
        encoding="utf-8",
    )
    payload = ml_status_payload(tmp_path)
    assert [row["key"] for row in payload["model_catalog"]] == ["random_forest", "extra_trees"]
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


def test_dashboard_contains_machine_learning_training_and_comparison_controls():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "mlTrainingPanel", "mlModels", "mlPeriods", "mlValidationFolds",
        "mlMaxTrainingRows", "mlTrainBtn", "mlProgressFill", "mlRankingTable", "mlRunsTable",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/ml/status" in html
    assert "'/api/ml/train'" in html
    assert "ML预期收益" in html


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

    class FakeApp:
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
    assert events[0]["action"] == "begin"
    assert events[-1]["action"] == "complete"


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


def test_freshness_flags_stale_quotes_reports_and_models(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True)
    (config_dir / "strategy.yaml").write_text(
        "machine_learning:\n"
        "  models: [random_forest]\n"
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
        "taskHistoryDeleteBtn", "taskHistoryPager",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/task-history/event" in html
    assert "/api/task-history/delete" in html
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

    assert len(out) == 3
    assert (tmp_path / "lists" / "stocks.csv").exists()
    assert set(out["name"]) == {"测试A", "测试B", "测试C"}


def test_current_pool_uses_full_csv_lists_without_legacy_inline_seeds():
    app = QuantApp()
    assert app.data_cfg["stock_pool_file"] == "lists/stocks.csv"
    assert app.data_cfg["etf_pool_file"] == "lists/etfs.csv"
    assert "stock_seed_universe" not in app.data_cfg
    assert "etf_universe" not in app.data_cfg
    assert len(app._stock_list_universe()) >= 1000
    assert len(app._etf_universe()) >= 100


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


def test_dashboard_contains_historical_random_cutoff_experiment_controls():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "historicalRounds",
        "historicalTrainingDays",
        "historicalStockSample",
        "historicalEtfSample",
        "historicalAlgorithms",
        "historicalRunBtn",
        "historicalProgressFill",
        "historicalRankingTable",
        "historicalPairwiseTable",
        "historicalRunsTable",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/historical-experiments/run" in html
    assert "/api/historical-experiments/status" in html
    assert "截点之后的数据在预测阶段不可见" in html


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
        "一键更新全部数据", "更新历史缓存", "生成日报", "生成周报", "生成月报",
        "一键更新回测结果", "机器学习训练", "周期顶底训练", "历史随机截点盲测",
    ]:
        assert label in html
    assert "appendSystemLog('完成'" in html
    assert "appendSystemLog('失败'" in html


def test_dashboard_multiple_selects_use_dropdown_chips_with_remove_buttons():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for element_id in [
        "mlModels", "mlPeriods", "historicalAlgorithms",
        "cycleModels", "cycleCycles", "cycleAssets",
    ]:
        assert f'id="{element_id}"' in html
    assert "function initMultiSelect(" in html
    assert "function refreshMultiSelect(" in html
    assert "multi-select-menu" in html
    assert "multi-select-chip" in html
    assert "multi-select-remove" in html
    assert "remove.textContent = '×'" in html
    assert "select.dispatchEvent(new Event('change', { bubbles: true }))" in html


def test_backtest_dashboard_has_linked_filters_visuals_and_server_pager():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")

    for element_id in [
        "backtestPeriodFilter",
        "backtestAlgorithmFilter",
        "backtestScopeFilter",
        "backtestAssetFilter",
        "backtestSymbolFilter",
        "backtestOutcomeFilter",
        "backtestAlgorithmReturnChart",
        "backtestAlgorithmWinChart",
        "backtestPeriodReturnChart",
        "backtestAssetReturnChart",
        "backtestTrendChart",
        "backtestDistributionChart",
        "backtestOutcomeChart",
        "backtestDetailPager",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/backtest-analysis?" in html
    assert "data-backtest-page" in html
    assert "图表、排名和明细均按当前条件联动" in html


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
    signals = [
        SignalRow(
            symbol="600001.SH",
            name="趋势股",
            asset_type="stock",
            strategy_name="daily_trigger",
            signal_type="buy_watch",
            score=80,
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

    parsed["strategy"]["recommendation_algorithms"]["definitions"]["ml_extra_trees"]["ml_model_key"] = "unknown_active_model"
    try:
        dashboard_server.validate_config_values(parsed)
    except ValueError as exc:
        assert "ml_extra_trees.ml_model_key不受支持" in str(exc)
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


def test_dashboard_exposes_delete_buttons_for_reports_and_records():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for marker in [
        "algorithmRunsDeleteAllBtn",
        "/api/algorithm-runs/delete",
        "historicalDeleteAllBtn",
        "/api/historical-experiments/delete",
        "mlDeleteAllBtn",
        "/api/ml-training/delete",
        "cycleDeleteAllBtn",
        "/api/cycle-training/delete",
        "mdDeleteBtn",
        "mdDeleteCategoryBtn",
        "/api/md/delete",
        "/api/md/delete-all",
        "data-md-delete",
    ]:
        assert marker in html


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


def test_executable_portfolio_frontend_has_no_trade_holdings_and_arbitration_views():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "executablePortfolioPanel", "portfolioDecision", "portfolioSelectedTable",
        "portfolioSignalsTable", "holdingForm", "holdingActionsTable",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/executable-portfolio" in html
    assert "/api/portfolio-holdings/save" in html
    assert "不交易" in html
    assert "日报定执行点" in html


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

    payload = portfolio_validation_payload(root, db_path, "balanced", "all")

    assert payload["assessment"]["stage"] == "preliminary"
    assert payload["assessment"]["eligible"] is True
    assert payload["summary"]["completed_count"] == 100
    assert payload["summary"]["ci95_low_pct"] is not None
    assert payload["summary"]["ci95_high_pct"] is not None
    assert payload["summary"]["median_return_pct"] is not None
    assert payload["summary"]["worst_10pct_return_pct"] == -5.0
    assert payload["summary"]["max_consecutive_losses"] >= 10
    assert len(payload["comparison"]) == 5
    assert payload["equity_curve"]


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
    assert "沪深300" in html
    assert "中证500" in html
    assert "中证1000" in html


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


def test_model_governance_frontend_and_combination_optimizer_are_visible():
    html = (dashboard_server.ROOT / "web" / "dashboard.html").read_text(encoding="utf-8")
    for element_id in [
        "modelGovernancePanel", "modelGovernanceCapabilities", "modelGovernanceComparison",
        "modelGovernanceCalibration", "modelGovernanceEvaluateBtn",
    ]:
        assert f'id="{element_id}"' in html
    assert "/api/model-governance" in html
    assert "横截面排序" in html
    assert "Meta-label" in html
    assert "不确定性自动拒绝" in html
    assert "组合优化" in html
