import datetime as dt
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd

from scripts import dashboard_server
from scripts import update_all_data
from src.incremental_update import (
    latest_complete_trade_date,
    plan_history_updates,
    snapshot_bucket,
)
from src.multi_timeframe_strategy import refresh_fundamental_cache
from src.quant_app import QuantApp
from src.symbols import is_beijing_stock


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _history_frame(day: dt.date, close: float = 10.0) -> pd.DataFrame:
    return pd.DataFrame(
        [{
            "trade_date": day.isoformat(),
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": 1000,
            "amount": 10000,
        }]
    )


def _minimal_quant_app(tmp_path, ak, *, target: dt.date, now: dt.datetime) -> QuantApp:
    """构造只含增量历史方法所需字段的 QuantApp，避免加载正式工程数据。"""
    app = QuantApp.__new__(QuantApp)
    app.root = tmp_path
    app.cache_dir = tmp_path / "data" / "cache"
    app.cache_dir.mkdir(parents=True, exist_ok=True)
    for folder in ["stock_hist", "etf_hist", "history_meta/stock", "history_meta/etf", "update_meta"]:
        (app.cache_dir / folder).mkdir(parents=True, exist_ok=True)
    app.data_cfg = {
        "history_start_date": "2019-01-01",
        "history_update_overlap_days": 15,
        "history_request_retries": 1,
        "history_retry_delay_seconds": 0,
        "history_retry_cooldown_minutes": 30,
        "calendar_retry_cooldown_minutes": 30,
        "data_update_workers": 2,
        "refresh_etf_history": True,
        "refresh_aux_data": False,
    }
    app.today = now.date()
    app.data_update_now = now
    app.data_update_target_date = target
    app.allow_remote_data_refresh = True
    app.force_data_refresh = False
    app.akshare_client = ak
    app._history_frame_cache = {}
    app._aux_data_memory_cache = None
    app.last_aux_update_summary = {}
    return app


def _write_complete_history(app: QuantApp, symbol: str, latest: dt.date, requested_start: dt.date) -> None:
    safe = symbol.replace(".", "_")
    _history_frame(latest).to_csv(
        app.cache_dir / "stock_hist" / f"{safe}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    _write_json(
        app.cache_dir / "history_meta" / "stock" / f"{symbol}.json",
        {
            "symbol": symbol,
            "requested_start": requested_start.isoformat(),
            "latest_available": latest.isoformat(),
            "last_checked_through": latest.isoformat(),
            "rows": 1,
            "last_error": "",
        },
    )


def test_latest_complete_trade_date_rolls_sunday_back_to_friday():
    now = dt.datetime(2026, 8, 16, 17, 0)  # 周日
    assert latest_complete_trade_date(now) == dt.date(2026, 8, 14)


def test_latest_complete_trade_date_uses_calendar_for_weekday_holiday():
    now = dt.datetime(2026, 10, 5, 17, 0)  # 周一，但按测试日历为休市
    dates = [dt.date(2026, 9, 30), dt.date(2026, 10, 9)]
    assert latest_complete_trade_date(now, dates) == dt.date(2026, 9, 30)


def test_holiday_snapshot_reuses_last_close_bucket():
    now = dt.datetime(2026, 10, 5, 10, 30)
    target = dt.date(2026, 9, 30)
    assert snapshot_bucket(now, target, is_trading_day=False) == "2026-09-30@close"


def test_trading_day_snapshot_uses_multiple_intraday_buckets():
    target = dt.date(2026, 8, 20)
    assert snapshot_bucket(dt.datetime(2026, 8, 20, 9, 40), target) == "2026-08-20@open"
    assert snapshot_bucket(dt.datetime(2026, 8, 20, 10, 35), target) == "2026-08-20@morning"
    assert snapshot_bucket(dt.datetime(2026, 8, 20, 11, 35), target) == "2026-08-20@midday"
    assert snapshot_bucket(dt.datetime(2026, 8, 20, 13, 35), target) == "2026-08-20@afternoon"
    assert snapshot_bucket(dt.datetime(2026, 8, 20, 14, 35), target) == "2026-08-20@late"
    assert snapshot_bucket(dt.datetime(2026, 8, 20, 15, 20), target) == "2026-08-20@close"


def test_trade_calendar_is_downloaded_once_then_reused_same_day(tmp_path):
    class CalendarAk:
        calls = 0

        def tool_trade_date_hist_sina(self):
            self.calls += 1
            return pd.DataFrame({"trade_date": ["2026-08-14"]})

    ak = CalendarAk()
    now = dt.datetime(2026, 8, 16, 17, 0)
    first = update_all_data.refresh_trade_calendar(ak, now, root=tmp_path)
    second = update_all_data.refresh_trade_calendar(ak, now, root=tmp_path)

    assert ak.calls == 1
    assert first[2]["status"] == "updated"
    assert second[2]["status"] == "skipped_current"
    assert second[0] == [dt.date(2026, 8, 14)]


def test_full_incremental_update_stops_when_no_calendar_can_be_confirmed(monkeypatch, tmp_path):
    class BrokenCalendarAk:
        def tool_trade_date_hist_sina(self):
            raise RuntimeError("calendar unavailable")

    app = SimpleNamespace(data_cfg={"calendar_retry_cooldown_minutes": 30, "snapshot_retry_cooldown_minutes": 30})
    forbidden = []

    monkeypatch.setattr(update_all_data, "ROOT", tmp_path)
    monkeypatch.setattr(update_all_data, "QuantApp", lambda: app)
    monkeypatch.setattr(
        update_all_data,
        "refresh_market_snapshots",
        lambda *_args, **_kwargs: forbidden.append("snapshot"),
    )
    monkeypatch.setattr(
        update_all_data,
        "run_incremental_history_and_aux",
        lambda *_args, **_kwargs: forbidden.append("history"),
    )
    monkeypatch.setattr(
        update_all_data,
        "sync_database",
        lambda *_args, **_kwargs: forbidden.append("database"),
    )

    result = update_all_data.run_incremental_data_update(
        BrokenCalendarAk(), now=dt.datetime(2026, 10, 5, 17, 0)
    )

    assert result["ok"] is False
    assert result["blocked_reason"] == "trade_calendar_unavailable"
    assert forbidden == []
    assert "避免制造虚假缺口" in result["errors"][0]
    saved = json.loads((tmp_path / "data" / "data_update_summary.json").read_text(encoding="utf-8"))
    assert saved["ok"] is False
    assert saved["target_trade_date"] == ""


def test_history_only_update_stops_before_planning_without_calendar(monkeypatch, tmp_path):
    class BrokenCalendarAk:
        def tool_trade_date_hist_sina(self):
            raise RuntimeError("calendar unavailable")

    fake_app = SimpleNamespace(
        root=tmp_path,
        data_cfg={"calendar_retry_cooldown_minutes": 30},
        _load_akshare=lambda: BrokenCalendarAk(),
    )
    forbidden = []
    monkeypatch.setattr(
        update_all_data,
        "_update_history_assets",
        lambda *_args, **_kwargs: forbidden.append("history"),
    )

    result = update_all_data.run_incremental_history_and_aux(
        include_aux=False,
        now=dt.datetime(2026, 10, 5, 17, 0),
        app=fake_app,
    )

    assert result["ok"] is False
    assert result["blocked_reason"] == "trade_calendar_unavailable"
    assert result["plans"]["stock"]["planned_requests"] == 0
    assert forbidden == []


def test_six_digit_list_code_matches_exchange_suffixed_cache(tmp_path):
    cache = tmp_path / "cache"
    target = dt.date(2026, 8, 14)
    requested = dt.date(2019, 1, 1)
    symbol = update_all_data._enabled_symbols(pd.DataFrame([{"code": "600000", "enabled": True}]))[0]
    assert symbol == "600000.SH"

    (cache / "stock_hist").mkdir(parents=True)
    _history_frame(target).to_csv(cache / "stock_hist" / "600000_SH.csv", index=False)
    _write_json(
        cache / "history_meta" / "stock" / "600000.SH.json",
        {
            "requested_start": requested.isoformat(),
            "latest_available": target.isoformat(),
            "last_checked_through": target.isoformat(),
            "rows": 1,
        },
    )

    plan = plan_history_updates(cache, "stock", [symbol], target, requested)
    assert plan["planned_requests"] == 0
    assert plan["skipped_current"] == 1


def test_beijing_symbols_are_excluded_from_stock_updates_but_not_etfs():
    assert is_beijing_stock("920045")
    assert is_beijing_stock("430047")
    assert is_beijing_stock("830799")
    assert is_beijing_stock("920045.BJ")
    assert not is_beijing_stock("600000")
    assert not is_beijing_stock("300750")

    frame = pd.DataFrame([
        {"code": "920045", "enabled": True},
        {"code": "600000", "enabled": True},
    ])
    assert update_all_data._enabled_symbols(frame, "stock") == ["600000.SH"]
    assert update_all_data._enabled_symbols(frame, "etf") == ["920045.SH", "600000.SH"]


def test_external_stock_universe_is_filtered_before_planning(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)
    app = _minimal_quant_app(tmp_path, None, target=target, now=now)
    result = update_all_data.run_incremental_history_and_aux(
        include_aux=False,
        target_trade_date=target,
        now=now,
        universes={"stock": ["920045.SH", "600000.SH"], "etf": []},
        app=app,
    )
    assert result["universes"]["stock"] == ["600000.SH"]
    assert all("920045" not in item for item in result["plans"]["stock"]["selected_symbols"])


def test_midday_new_listing_repairs_old_schema_error_without_network_request(tmp_path):
    target = dt.date(2026, 8, 17)
    now = dt.datetime(2026, 8, 18, 12, 32)

    class NoHistoryRequestAk:
        calls = 0

        def stock_zh_a_hist(self, **_kwargs):
            self.calls += 1
            raise AssertionError("new listing must not request history before its listing day")

    ak = NoHistoryRequestAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    (tmp_path / "lists").mkdir(parents=True)
    pd.DataFrame([
        {"code": "688826", "name": "N频准", "enabled": True},
    ]).to_csv(tmp_path / "lists" / "stocks.csv", index=False, encoding="utf-8-sig")
    _write_json(
        app.cache_dir / "history_meta" / "stock" / "688826.SH.json",
        {
            "asset_type": "stock",
            "symbol": "688826.SH",
            "last_attempted_at": "2026-08-18T12:20:00",
            "last_attempted_target": target.isoformat(),
            "last_result_rows": 0,
            "last_error": "stock_zh_a_daily: KeyError: 'date'",
        },
    )

    result = update_all_data.run_incremental_history_and_aux(
        include_aux=False,
        target_trade_date=target,
        now=now,
        universes={"stock": ["688826.SH"], "etf": []},
        app=app,
    )

    plan = result["plans"]["stock"]
    assert ak.calls == 0
    assert plan["planned_requests"] == 0
    assert plan["skipped_checked_no_history"] == 1
    assert plan["skipped_retry_cooldown"] == 0
    assert result["history"]["stock"]["failed"] == 0
    state = json.loads(
        (app.cache_dir / "history_meta" / "stock" / "688826.SH.json").read_text(
            encoding="utf-8"
        )
    )
    assert state["last_checked_through"] == target.isoformat()
    assert state["last_error"] == ""


def test_first_day_listing_history_source_lag_is_checked_without_failing_batch(tmp_path):
    target = dt.date(2026, 8, 18)
    now = dt.datetime(2026, 8, 18, 15, 40)

    class LaggingHistoryAk:
        def __init__(self):
            self.calls = []

        def stock_zh_a_hist(self, **_kwargs):
            self.calls.append("em")
            raise RuntimeError("history source has not published the first-day bar")

        def stock_zh_a_hist_tx(self, **_kwargs):
            self.calls.append("tx")
            raise IndexError("positional indexers are out-of-bounds")

        def stock_zh_a_daily(self, **_kwargs):
            self.calls.append("daily")
            raise KeyError("date")

    ak = LaggingHistoryAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    (tmp_path / "lists").mkdir(parents=True)
    pd.DataFrame([{"code": "688826", "name": "N频准", "enabled": True}]).to_csv(
        tmp_path / "lists" / "stocks.csv", index=False, encoding="utf-8-sig"
    )

    result = update_all_data.run_incremental_history_and_aux(
        include_aux=False,
        target_trade_date=target,
        now=now,
        universes={"stock": ["688826.SH"], "etf": []},
        app=app,
    )

    assert ak.calls == []
    assert result["plans"]["stock"]["planned_requests"] == 0
    assert result["plans"]["stock"]["skipped_checked_no_history"] == 1
    assert result["history"]["stock"]["failed"] == 0
    assert result["history"]["stock"]["checked_no_history"] == 0
    state = json.loads(
        (app.cache_dir / "history_meta" / "stock" / "688826.SH.json").read_text(
            encoding="utf-8"
        )
    )
    assert state["last_checked_through"] == target.isoformat()
    assert state["last_error"] == ""


def test_etf_history_uses_qfq_tencent_fallback_after_eastmoney_failure(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class FallbackAk:
        def __init__(self):
            self.calls = []

        def fund_etf_hist_em(self, **kwargs):
            self.calls.append(("em", kwargs))
            raise RuntimeError("push2his connection failed")

        def stock_zh_a_hist_tx(self, **kwargs):
            self.calls.append(("tx", kwargs))
            return _history_frame(target, close=2.5)

    ak = FallbackAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    history = app._get_etf_hist("510050.SH")
    assert not history.empty
    assert [name for name, _ in ak.calls] == ["em", "tx"]
    assert ak.calls[-1][1]["symbol"] == "sh510050"
    assert ak.calls[-1][1]["adjust"] == "qfq"
    meta = app._read_history_coverage("etf", "510050.SH")
    assert meta["source"] == "AkShare.stock_zh_a_hist_tx"


def test_one_hundred_symbols_only_request_two_lagging_histories(tmp_path):
    target = dt.date(2026, 8, 14)
    previous = dt.date(2026, 8, 13)
    start = dt.date(2019, 1, 1)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class TinyHistoryAk:
        def __init__(self):
            self.calls = []

        def stock_zh_a_hist(self, **kwargs):
            self.calls.append(kwargs["symbol"])
            return pd.DataFrame(
                [{
                    "日期": target.isoformat(),
                    "开盘": 10.0,
                    "最高": 10.2,
                    "最低": 9.8,
                    "收盘": 10.1,
                    "成交量": 1000,
                    "成交额": 10000,
                }]
            )

    ak = TinyHistoryAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    symbols = [f"{600000 + index:06d}.SH" for index in range(100)]
    for index, symbol in enumerate(symbols):
        _write_complete_history(app, symbol, previous if index >= 98 else target, start)

    result = update_all_data.run_incremental_history_and_aux(
        include_aux=False,
        target_trade_date=target,
        now=now,
        universes={"stock": symbols, "etf": []},
        app=app,
    )

    assert result["plans"]["stock"]["total"] == 100
    assert result["plans"]["stock"]["planned_requests"] == 2
    assert result["plans"]["stock"]["skipped_current"] == 98
    assert sorted(ak.calls) == ["600098", "600099"]
    assert result["history"]["stock"]["processed"] == 2
    assert result["history"]["stock"]["updated"] == 2


def test_new_symbol_is_initial_backfill_but_existing_current_symbol_is_not(tmp_path):
    cache = tmp_path / "cache"
    target = dt.date(2026, 8, 14)
    start = dt.date(2019, 1, 1)
    (cache / "stock_hist").mkdir(parents=True)
    _history_frame(target).to_csv(cache / "stock_hist" / "600000_SH.csv", index=False)
    _write_json(
        cache / "history_meta" / "stock" / "600000.SH.json",
        {"requested_start": start.isoformat(), "latest_available": target.isoformat(), "rows": 1},
    )

    plan = plan_history_updates(
        cache,
        "stock",
        ["600000.SH", "600001.SH"],
        target,
        start,
    )
    assert plan["selected_symbols"] == ["600001.SH"]
    assert plan["initial_backfill"] == 1
    assert plan["skipped_current"] == 1


def test_empty_history_response_is_not_requested_twice_for_same_target(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class EmptyHistoryAk:
        def __init__(self):
            self.calls = 0

        def stock_zh_a_hist(self, **_kwargs):
            self.calls += 1
            return pd.DataFrame()

    ak = EmptyHistoryAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    kwargs = {
        "include_aux": False,
        "target_trade_date": target,
        "now": now,
        "universes": {"stock": ["600001.SH"], "etf": []},
        "app": app,
    }
    first = update_all_data.run_incremental_history_and_aux(**kwargs)
    second = update_all_data.run_incremental_history_and_aux(**kwargs)

    assert ak.calls == 1
    assert first["history"]["stock"]["checked_no_history"] == 1
    assert second["plans"]["stock"]["skipped_checked_no_history"] == 1
    assert second["plans"]["stock"]["planned_requests"] == 0


def test_legacy_history_overclaim_is_retried_on_next_day(tmp_path):
    cache = tmp_path / "cache"
    target = dt.date(2026, 8, 19)
    start = dt.date(2019, 1, 1)
    (cache / "stock_hist").mkdir(parents=True)
    _history_frame(dt.date(2026, 8, 18)).to_csv(
        cache / "stock_hist" / "600001_SH.csv", index=False
    )
    _write_json(
        cache / "history_meta" / "stock" / "600001.SH.json",
        {
            "requested_start": start.isoformat(),
            "latest_available": "2026-08-18",
            "last_checked_through": target.isoformat(),
            "last_attempted_target": target.isoformat(),
            "last_attempted_at": "2026-08-19T15:40:00",
            "last_result_rows": 12,
            "rows": 100,
            "last_error": "",
        },
    )

    plan = plan_history_updates(
        cache,
        "stock",
        ["600001.SH"],
        target,
        start,
        now=dt.datetime(2026, 8, 20, 12, 0),
    )

    assert plan["planned_requests"] == 1
    assert plan["incremental"] == 1
    assert plan["details"][0]["legacy_overclaim"] is True


def test_lagging_history_source_continues_to_fallback_source(tmp_path):
    target = dt.date(2026, 8, 19)
    now = dt.datetime(2026, 8, 20, 12, 0)

    class MixedHistoryAk:
        def __init__(self):
            self.calls = []

        def stock_zh_a_hist(self, **_kwargs):
            self.calls.append("em")
            return _history_frame(dt.date(2026, 8, 18), close=10.0)

        def stock_zh_a_hist_tx(self, **_kwargs):
            self.calls.append("tx")
            return _history_frame(target, close=10.5)

    ak = MixedHistoryAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    history = app._get_stock_hist("600001.SH")
    meta = app._read_history_coverage("stock", "600001.SH")

    assert ak.calls == ["em", "tx"]
    assert pd.Timestamp(history["trade_date"].max()).date() == target
    assert meta["latest_available"] == target.isoformat()
    assert meta["last_checked_through"] == target.isoformat()


def test_all_lagging_history_sources_are_warning_not_failure(tmp_path):
    target = dt.date(2026, 8, 19)
    previous = dt.date(2026, 8, 18)
    start = dt.date(2019, 1, 1)
    now = dt.datetime(2026, 8, 20, 16, 0)

    class LaggingHistoryAk:
        def stock_zh_a_hist(self, **_kwargs):
            return _history_frame(previous)

    app = _minimal_quant_app(tmp_path, LaggingHistoryAk(), target=target, now=now)
    _write_complete_history(app, "600001.SH", previous, start)
    plan = plan_history_updates(app.cache_dir, "stock", ["600001.SH"], target, start, now=now)
    result = update_all_data._update_history_assets(
        app, {"stock": plan, "etf": {"selected_symbols": []}}
    )

    assert result["stock"]["source_lag"] == 1
    assert result["stock"]["failed"] == 0
    assert result["stock"]["incomplete"] == 0


def test_failed_initial_backfill_enters_cooldown(tmp_path):
    cache = tmp_path / "cache"
    target = dt.date(2026, 8, 14)
    start = dt.date(2019, 1, 1)
    now = dt.datetime(2026, 8, 16, 17, 0)
    _write_json(
        cache / "history_meta" / "stock" / "600001.SH.json",
        {
            "last_attempted_target": target.isoformat(),
            "last_attempted_at": now.isoformat(timespec="seconds"),
            "last_error": "network unavailable",
        },
    )

    plan = plan_history_updates(
        cache,
        "stock",
        ["600001.SH"],
        target,
        start,
        now=now + dt.timedelta(minutes=5),
        retry_cooldown_minutes=30,
    )
    assert plan["planned_requests"] == 0
    assert plan["skipped_retry_cooldown"] == 1


def test_none_history_response_does_not_mark_target_checked(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class NoneHistoryAk:
        def stock_zh_a_hist(self, **_kwargs):
            return None

    app = _minimal_quant_app(tmp_path, NoneHistoryAk(), target=target, now=now)
    app._get_stock_hist("600001.SH")
    meta = app._read_history_coverage("stock", "600001.SH")

    assert meta.get("last_checked_through") in {None, ""}
    assert "invalid response type NoneType" in meta["last_error"]


def test_corrupt_history_schema_does_not_mark_target_checked(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class CorruptHistoryAk:
        def stock_zh_a_hist(self, **_kwargs):
            return pd.DataFrame([{"unexpected": 1}])

    app = _minimal_quant_app(tmp_path, CorruptHistoryAk(), target=target, now=now)
    app._get_stock_hist("600001.SH")
    meta = app._read_history_coverage("stock", "600001.SH")

    assert meta.get("last_checked_through") in {None, ""}
    assert "schema cannot be standardized" in meta["last_error"]


def test_recent_history_without_start_proof_remains_incomplete_after_empty_response(tmp_path):
    target = dt.date(2026, 8, 14)
    previous = dt.date(2026, 8, 13)
    start = dt.date(2019, 1, 1)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class EmptyHistoryAk:
        def stock_zh_a_hist(self, **_kwargs):
            return pd.DataFrame()

    app = _minimal_quant_app(tmp_path, EmptyHistoryAk(), target=target, now=now)
    _history_frame(previous).to_csv(app.cache_dir / "stock_hist" / "600001_SH.csv", index=False)
    plan = plan_history_updates(app.cache_dir, "stock", ["600001.SH"], target, start, now=now)
    result = update_all_data._update_history_assets(app, {"stock": plan, "etf": {"selected_symbols": []}})

    assert plan["initial_backfill"] == 1
    assert result["stock"]["incomplete"] == 1
    assert result["stock"]["ready_after"] == 0


def test_checked_recent_history_without_start_proof_is_not_treated_as_ready(tmp_path):
    cache = tmp_path / "cache"
    target = dt.date(2026, 8, 14)
    start = dt.date(2019, 1, 1)
    (cache / "stock_hist").mkdir(parents=True)
    _history_frame(dt.date(2026, 8, 13)).to_csv(cache / "stock_hist" / "600001_SH.csv", index=False)
    _write_json(
        cache / "history_meta" / "stock" / "600001.SH.json",
        {
            "latest_available": "2026-08-13",
            "last_checked_through": target.isoformat(),
            "rows": 1,
        },
    )

    plan = plan_history_updates(cache, "stock", ["600001.SH"], target, start)
    assert plan["planned_requests"] == 0
    assert plan["skipped_checked_incomplete"] == 1


def test_auxiliary_failures_are_cooled_down_instead_of_retried(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class BrokenAuxAk:
        def __init__(self):
            self.calls = 0

        def _fail(self):
            self.calls += 1
            raise RuntimeError("aux unavailable")

        def stock_lhb_detail_em(self, **_kwargs):
            return self._fail()

        def stock_margin_detail_sse(self, **_kwargs):
            return self._fail()

        def stock_notice_report(self, **_kwargs):
            return self._fail()

        def stock_hsgt_hist_em(self, **_kwargs):
            return self._fail()

    ak = BrokenAuxAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    app.data_cfg.update({"refresh_aux_data": True, "aux_retry_cooldown_minutes": 30})

    app.refresh_aux_data_incrementally(target)
    first_summary = dict(app.last_aux_update_summary)
    app.refresh_aux_data_incrementally(target)
    second_summary = dict(app.last_aux_update_summary)

    assert ak.calls == 4
    assert first_summary["failed"] == 4
    assert second_summary["retry_cooldown"] == 4
    assert second_summary["planned"] == 0


def test_empty_margin_response_schema_error_is_treated_as_checked_no_rows(tmp_path):
    target = dt.date(2026, 8, 17)
    now = dt.datetime(2026, 8, 17, 16, 0)

    class EmptyMarginAk:
        def stock_lhb_detail_em(self, **_kwargs):
            return pd.DataFrame()

        def stock_margin_detail_sse(self, **_kwargs):
            raise ValueError("Length mismatch: Expected axis has 0 elements, new values have 13 elements")

        def stock_notice_report(self, **_kwargs):
            return pd.DataFrame()

        def stock_hsgt_hist_em(self, **_kwargs):
            return pd.DataFrame()

    app = _minimal_quant_app(tmp_path, EmptyMarginAk(), target=target, now=now)
    app.data_cfg.update({"refresh_aux_data": True, "aux_retry_cooldown_minutes": 30})

    app.refresh_aux_data_incrementally(target)

    summary = app.last_aux_update_summary
    assert summary["failed"] == 0
    assert summary["components"]["margin"]["status"] == "checked_no_rows"
    assert summary["components"]["margin"]["error"] == ""
    state = json.loads((app.cache_dir / "update_meta" / "auxiliary.json").read_text(encoding="utf-8"))
    assert state["components"]["margin"]["last_checked_through"] == "2026-08-17"
    assert state["components"]["margin"]["last_error"] == ""


def test_optional_auxiliary_failure_warns_without_blocking_core_update(monkeypatch, tmp_path):
    target = dt.date(2026, 8, 17)
    fake_app = SimpleNamespace(
        data_cfg={"calendar_retry_cooldown_minutes": 30, "snapshot_retry_cooldown_minutes": 30},
    )
    monkeypatch.setattr(update_all_data, "ROOT", tmp_path)
    monkeypatch.setattr(update_all_data, "QuantApp", lambda: fake_app)
    monkeypatch.setattr(
        update_all_data,
        "refresh_trade_calendar",
        lambda *_args, **_kwargs: ([target], target, {"status": "updated", "error": ""}),
    )
    monkeypatch.setattr(
        update_all_data,
        "refresh_market_snapshots",
        lambda *_args, **_kwargs: (
            pd.DataFrame(),
            pd.DataFrame(),
            {
                "stock": {"ok": True, "refreshed": False},
                "etf": {"ok": True, "refreshed": False},
            },
        ),
    )
    monkeypatch.setattr(
        update_all_data,
        "run_incremental_history_and_aux",
        lambda **_kwargs: {
            "history": {
                "stock": {"failed": 0, "incomplete": 0, "changed_symbols": []},
                "etf": {"failed": 0, "incomplete": 0, "changed_symbols": []},
            },
            "plans": {
                "stock": {"skipped_retry_cooldown": 0, "skipped_checked_incomplete": 0},
                "etf": {"skipped_retry_cooldown": 0, "skipped_checked_incomplete": 0},
            },
            "incremental_summary": {},
            "auxiliary": {"failed": 1, "retry_cooldown": 0, "components": {}},
            "fundamentals": {"errors": [], "retry_cooldown_count": 0},
        },
    )
    monkeypatch.setattr(update_all_data, "sync_database", lambda *_args, **_kwargs: {})

    result = update_all_data.run_incremental_data_update(
        object(), now=dt.datetime(2026, 8, 17, 16, 35)
    )

    assert result["ok"] is True
    assert result["errors"] == []
    assert result["warnings"] == ["辅助数据更新失败 1 项，已沿用本地缓存继续执行"]
    saved = json.loads((tmp_path / "data" / "data_update_summary.json").read_text(encoding="utf-8"))
    assert saved["ok"] is True
    assert saved["warnings"] == result["warnings"]


def test_closed_fundamental_period_with_cache_is_not_downloaded_again(tmp_path):
    target_dir = tmp_path / "data" / "cache" / "fundamentals"
    target_dir.mkdir(parents=True)
    pd.DataFrame([{"股票代码": "600000"}]).to_csv(
        target_dir / "stock_yjbb_20260331.csv", index=False
    )

    class ForbiddenAk:
        def __init__(self):
            self.calls = 0

        def stock_yjbb_em(self, **_kwargs):
            self.calls += 1
            raise AssertionError("closed reporting period must not be downloaded")

    ak = ForbiddenAk()
    result = refresh_fundamental_cache(
        ak,
        tmp_path,
        as_of=dt.date(2026, 6, 1),
        periods=1,
        now=dt.datetime(2026, 6, 1, 12, 0),
    )

    assert ak.calls == 0
    assert result["planned"] == 0
    assert result["skipped"][0]["reason"] == "closed_period_cached"


def test_same_snapshot_bucket_does_not_call_market_or_rewrite_lists(tmp_path):
    now = dt.datetime(2026, 8, 16, 10, 0)  # 周日
    target = dt.date(2026, 8, 14)
    bucket = "2026-08-14@close"
    stock_cache = tmp_path / "data" / "cache" / "spot" / "stock_zh_a_spot_em.csv"
    etf_cache = tmp_path / "data" / "cache" / "spot" / "fund_etf_spot_em.csv"
    stock_list = tmp_path / "lists" / "stocks.csv"
    etf_list = tmp_path / "lists" / "etfs.csv"
    for path, frame in [
        (stock_cache, pd.DataFrame([{"代码": "600000"}])),
        (etf_cache, pd.DataFrame([{"代码": "510300"}])),
        (stock_list, pd.DataFrame([{"code": "600000", "enabled": True}])),
        (etf_list, pd.DataFrame([{"code": "510300", "enabled": True}])),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    state_path = tmp_path / "data" / "cache" / "update_meta" / "snapshots.json"
    _write_json(
        state_path,
        {
            "components": {
                "stock": {"last_success_bucket": bucket},
                "etf": {"last_success_bucket": bucket},
            }
        },
    )
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (stock_list, etf_list)}

    class ForbiddenMarketAk:
        def __getattr__(self, name):
            raise AssertionError(f"same bucket must not call {name}")

    _, _, results = update_all_data.refresh_market_snapshots(
        ForbiddenMarketAk(),
        now,
        target,
        root=tmp_path,
        is_trading_day=False,
    )

    assert {item["status"] for item in results.values()} == {"skipped_current_bucket"}
    for path in (stock_list, etf_list):
        assert (path.read_bytes(), path.stat().st_mtime_ns) == before[path]


def test_history_database_sync_reads_only_changed_symbol(tmp_path, monkeypatch):
    folder = tmp_path / "stock_hist"
    folder.mkdir()
    first = folder / "600000_SH.csv"
    second = folder / "600001_SH.csv"
    _history_frame(dt.date(2026, 8, 13), 10.0).to_csv(first, index=False)
    _history_frame(dt.date(2026, 8, 13), 20.0).to_csv(second, index=False)
    db_path = tmp_path / "quant.sqlite"

    with sqlite3.connect(db_path) as conn:
        update_all_data.sync_history_table(
            conn,
            "stock_hist",
            folder,
            active_symbols=["600000.SH", "600001.SH"],
        )

    touched = []
    original = update_all_data.history_file_to_frame

    def recording_reader(path):
        touched.append(path.name)
        return original(path)

    monkeypatch.setattr(update_all_data, "history_file_to_frame", recording_reader)
    _history_frame(dt.date(2026, 8, 14), 21.0).to_csv(second, index=False)
    with sqlite3.connect(db_path) as conn:
        total = update_all_data.sync_history_table(
            conn,
            "stock_hist",
            folder,
            changed_symbols=["600001.SH"],
            active_symbols=["600000.SH", "600001.SH"],
        )

    assert total == 2
    assert touched
    assert set(touched) == {"600001_SH.csv"}


def test_empty_cache_does_not_clear_existing_database_table(tmp_path):
    db_path = tmp_path / "quant.sqlite"
    with sqlite3.connect(db_path) as conn:
        pd.DataFrame([{"code": "600000"}, {"code": "600001"}]).to_sql(
            "stock_list", conn, index=False, if_exists="replace"
        )
        count = update_all_data._sync_cached_table(
            conn,
            "stock_list",
            tmp_path / "missing.csv",
            refresh=True,
        )
        rows = conn.execute("SELECT code FROM stock_list ORDER BY code").fetchall()

    assert count == 2
    assert rows == [("600000",), ("600001",)]


def test_reports_and_multi_timeframe_history_are_local_read_only(tmp_path):
    target = dt.date(2026, 8, 14)
    now = dt.datetime(2026, 8, 16, 17, 0)

    class ForbiddenAk:
        def __init__(self):
            self.calls = 0

        def __getattr__(self, name):
            self.calls += 1
            raise AssertionError(f"report must not call {name}")

    ak = ForbiddenAk()
    app = _minimal_quant_app(tmp_path, ak, target=target, now=now)
    app.allow_remote_data_refresh = False
    _history_frame(target).to_csv(app.cache_dir / "stock_hist" / "600000_SH.csv", index=False)

    stock = app._get_stock_hist("600000.SH")
    missing_etf = app._multi_timeframe_cached_history("etf", "510300.SH")

    assert len(stock) == 1
    assert missing_etf.empty
    assert ak.calls == 0


def test_dashboard_quote_freshness_uses_confirmed_holiday_calendar(tmp_path):
    calendar = tmp_path / "data" / "cache" / "calendar" / "trade_dates.csv"
    calendar.parent.mkdir(parents=True)
    pd.DataFrame({"trade_date": ["2026-08-14", "2026-08-18"]}).to_csv(calendar, index=False)
    _write_json(
        tmp_path / "data" / "cache" / "update_meta" / "trade_calendar.json",
        {"last_checked_through": "2026-08-17"},
    )

    expected = dashboard_server._expected_quote_date(
        dt.datetime(2026, 8, 17, 12, 0),  # 周一但测试日历中休市
        tmp_path,
    )
    assert expected == dt.date(2026, 8, 14)


def test_dashboard_does_not_trust_stale_calendar_to_hide_new_quote_day(tmp_path):
    calendar = tmp_path / "data" / "cache" / "calendar" / "trade_dates.csv"
    calendar.parent.mkdir(parents=True)
    pd.DataFrame({"trade_date": ["2026-08-14"]}).to_csv(calendar, index=False)
    _write_json(
        tmp_path / "data" / "cache" / "update_meta" / "trade_calendar.json",
        {"last_checked_through": "2026-08-14"},
    )

    expected = dashboard_server._expected_quote_date(
        dt.datetime(2026, 8, 17, 12, 0),
        tmp_path,
    )
    assert expected == dt.date(2026, 8, 17)
