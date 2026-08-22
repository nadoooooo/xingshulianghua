import sqlite3

from src.email_notifications import (
    build_email_content,
    email_config_status,
    save_email_config,
    send_email_notification,
)


def _root(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_text("email_notifications: {}\n", encoding="utf-8")
    return tmp_path


def test_email_credentials_are_saved_locally_and_not_returned(tmp_path):
    root = _root(tmp_path)
    result = save_email_config(root, {
        "enabled": True,
        "smtp_host": "smtp.qq.com",
        "smtp_port": 465,
        "security": "ssl",
        "username": "sender@example.com",
        "recipients": ["receiver@example.com"],
        "password": "secret-authorization-code",
    })
    assert result["password_configured"] is True
    assert "password" not in result
    assert "secret-authorization-code" not in str(result)
    status = email_config_status(root)
    assert status["username"] == "sender@example.com"
    assert "password" not in status


def test_email_content_reads_executable_plan(tmp_path):
    root = _root(tmp_path)
    db = tmp_path / "data.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE executable_portfolio_items (
            decision_id TEXT, symbol TEXT, name TEXT, asset_type TEXT, industry TEXT,
            decision_type TEXT, target_weight_pct REAL, entry_price REAL,
            stop_loss REAL, predicted_sell_price REAL, reason TEXT
        )""")
        conn.execute(
            "INSERT INTO executable_portfolio_items VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("decision-1", "600000.SH", "浦发银行", "stock", "银行", "买入", 50, 10, 9.4, 11.2, "三周期一致"),
        )
    content = build_email_content(
        root,
        db,
        session="noon",
        generated_reports=[{"algorithm_label": "单吊", "period_label": "日报", "scope_label": "全部", "path": "data/reports/daily/test.md"}],
        portfolio_refresh={"decisions": [{"decision_id": "decision-1", "algorithm_label": "单吊", "conclusion": "执行组合", "selected_count": 1}]},
    )
    assert "600000.SH" in content["plain"]
    assert "浦发银行（600000.SH）" in content["plain"]
    assert "<th>股票名称</th><th>代码</th>" in content["html"]
    assert "<td>浦发银行</td><td>600000.SH</td>" in content["html"]
    assert "三周期一致" in content["html"]


def test_email_content_separates_algorithm_decisions_and_lists_stock_names(tmp_path):
    root = _root(tmp_path)
    db = tmp_path / "data.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE executable_portfolio_items (
            decision_id TEXT, symbol TEXT, name TEXT, asset_type TEXT, industry TEXT,
            decision_type TEXT, target_weight_pct REAL, entry_price REAL,
            stop_loss REAL, predicted_sell_price REAL, reason TEXT
        )""")
        conn.executemany(
            "INSERT INTO executable_portfolio_items VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("balanced-1", "600000.SH", "浦发银行", "stock", "银行", "selected", 50, 10, 9.4, 11.2, "综合评分通过"),
                ("balanced-1", "000001.SZ", "平安银行", "stock", "银行", "selected", 50, 12, 11.2, 13.5, "综合评分通过"),
                ("cycle-1", "601127.SH", "赛力斯", "stock", "汽车", "selected", 100, 120, 112, 138, "周期底部确认"),
            ],
        )
    content = build_email_content(
        root,
        db,
        session="evening",
        portfolio_refresh={"decisions": [
            {"decision_id": "balanced-1", "algorithm_label": "综合平衡", "conclusion": "执行组合", "selected_count": 2},
            {"decision_id": "cycle-1", "algorithm_label": "周期顶底轮回", "conclusion": "执行组合", "selected_count": 1},
            {"decision_id": "empty-1", "algorithm_label": "单吊", "conclusion": "空仓", "selected_count": 0},
        ]},
    )
    assert "综合平衡: 执行组合，选中 2 只：" in content["plain"]
    assert "浦发银行（600000.SH）" in content["plain"]
    assert "平安银行（000001.SZ）" in content["plain"]
    assert "周期顶底轮回: 执行组合，选中 1 只：赛力斯（601127.SH）" in content["plain"]
    assert "单吊: 空仓，选中 0 只：无股票" in content["plain"]
    assert content["html"].count("<section><h4>") == 3
    assert "<h4>综合平衡</h4>" in content["html"]
    assert "<h4>周期顶底轮回</h4>" in content["html"]
    assert "<h4>单吊</h4>" in content["html"]
    assert "本算法没有通过风控的执行标的" in content["html"]


def test_email_content_separates_sold_and_holdings_per_algorithm(tmp_path):
    root = _root(tmp_path)
    db = tmp_path / "data.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE portfolio_simulated_trades (
            trade_id TEXT, algorithm_key TEXT, algorithm_label TEXT, symbol TEXT, name TEXT,
            industry TEXT, status TEXT, target_weight_pct REAL, actual_entry_date TEXT,
            actual_entry_price REAL, actual_exit_date TEXT, actual_exit_price REAL,
            exit_reason TEXT, unrealized_return_pct REAL, net_return_pct REAL,
            is_superseded INTEGER
        )""")
        conn.executemany(
            "INSERT INTO portfolio_simulated_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("sold-balanced", "balanced", "综合平衡", "600000.SH", "浦发银行", "银行", "evaluated", .5, "2026-08-20", 10, "2026-08-21", 10.8, "达到目标价", None, 7.5, 0),
                ("open-balanced", "balanced", "综合平衡", "000001.SZ", "平安银行", "银行", "open", .5, "2026-08-20", 12, None, None, None, 3.2, None, 0),
                ("open-cycle", "cycle_turning", "周期顶底轮回", "601127.SH", "赛力斯", "汽车", "open", 1, "2026-08-20", 120, None, None, None, 1.1, None, 0),
                ("sold-other-day", "balanced", "综合平衡", "600519.SH", "贵州茅台", "食品饮料", "evaluated", .5, "2026-08-19", 1500, "2026-08-20", 1510, "前一日卖出", None, .5, 0),
            ],
        )
    content = build_email_content(
        root,
        db,
        session="evening",
        as_of=__import__("datetime").datetime(2026, 8, 21, 20, 30),
        portfolio_refresh={"decisions": [
            {"algorithm": "balanced", "algorithm_label": "综合平衡", "decision_id": "balanced-plan", "conclusion": "执行组合"},
            {"algorithm": "cycle_turning", "algorithm_label": "周期顶底轮回", "decision_id": "cycle-plan", "conclusion": "执行组合"},
        ]},
    )
    assert "综合平衡" in content["plain"]
    assert "今日已卖出（1只）" in content["plain"]
    assert "浦发银行（600000.SH）" in content["plain"]
    assert "当前持仓（1只）" in content["plain"]
    assert "平安银行（000001.SZ）" in content["plain"]
    assert "贵州茅台（600519.SH）" not in content["plain"]
    assert "周期顶底轮回" in content["plain"]
    assert "赛力斯（601127.SH）" in content["plain"]
    assert "<h5>今日已卖出（1只）</h5>" in content["html"]
    assert "<h5>当前持仓（1只）</h5>" in content["html"]


def test_disabled_email_does_not_connect(tmp_path):
    root = _root(tmp_path)
    result = send_email_notification(root, tmp_path / "data.sqlite", session="noon")
    assert result["status"] == "disabled"


def test_noon_email_is_always_disabled_even_when_legacy_payload_requests_it(tmp_path):
    root = _root(tmp_path)
    result = save_email_config(root, {
        "enabled": True,
        "smtp_host": "smtp.qq.com",
        "smtp_port": 465,
        "security": "ssl",
        "username": "sender@example.com",
        "recipients": ["receiver@example.com"],
        "password": "secret-authorization-code",
        "send_noon": True,
        "send_evening": True,
    })
    assert result["send_noon"] is False
    status = email_config_status(root)
    assert status["send_noon"] is False


def test_email_delivery_deduplication_is_scoped_to_schedule_batch(tmp_path, monkeypatch):
    root = _root(tmp_path)
    save_email_config(root, {
        "enabled": True,
        "smtp_host": "smtp.qq.com",
        "smtp_port": 465,
        "security": "ssl",
        "username": "sender@example.com",
        "recipients": ["receiver@example.com"],
        "password": "secret-authorization-code",
        "send_evening": True,
    })
    sent = []

    class FakeSMTP:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def login(self, *args, **kwargs):
            pass
        def send_message(self, message, to_addrs=None):
            sent.append(to_addrs)

    monkeypatch.setattr("src.email_notifications.smtplib.SMTP_SSL", FakeSMTP)
    db = tmp_path / "data.sqlite"
    first = send_email_notification(root, db, session="evening", batch_key="2026-08-21@20:30")
    duplicate = send_email_notification(root, db, session="evening", batch_key="2026-08-21@20:30")
    later_batch = send_email_notification(root, db, session="evening", batch_key="2026-08-22@20:30")
    assert first["status"] == "sent"
    assert duplicate["status"] == "duplicate_skipped"
    assert later_batch["status"] == "sent"
    assert len(sent) == 2


def test_latest_portfolio_refresh_returns_one_latest_decision_per_algorithm(tmp_path):
    root = _root(tmp_path)
    db = tmp_path / "data.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE executable_portfolio_runs (
            decision_id TEXT PRIMARY KEY, created_at TEXT, as_of_date TEXT,
            scope TEXT, algorithm_key TEXT, algorithm_label TEXT,
            conclusion TEXT, target_total_weight_pct REAL,
            source_run_ids TEXT, risk_config TEXT
        )""")
        conn.execute("""CREATE TABLE executable_portfolio_items (
            decision_id TEXT, symbol TEXT, name TEXT, asset_type TEXT, industry TEXT,
            decision_type TEXT, target_weight_pct REAL, entry_price REAL,
            stop_loss REAL, predicted_sell_price REAL, reason TEXT
        )""")
        conn.executemany(
            "INSERT INTO executable_portfolio_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                ("old", "2026-08-21T20:00:00", "2026-08-21", "all", "balanced", "综合平衡", "不交易", 0, "", "{}"),
                ("new", "2026-08-21T21:30:00", "2026-08-21", "all", "balanced", "综合平衡", "执行组合", .5, "", "{}"),
                ("cycle", "2026-08-21T21:30:00", "2026-08-21", "all", "cycle_turning", "周期顶底轮回", "执行组合", .5, "", "{}"),
            ],
        )
        conn.execute("INSERT INTO executable_portfolio_items VALUES (?,?,?,?,?,?,?,?,?,?,?)", ("new", "600000.SH", "浦发银行", "stock", "银行", "selected", .5, 10, 9, 12, "测试"))
    from src.email_notifications import latest_portfolio_refresh
    result = latest_portfolio_refresh(db, __import__("datetime").date(2026, 8, 21))
    assert [row["algorithm"] for row in result["decisions"]] == ["balanced", "cycle_turning"]
    assert result["decisions"][0]["decision_id"] == "new"
