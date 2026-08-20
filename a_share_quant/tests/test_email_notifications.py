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
    assert "三周期一致" in content["html"]


def test_disabled_email_does_not_connect(tmp_path):
    root = _root(tmp_path)
    result = send_email_notification(root, tmp_path / "data.sqlite", session="noon")
    assert result["status"] == "disabled"
