"""Email delivery for scheduled reports and executable portfolio plans.

Credentials are read only from environment variables. The module is deliberately
stdlib-only so it works on both macOS and Windows without another dependency.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import os
import re
import smtplib
import sqlite3
import json
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable

import yaml


def load_email_config(root: Path) -> dict:
    config_path = Path(root) / "configs" / "data.yaml"
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        data = {}
    value = data.get("email_notifications", {})
    config = dict(value) if isinstance(value, dict) else {}
    credential_path = Path(root) / "data" / "private" / "email_credentials.json"
    try:
        credentials = json.loads(credential_path.read_text(encoding="utf-8"))
        if isinstance(credentials, dict):
            config.update(credentials)
    except Exception:
        pass
    return config


def email_config_status(root: Path) -> dict:
    config = load_email_config(root)
    password = str(config.get("password") or "")
    return {
        "ok": True,
        "enabled": bool(config.get("enabled", False)),
        "smtp_host": str(config.get("smtp_host") or ""),
        "smtp_port": int(config.get("smtp_port") or 465),
        "security": str(config.get("security") or "ssl"),
        "username": str(config.get("username") or ""),
        "from": str(config.get("from") or ""),
        "recipients": _recipients(config),
        "cc": _recipients({"recipients": config.get("cc", [])}),
        "attach_reports": bool(config.get("attach_reports", True)),
        "send_noon": bool(config.get("send_noon", False)),
        "send_evening": bool(config.get("send_evening", True)),
        "password_configured": bool(password),
    }


def save_email_config(root: Path, payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("邮件设置格式无效")
    security = str(payload.get("security") or "ssl").strip().lower()
    if security not in {"ssl", "starttls"}:
        raise ValueError("加密方式只能是 SSL 或 STARTTLS")
    try:
        port = int(payload.get("smtp_port") or (465 if security == "ssl" else 587))
    except (TypeError, ValueError) as exc:
        raise ValueError("SMTP 端口必须是数字") from exc
    if port < 1 or port > 65535:
        raise ValueError("SMTP 端口范围必须在 1 到 65535")
    current = load_email_config(root)
    password = str(payload.get("password") or "").strip() or str(current.get("password") or "")
    config = {
        "enabled": bool(payload.get("enabled", False)),
        "smtp_host": str(payload.get("smtp_host") or "").strip(),
        "smtp_port": port,
        "security": security,
        "username": str(payload.get("username") or "").strip(),
        "from": str(payload.get("from") or "").strip(),
        "recipients": _recipients({"recipients": payload.get("recipients", [])}),
        "cc": _recipients({"recipients": payload.get("cc", [])}),
        "attach_reports": bool(payload.get("attach_reports", True)),
        # 午间流程已停用；即使旧版前端仍提交该字段，也不再开启午间邮件。
        "send_noon": False,
        "send_evening": bool(payload.get("send_evening", True)),
        "password": password,
    }
    if config["enabled"] and (not config["smtp_host"] or not config["username"] or not config["recipients"]):
        raise ValueError("启用邮件时必须填写 SMTP 主机、发件邮箱和至少一个收件邮箱")
    path = Path(root) / "data" / "private" / "email_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return {**email_config_status(root), "message": "邮件设置已保存在本机，不会回显授权码"}


def _env(name: str, default: str = "") -> str:
    return str(os.environ.get(str(name), default) or "").strip()


def _safe_text(value: object) -> str:
    return html.escape(str(value or ""), quote=True)


def _relative_attachment(root: Path, value: object) -> Path | None:
    path = Path(str(value or ""))
    if not path.is_absolute():
        path = Path(root) / path
    try:
        path = path.resolve()
        path.relative_to(Path(root).resolve())
    except (ValueError, OSError):
        return None
    return path if path.exists() and path.is_file() else None


def _ensure_delivery_schema(db_path: Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS email_delivery_log (
                delivery_key TEXT PRIMARY KEY,
                session TEXT NOT NULL,
                subject TEXT NOT NULL,
                recipient_count INTEGER NOT NULL DEFAULT 0,
                sent_at TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT ''
            )
            """
        )


def _already_sent(db_path: Path, delivery_key: str) -> bool:
    _ensure_delivery_schema(db_path)
    with sqlite3.connect(db_path, timeout=30) as conn:
        row = conn.execute(
            "SELECT status FROM email_delivery_log WHERE delivery_key = ?",
            (delivery_key,),
        ).fetchone()
    return bool(row and row[0] == "sent")


def _record_delivery(
    db_path: Path,
    delivery_key: str,
    session: str,
    subject: str,
    recipient_count: int,
    status: str,
    error: str = "",
) -> None:
    _ensure_delivery_schema(db_path)
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute(
            """
            INSERT INTO email_delivery_log
                (delivery_key, session, subject, recipient_count, sent_at, status, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(delivery_key) DO UPDATE SET
                sent_at = excluded.sent_at,
                status = excluded.status,
                error = excluded.error,
                recipient_count = excluded.recipient_count
            """,
            (
                delivery_key,
                session,
                subject,
                int(recipient_count),
                dt.datetime.now().isoformat(timespec="seconds"),
                status,
                error,
            ),
        )


def _recipients(config: dict) -> list[str]:
    values = config.get("recipients", config.get("to", []))
    if isinstance(values, str):
        values = re.split(r"[,;\s]+", values)
    return list(dict.fromkeys(str(value).strip() for value in (values or []) if str(value).strip()))


def _report_rows(generated_reports: Iterable[dict] | None) -> list[dict]:
    rows = []
    for item in generated_reports or []:
        if not isinstance(item, dict):
            continue
        rows.append({
            "algorithm": str(item.get("algorithm_label") or item.get("algorithm") or ""),
            "period": str(item.get("period_label") or item.get("period") or ""),
            "scope": str(item.get("scope_label") or item.get("scope") or ""),
            "path": str(item.get("path") or ""),
        })
    return rows


def latest_report_entries(root: Path, as_of: dt.date | None = None) -> list[dict]:
    """Find the reports produced for the current batch without regenerating them."""
    day = as_of or dt.date.today()
    rows: list[dict] = []
    for period in ("daily", "weekly", "monthly"):
        folder = Path(root) / "data" / "reports" / period
        candidates = sorted(folder.glob("*.md"), key=lambda path: path.stat().st_mtime if path.exists() else 0, reverse=True)
        current = [path for path in candidates if dt.datetime.fromtimestamp(path.stat().st_mtime).date() == day]
        selected = current or candidates[:20]
        for path in selected:
            rows.append({"algorithm": path.stem.rsplit("_", 1)[-1], "period": period, "scope": "全部", "path": path.relative_to(Path(root)).as_posix()})
    return rows


def latest_portfolio_refresh(db_path: Path, as_of: dt.date | None = None) -> dict:
    day = (as_of or dt.date.today()).isoformat()
    if not Path(db_path).exists():
        return {"decisions": [], "algorithm_count": 0, "inserted_trades": 0}
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "executable_portfolio_runs" not in tables:
            return {"decisions": [], "algorithm_count": 0, "inserted_trades": 0}
        rows = conn.execute(
            """SELECT r.*,
                      (SELECT COUNT(*) FROM executable_portfolio_items i
                       WHERE i.decision_id = r.decision_id
                         AND i.decision_type IN ('selected','买入','新增','执行')) AS selected_count
               FROM executable_portfolio_runs r
               WHERE r.as_of_date = ? AND r.scope = 'all'
                 AND r.created_at = (
                     SELECT MAX(r2.created_at)
                     FROM executable_portfolio_runs r2
                     WHERE r2.as_of_date = r.as_of_date
                       AND r2.scope = r.scope
                       AND r2.algorithm_key = r.algorithm_key
                 )
               ORDER BY r.algorithm_key""",
            (day,),
        ).fetchall()
    decisions = [{
        "algorithm": row["algorithm_key"],
        "algorithm_label": row["algorithm_label"] or row["algorithm_key"],
        "decision_id": row["decision_id"],
        "conclusion": row["conclusion"],
        "selected_count": int(row["selected_count"] or 0),
        "conclusion_reason": "",
    } for row in rows]
    return {"decisions": decisions, "algorithm_count": len(decisions), "inserted_trades": 0}


def _load_plan_items(db_path: Path, decisions: Iterable[dict] | None) -> list[dict]:
    ids = [str(item.get("decision_id") or "") for item in decisions or [] if isinstance(item, dict)]
    ids = list(dict.fromkeys(value for value in ids if value))
    if not ids or not Path(db_path).exists():
        return []
    placeholders = ",".join("?" for _ in ids)
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "executable_portfolio_items" not in tables:
            return []
        rows = conn.execute(
            f"SELECT decision_id, symbol, name, asset_type, industry, decision_type, "
            f"target_weight_pct, entry_price, stop_loss AS stop_price, "
            f"predicted_sell_price AS target_price, reason "
            f"FROM executable_portfolio_items WHERE decision_id IN ({placeholders}) "
            f"ORDER BY decision_id, target_weight_pct DESC, symbol",
            ids,
        ).fetchall()
    return [dict(row) for row in rows]


def _load_trade_states(
    db_path: Path,
    decisions: Iterable[dict] | None,
    as_of: dt.date,
) -> list[dict]:
    algorithms = [
        str(item.get("algorithm") or "").strip()
        for item in decisions or [] if isinstance(item, dict)
    ]
    algorithms = list(dict.fromkeys(value for value in algorithms if value))
    if not algorithms or not Path(db_path).exists():
        return []
    placeholders = ",".join("?" for _ in algorithms)
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "portfolio_simulated_trades" not in tables:
            return []
        columns = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(portfolio_simulated_trades)")
        }
        active_clause = "COALESCE(is_superseded, 0) = 0" if "is_superseded" in columns else "1 = 1"
        rows = conn.execute(
            f"SELECT algorithm_key, algorithm_label, symbol, name, industry, status, "
            f"target_weight_pct, actual_entry_date, actual_entry_price, actual_exit_date, "
            f"actual_exit_price, exit_reason, unrealized_return_pct, net_return_pct "
            f"FROM portfolio_simulated_trades WHERE {active_clause} "
            f"AND algorithm_key IN ({placeholders}) "
            f"AND (status = 'open' OR actual_exit_date = ?) "
            f"ORDER BY algorithm_key, status, symbol",
            [*algorithms, as_of.isoformat()],
        ).fetchall()
    return [dict(row) for row in rows]


def _decision_items(plan_items: Iterable[dict], decision_id: str) -> list[dict]:
    return [
        item for item in plan_items
        if str(item.get("decision_id") or "") == str(decision_id or "")
    ]


def _selected_items(items: Iterable[dict]) -> list[dict]:
    selected_types = {"selected", "买入", "新增", "执行"}
    return [
        item for item in items
        if str(item.get("decision_type") or "").strip() in selected_types
    ]


def _instrument_label(item: dict) -> str:
    name = str(item.get("name") or "未命名标的").strip()
    symbol = str(item.get("symbol") or "-").strip()
    return f"{name}（{symbol}）"


def _decision_stock_text(items: Iterable[dict]) -> str:
    selected = _selected_items(items)
    if not selected:
        return "无股票"
    return "、".join(_instrument_label(item) for item in selected)


def _format_weight_pct(value: object) -> str:
    try:
        number = float(value or 0)
    except (TypeError, ValueError):
        number = 0.0
    # 正式组合以 0~1 小数保存，兼容旧测试/导入数据直接保存 0~100 的情况。
    percentage = number * 100 if abs(number) <= 1 else number
    return f"{percentage:.2f}%"


def _decision_type_label(value: object) -> str:
    labels = {
        "selected": "选中/买入",
        "holding": "持有",
        "买入": "买入",
        "新增": "新增",
        "执行": "执行",
    }
    text = str(value or "计划").strip()
    return labels.get(text, text)


def _algorithm_trade_items(
    trade_states: Iterable[dict],
    algorithm: object,
    category: str,
    as_of: dt.date,
) -> list[dict]:
    key = str(algorithm or "").strip()
    if category == "sold":
        return [
            item for item in trade_states
            if str(item.get("algorithm_key") or "").strip() == key
            and str(item.get("actual_exit_date") or "") == as_of.isoformat()
        ]
    return [
        item for item in trade_states
        if str(item.get("algorithm_key") or "").strip() == key
        and str(item.get("status") or "") == "open"
        and bool(item.get("actual_entry_date"))
        and not item.get("actual_exit_date")
    ]


def _format_optional_pct(value: object) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return str(value)


def build_email_content(
    root: Path,
    db_path: Path,
    *,
    session: str,
    generated_reports: Iterable[dict] | None = None,
    portfolio_refresh: dict | None = None,
    as_of: dt.datetime | None = None,
) -> dict:
    now = as_of or dt.datetime.now()
    session_label = "午间执行计划" if session == "noon" else "晚间执行计划"
    reports = _report_rows(generated_reports)
    refresh = portfolio_refresh or {}
    decisions = [item for item in (refresh.get("decisions") or []) if isinstance(item, dict)]
    plan_items = _load_plan_items(db_path, decisions)
    trade_states = _load_trade_states(db_path, decisions, now.date())
    subject = f"星枢量化｜{now:%Y-%m-%d}｜{session_label}｜日报周报月报与可执行计划"

    plain_lines = [subject, "", f"生成时间：{now:%Y-%m-%d %H:%M:%S}"]
    plain_lines.append(f"组合裁决：{refresh.get('algorithm_count', len(decisions))} 个算法，新增模拟委托 {refresh.get('inserted_trades', 0)} 笔。")
    if refresh.get("validation_update"):
        update = refresh["validation_update"]
        plain_lines.append(f"模拟成交：处理 {update.get('processed_trades', 0)} 笔，改变 {update.get('changed_trades', 0)} 笔，行情截至 {update.get('data_through') or '暂无'}。")
    plain_lines.extend(["", "算法裁决："])
    for decision in decisions:
        decision_items = _decision_items(plan_items, decision.get("decision_id"))
        selected = _selected_items(decision_items)
        sold_items = _algorithm_trade_items(
            trade_states, decision.get("algorithm"), "sold", now.date()
        )
        holding_items = _algorithm_trade_items(
            trade_states, decision.get("algorithm"), "holding", now.date()
        )
        plain_lines.append(
            f"- {decision.get('algorithm_label') or decision.get('algorithm')}: "
            f"{decision.get('conclusion') or '未知'}，选中 {len(selected)} 只："
            f"{_decision_stock_text(decision_items)}。{decision.get('conclusion_reason') or ''}"
        )
        plain_lines.append("  执行明细：")
        if decision_items:
            for item in decision_items:
                plain_lines.append(
                    f"  - {_instrument_label(item)}｜{_decision_type_label(item.get('decision_type'))}｜"
                    f"仓位 {_format_weight_pct(item.get('target_weight_pct'))}｜买入 {item.get('entry_price') or '-'}｜"
                    f"止损 {item.get('stop_price') or '-'}｜目标 {item.get('target_price') or '-'}｜{item.get('reason') or ''}"
                )
        else:
            plain_lines.append("  - 本算法没有通过风控的执行标的。")
        plain_lines.append(f"  今日已卖出（{len(sold_items)}只）：")
        if sold_items:
            for item in sold_items:
                plain_lines.append(
                    f"  - {_instrument_label(item)}｜卖出日 {item.get('actual_exit_date') or '-'}｜"
                    f"卖出价 {item.get('actual_exit_price') or '-'}｜净收益 {_format_optional_pct(item.get('net_return_pct'))}｜"
                    f"{item.get('exit_reason') or '按算法退出规则卖出'}"
                )
        else:
            plain_lines.append("  - 本算法今日没有已完成的模拟卖出。")
        plain_lines.append(f"  当前持仓（{len(holding_items)}只）：")
        if holding_items:
            for item in holding_items:
                plain_lines.append(
                    f"  - {_instrument_label(item)}｜仓位 {_format_weight_pct(item.get('target_weight_pct'))}｜"
                    f"买入日 {item.get('actual_entry_date') or '-'}｜买入价 {item.get('actual_entry_price') or '-'}｜"
                    f"浮动收益 {_format_optional_pct(item.get('unrealized_return_pct'))}"
                )
        else:
            plain_lines.append("  - 本算法当前没有模拟持仓。")
    if not decisions:
        plain_lines.extend(["- 当前没有可用的算法裁决，可空仓观望。"])
    plain_lines.extend(["", "本批报告："])
    plain_lines.extend(f"- {row['algorithm']}｜{row['period']}｜{row['scope']}｜{row['path']}" for row in reports)
    if not reports:
        plain_lines.append("- 本批没有生成新的报告。")

    html_lines = [
        f"<h2>{_safe_text(subject)}</h2>",
        f"<p>生成时间：{_safe_text(now.strftime('%Y-%m-%d %H:%M:%S'))}</p>",
        f"<p>组合裁决：{int(refresh.get('algorithm_count', len(decisions)) or 0)} 个算法，新增模拟委托 {int(refresh.get('inserted_trades', 0) or 0)} 笔。</p>",
        "<h3>算法裁决</h3>",
    ]
    if decisions:
        for decision in decisions:
            decision_items = _decision_items(plan_items, decision.get("decision_id"))
            selected = _selected_items(decision_items)
            sold_items = _algorithm_trade_items(
                trade_states, decision.get("algorithm"), "sold", now.date()
            )
            holding_items = _algorithm_trade_items(
                trade_states, decision.get("algorithm"), "holding", now.date()
            )
            label = decision.get("algorithm_label") or decision.get("algorithm")
            html_lines.extend([
                f"<section><h4>{_safe_text(label)}</h4>",
                f"<p>{_safe_text(decision.get('conclusion') or '未知')}，选中 {len(selected)} 只："
                f"{_safe_text(_decision_stock_text(decision_items))}。"
                f"{_safe_text(decision.get('conclusion_reason') or '')}</p>",
                "<table border='1' cellpadding='6' cellspacing='0'><tr><th>股票名称</th><th>代码</th><th>动作</th><th>行业</th><th>仓位</th><th>买入</th><th>止损</th><th>目标</th><th>理由</th></tr>",
            ])
            if decision_items:
                for item in decision_items:
                    html_lines.append(
                        "<tr>" + "".join([
                            f"<td>{_safe_text(item.get('name') or '未命名标的')}</td>",
                            f"<td>{_safe_text(item.get('symbol') or '-')}</td>",
                            f"<td>{_safe_text(_decision_type_label(item.get('decision_type')))}</td>",
                            f"<td>{_safe_text(item.get('industry') or '-')}</td>",
                            f"<td>{_safe_text(_format_weight_pct(item.get('target_weight_pct')))}</td>",
                            f"<td>{_safe_text(item.get('entry_price') or '-')}</td>",
                            f"<td>{_safe_text(item.get('stop_price') or '-')}</td>",
                            f"<td>{_safe_text(item.get('target_price') or '-')}</td>",
                            f"<td>{_safe_text(item.get('reason') or '')}</td>",
                        ]) + "</tr>"
                    )
            else:
                html_lines.append("<tr><td colspan='9'>本算法没有通过风控的执行标的。</td></tr>")
            html_lines.append("</table>")
            html_lines.append(f"<h5>今日已卖出（{len(sold_items)}只）</h5>")
            html_lines.append("<table border='1' cellpadding='6' cellspacing='0'><tr><th>股票名称</th><th>代码</th><th>行业</th><th>卖出日期</th><th>卖出价格</th><th>净收益</th><th>卖出原因</th></tr>")
            if sold_items:
                for item in sold_items:
                    html_lines.append(
                        "<tr>" + "".join([
                            f"<td>{_safe_text(item.get('name') or '未命名标的')}</td>",
                            f"<td>{_safe_text(item.get('symbol') or '-')}</td>",
                            f"<td>{_safe_text(item.get('industry') or '-')}</td>",
                            f"<td>{_safe_text(item.get('actual_exit_date') or '-')}</td>",
                            f"<td>{_safe_text(item.get('actual_exit_price') or '-')}</td>",
                            f"<td>{_safe_text(_format_optional_pct(item.get('net_return_pct')))}</td>",
                            f"<td>{_safe_text(item.get('exit_reason') or '按算法退出规则卖出')}</td>",
                        ]) + "</tr>"
                    )
            else:
                html_lines.append("<tr><td colspan='7'>本算法今日没有已完成的模拟卖出。</td></tr>")
            html_lines.append("</table>")
            html_lines.append(f"<h5>当前持仓（{len(holding_items)}只）</h5>")
            html_lines.append("<table border='1' cellpadding='6' cellspacing='0'><tr><th>股票名称</th><th>代码</th><th>行业</th><th>仓位</th><th>买入日期</th><th>买入价格</th><th>浮动收益</th></tr>")
            if holding_items:
                for item in holding_items:
                    html_lines.append(
                        "<tr>" + "".join([
                            f"<td>{_safe_text(item.get('name') or '未命名标的')}</td>",
                            f"<td>{_safe_text(item.get('symbol') or '-')}</td>",
                            f"<td>{_safe_text(item.get('industry') or '-')}</td>",
                            f"<td>{_safe_text(_format_weight_pct(item.get('target_weight_pct')))}</td>",
                            f"<td>{_safe_text(item.get('actual_entry_date') or '-')}</td>",
                            f"<td>{_safe_text(item.get('actual_entry_price') or '-')}</td>",
                            f"<td>{_safe_text(_format_optional_pct(item.get('unrealized_return_pct')))}</td>",
                        ]) + "</tr>"
                    )
            else:
                html_lines.append("<tr><td colspan='7'>本算法当前没有模拟持仓。</td></tr>")
            html_lines.append("</table></section>")
    else:
        html_lines.append("<p>当前没有可用的算法裁决，可空仓观望。</p>")
    html_lines.append("<h3>本批报告</h3><ul>")
    html_lines.extend(f"<li>{_safe_text(row['algorithm'])}｜{_safe_text(row['period'])}｜{_safe_text(row['scope'])}｜{_safe_text(row['path'])}</li>" for row in reports)
    if not reports:
        html_lines.append("<li>本批没有生成新的报告。</li>")
    html_lines.append("</ul><p>邮件仅提供研究与模拟执行计划，不构成自动下单或投资承诺。</p>")
    return {
        "subject": subject,
        "plain": "\n".join(plain_lines),
        "html": "".join(html_lines),
        "reports": reports,
        "plan_items": plan_items,
        "trade_states": trade_states,
    }


def send_email_notification(
    root: Path,
    db_path: Path,
    *,
    session: str,
    generated_reports: Iterable[dict] | None = None,
    portfolio_refresh: dict | None = None,
    force: bool = False,
    ignore_schedule: bool = False,
    batch_key: str = "",
) -> dict:
    config = load_email_config(root)
    if not ignore_schedule and not bool(config.get("enabled", False)):
        return {"ok": True, "status": "disabled", "message": "邮件通知未启用"}
    if not ignore_schedule and session == "noon":
        return {"ok": True, "status": "session_disabled", "message": "午间邮件已停用，仅发送晚间收盘邮件"}
    if not ignore_schedule and session == "evening" and not bool(config.get("send_evening", True)):
        return {"ok": True, "status": "session_disabled", "message": "晚间邮件已关闭"}
    recipients = _recipients(config)
    username = _env(str(config.get("username_env", "QUANT_EMAIL_USERNAME"))) or str(config.get("username") or "").strip()
    password = str(config.get("password") or "").strip() or _env(str(config.get("password_env", "QUANT_EMAIL_PASSWORD")))
    smtp_host = str(config.get("smtp_host") or "").strip()
    if not recipients or not username or not password or not smtp_host:
        return {"ok": False, "status": "not_configured", "message": "邮件已启用，但收件人、SMTP主机、用户名或授权码未配置"}
    effective_refresh = portfolio_refresh if isinstance(portfolio_refresh, dict) else {}
    # 补跑或报告异步完成时，调用方可能暂时没有把组合裁决带回邮件函数。
    # 按调度批次日期回读数据库，避免网页有执行组合而邮件显示全局空仓。
    if not effective_refresh.get("skip_portfolio_recovery") and not (effective_refresh.get("decisions") or []):
        batch_date = str(batch_key or "").split("@", 1)[0].strip()
        try:
            as_of = dt.date.fromisoformat(batch_date) if batch_date else None
        except ValueError:
            as_of = None
        recovered = latest_portfolio_refresh(db_path, as_of=as_of)
        if recovered.get("decisions"):
            effective_refresh = recovered
    content = build_email_content(
        root,
        db_path,
        session=session,
        generated_reports=generated_reports,
        portfolio_refresh=effective_refresh,
        as_of=(
            dt.datetime.combine(
                dt.date.fromisoformat(str(batch_key).split("@", 1)[0]),
                dt.time(20, 30),
            )
            if "@" in str(batch_key or "")
            else None
        ),
    )
    attachment_paths = [path for row in content["reports"] if (path := _relative_attachment(root, row["path"])) is not None]
    digest = hashlib.sha256((session + "\n" + "\n".join(str(path) for path in attachment_paths)).encode("utf-8")).hexdigest()[:16]
    # 按具体调度批次去重。报告文件通常会被后续补跑覆盖，不能仅凭
    # 日期、会话和附件路径判断重复，否则白天补跑会吞掉晚间正式邮件。
    delivery_scope = str(batch_key or "").strip() or dt.date.today().isoformat()
    delivery_key = f"{delivery_scope}:{session}:{digest}"
    if not force and _already_sent(db_path, delivery_key):
        return {"ok": True, "status": "duplicate_skipped", "delivery_key": delivery_key}
    message = EmailMessage()
    message["Subject"] = content["subject"]
    message["From"] = str(config.get("from") or username)
    message["To"] = ", ".join(recipients)
    cc = _recipients({"recipients": config.get("cc", [])})
    if cc:
        message["Cc"] = ", ".join(cc)
    message.set_content(content["plain"])
    message.add_alternative(content["html"], subtype="html")
    if bool(config.get("attach_reports", True)):
        for path in attachment_paths:
            data = path.read_bytes()
            message.add_attachment(data, maintype="text", subtype="markdown", filename=path.name)
    all_recipients = recipients + cc
    try:
        security = str(config.get("security", "ssl")).lower()
        port = int(config.get("smtp_port", 465))
        if security == "starttls":
            with smtplib.SMTP(smtp_host, port, timeout=30) as server:
                server.starttls()
                server.login(username, password)
                server.send_message(message, to_addrs=all_recipients)
        else:
            with smtplib.SMTP_SSL(smtp_host, port, timeout=30) as server:
                server.login(username, password)
                server.send_message(message, to_addrs=all_recipients)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        _record_delivery(db_path, delivery_key, session, content["subject"], len(all_recipients), "failed", error)
        return {"ok": False, "status": "failed", "delivery_key": delivery_key, "message": error}
    _record_delivery(db_path, delivery_key, session, content["subject"], len(all_recipients), "sent")
    return {"ok": True, "status": "sent", "delivery_key": delivery_key, "attachments": len(attachment_paths), "recipients": len(all_recipients)}
