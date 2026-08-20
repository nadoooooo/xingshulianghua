from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd


DEFAULT_DATE_COLUMNS = (
    "trade_date",
    "日期",
    "交易日期",
    "信用交易日期",
    "公告日期",
    "上榜日",
    "date",
)


def read_json(path: Path) -> dict:
    """读取更新状态；损坏或不存在时按空状态处理。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def write_json(path: Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f"{target.suffix}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def parse_date_value(value) -> dt.date | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    digits = "".join(character for character in text if character.isdigit())
    if len(digits) == 8:
        try:
            return dt.datetime.strptime(digits, "%Y%m%d").date()
        except ValueError:
            pass
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def normalized_date_series(series: pd.Series) -> pd.Series:
    return series.map(parse_date_value)


def find_date_column(frame: pd.DataFrame, candidates: Sequence[str] = DEFAULT_DATE_COLUMNS) -> str | None:
    for column in candidates:
        if column in frame.columns:
            return column
    for column in frame.columns:
        lowered = str(column).lower()
        if "日期" in str(column) or lowered in {"date", "trade_date", "datetime"}:
            return str(column)
    return None


def latest_frame_date(frame: pd.DataFrame, candidates: Sequence[str] = DEFAULT_DATE_COLUMNS) -> dt.date | None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    column = find_date_column(frame, candidates)
    if column is None:
        return None
    dates = normalized_date_series(frame[column]).dropna()
    return max(dates) if not dates.empty else None


def history_file_latest_date(path: Path) -> dt.date | None:
    target = Path(path)
    if not target.exists() or not target.is_file():
        return None
    try:
        frame = pd.read_csv(target, usecols=["trade_date"])
    except Exception:
        return None
    return latest_frame_date(frame, ("trade_date",))


def merge_incremental_frames(
    cached: pd.DataFrame,
    incoming: pd.DataFrame,
    *,
    date_columns: Sequence[str] = DEFAULT_DATE_COLUMNS,
    unique_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """合并接口返回的增量，保留历史并按业务键去重。"""
    old = cached.copy() if isinstance(cached, pd.DataFrame) else pd.DataFrame()
    new = incoming.copy() if isinstance(incoming, pd.DataFrame) else pd.DataFrame()
    if old.empty:
        combined = new
    elif new.empty:
        combined = old
    else:
        columns = list(dict.fromkeys([*old.columns.tolist(), *new.columns.tolist()]))
        combined = pd.concat(
            [old.reindex(columns=columns), new.reindex(columns=columns)],
            ignore_index=True,
        )
    if combined.empty:
        return combined

    keys = [column for column in unique_columns if column in combined.columns]
    if keys:
        combined = combined.drop_duplicates(keys, keep="last")
    else:
        combined = combined.drop_duplicates(keep="last")

    date_column = find_date_column(combined, date_columns)
    if date_column is not None:
        order = normalized_date_series(combined[date_column])
        combined = combined.assign(__incremental_date=order).sort_values(
            "__incremental_date", kind="stable", na_position="last"
        ).drop(columns="__incremental_date")
    return combined.reset_index(drop=True)


def latest_complete_trade_date(
    now: dt.datetime,
    trading_dates: Iterable[dt.date] | None = None,
    *,
    close_time: dt.time = dt.time(15, 30),
    calendar_complete_through: dt.date | None = None,
) -> dt.date:
    """得到最近一个已经完整收盘的交易日，周末和节假日不误判为缺数。

    ``calendar_complete_through`` 表示交易日历已经确认到哪一天。部分数据源只
    返回“实际开市日”，节假日本身不会出现在结果里，因此不能只用日历最大日期
    判断覆盖范围。
    """
    candidate = now.date() if now.time() >= close_time else now.date() - dt.timedelta(days=1)
    normalized = sorted({value for raw in (trading_dates or []) if (value := parse_date_value(raw))})
    if normalized:
        # 只要已有交易日历，就以日历中最近的真实开市日为准。日历若暂时
        # 更新失败，宁可保守停在最后确认日，也不能把法定节假日误当交易日，
        # 进而给全部标的制造一个并不存在的“缺口”。
        eligible = [value for value in normalized if value <= candidate]
        if eligible:
            return eligible[-1]
    while candidate.weekday() >= 5:
        candidate -= dt.timedelta(days=1)
    return candidate


def snapshot_bucket(
    now: dt.datetime,
    target_trade_date: dt.date,
    *,
    is_trading_day: bool | None = None,
) -> str:
    """快照接口不支持逐行增量，用日内时段桶避免同一时段重复拉取。

    ``is_trading_day`` 由已更新的交易日历确认。周末和法定节假日共用最近
    收盘桶，避免在没有新行情的日期按上午、午间、收盘重复访问全市场接口。
    """
    trading_today = now.weekday() < 5 if is_trading_day is None else bool(is_trading_day)
    if not trading_today:
        return f"{target_trade_date.isoformat()}@close"
    if now.time() < dt.time(10, 30):
        phase = "open"
    elif now.time() < dt.time(11, 30):
        phase = "morning"
    elif now.time() < dt.time(13, 30):
        phase = "midday"
    elif now.time() < dt.time(14, 30):
        phase = "afternoon"
    elif now.time() < dt.time(15, 15):
        phase = "late"
    else:
        phase = "close"
    return f"{now.date().isoformat()}@{phase}"


def snapshot_bucket_boundary(now: dt.datetime, bucket: str) -> dt.datetime:
    date_text, _, phase = str(bucket).partition("@")
    try:
        day = dt.date.fromisoformat(date_text)
    except ValueError:
        day = now.date()
    clock = {
        "open": dt.time(9, 15),
        "morning": dt.time(9, 15),
        "midday": dt.time(11, 30),
        "afternoon": dt.time(13, 30),
        "late": dt.time(14, 30),
        "close": dt.time(15, 15),
    }.get(phase, dt.time.min)
    return dt.datetime.combine(day, clock, tzinfo=now.tzinfo)


def snapshot_refresh_needed(
    cache_path: Path,
    state: dict,
    component: str,
    bucket: str,
    now: dt.datetime,
) -> tuple[bool, str]:
    path = Path(cache_path)
    component_state = state.get(component) if isinstance(state.get(component), dict) else {}
    if component_state.get("last_success_bucket") == bucket and path.exists():
        return False, "same_bucket"
    if path.exists():
        modified = dt.datetime.fromtimestamp(path.stat().st_mtime, tz=now.tzinfo)
        if modified >= snapshot_bucket_boundary(now, bucket):
            return False, "cache_already_covers_bucket"
    return True, "missing_or_new_bucket"


def _parse_meta_date(meta: dict, key: str) -> dt.date | None:
    return parse_date_value(meta.get(key)) if isinstance(meta, dict) else None


def _parse_meta_datetime(meta: dict, key: str) -> dt.datetime | None:
    if not isinstance(meta, dict):
        return None
    parsed = pd.to_datetime(meta.get(key), errors="coerce")
    if pd.isna(parsed):
        return None
    value = parsed.to_pydatetime()
    return value.replace(tzinfo=None) if value.tzinfo else value


def plan_history_updates(
    cache_dir: Path,
    asset_type: str,
    symbols: Sequence[str],
    target_trade_date: dt.date,
    requested_start: dt.date,
    *,
    now: dt.datetime | None = None,
    retry_cooldown_minutes: int = 30,
) -> dict:
    """仅把缺文件、覆盖证明不完整或落后目标交易日的当前名单标的列入联网计划。"""
    current = (now or dt.datetime.now()).replace(tzinfo=None)
    category = "etf_hist" if asset_type == "etf" else "stock_hist"
    unique_symbols = list(dict.fromkeys(str(symbol) for symbol in symbols if str(symbol).strip()))
    details: list[dict] = []
    counts = {
        "total": len(unique_symbols),
        "initial_backfill": 0,
        "incremental": 0,
        "skipped_current": 0,
        "skipped_checked": 0,
        "skipped_checked_no_history": 0,
        "skipped_checked_incomplete": 0,
        "skipped_retry_cooldown": 0,
    }

    for symbol in unique_symbols:
        safe_key = symbol.replace("/", "_").replace(".", "_")
        history_path = Path(cache_dir) / category / f"{safe_key}.csv"
        meta_path = Path(cache_dir) / "history_meta" / asset_type / f"{symbol}.json"
        meta = read_json(meta_path)
        latest = _parse_meta_date(meta, "latest_available")
        if latest is None and history_path.exists():
            latest = history_file_latest_date(history_path)
        requested = _parse_meta_date(meta, "requested_start")
        checked_through = _parse_meta_date(meta, "last_checked_through")
        result_rows = int(meta.get("last_result_rows") or 0)
        attempted_target = _parse_meta_date(meta, "last_attempted_target")
        attempted_at = _parse_meta_datetime(meta, "last_attempted_at") or _parse_meta_datetime(meta, "last_checked_at")
        source_lag = str(meta.get("last_error") or "").startswith("history source has not published ")
        legacy_overclaim = bool(
            latest is not None
            and checked_through is not None
            and checked_through > latest
            and result_rows > 0
        )
        has_history = history_path.exists() and latest is not None
        coverage_complete = has_history and requested is not None and requested <= requested_start

        mode = ""
        reason = ""
        if coverage_complete and latest >= target_trade_date:
            mode, reason = "skipped_current", "history_reaches_target"
        elif checked_through is not None and checked_through >= target_trade_date and not legacy_overclaim:
            if coverage_complete:
                mode, reason = "skipped_checked", "source_checked_no_new_row"
            elif has_history:
                mode, reason = "skipped_checked_incomplete", "source_checked_but_start_coverage_incomplete"
            else:
                mode, reason = "skipped_checked_no_history", "source_checked_no_history"
        elif (
            meta.get("last_error")
            and not source_lag
            and attempted_target == target_trade_date
            and attempted_at is not None
            and current - attempted_at < dt.timedelta(minutes=max(0, int(retry_cooldown_minutes)))
        ):
            # 首次回补失败同样必须冷却，避免人工连续点击时反复请求同一标的。
            mode, reason = "skipped_retry_cooldown", "recent_network_failure"
        elif not coverage_complete:
            mode = "initial_backfill"
            reason = "missing_history" if not has_history else "missing_start_coverage_proof"
        else:
            mode, reason = "incremental", "history_behind_target"
        counts[mode] += 1
        details.append({
            "symbol": symbol,
            "mode": mode,
            "reason": reason,
            "latest_available": latest.isoformat() if latest else "",
            "requested_start": requested.isoformat() if requested else "",
            "last_checked_through": checked_through.isoformat() if checked_through else "",
            "legacy_overclaim": legacy_overclaim,
            "target_trade_date": target_trade_date.isoformat(),
        })

    selected = [row["symbol"] for row in details if row["mode"] in {"initial_backfill", "incremental"}]
    return {
        "asset_type": asset_type,
        "target_trade_date": target_trade_date.isoformat(),
        **counts,
        "planned_requests": len(selected),
        "selected_symbols": selected,
        "details": details,
    }
