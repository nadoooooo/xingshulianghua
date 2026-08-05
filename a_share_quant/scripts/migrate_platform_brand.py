import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant_app import (
    DATABASE_DISPLAY_NAME,
    DEFAULT_REPORT_TITLE,
    PLATFORM_NAME,
    ensure_platform_metadata,
)


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "quant_data.sqlite"
LEGACY_BRANDS = {
    "A股自用量化信号报告": DEFAULT_REPORT_TITLE,
    "A股量化控制台": PLATFORM_NAME,
    "A 股量化控制台": PLATFORM_NAME,
}


def _replace_branding(value):
    if isinstance(value, dict):
        return {key: _replace_branding(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_branding(item) for item in value]
    if isinstance(value, str):
        result = value
        for old, new in LEGACY_BRANDS.items():
            result = result.replace(old, new)
        return result
    return value


def _migrate_json_text(raw_text: str) -> tuple[str, bool]:
    try:
        parsed = json.loads(raw_text)
    except Exception:
        replaced = _replace_branding(str(raw_text or ""))
        return replaced, replaced != raw_text
    replaced = _replace_branding(parsed)
    if replaced == parsed:
        return raw_text, False
    return json.dumps(replaced, ensure_ascii=False, sort_keys=True, default=str), True


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone() is not None


def _migrate_recommendation_runs(conn: sqlite3.Connection) -> int:
    if not _table_exists(conn, "recommendation_runs"):
        return 0
    changed = 0
    rows = conn.execute(
        "SELECT run_id, config_snapshot, algorithm_config FROM recommendation_runs"
    ).fetchall()
    for run_id, config_snapshot, algorithm_config in rows:
        new_snapshot, snapshot_changed = _migrate_json_text(str(config_snapshot or ""))
        new_algorithm_config, algorithm_changed = _migrate_json_text(str(algorithm_config or ""))
        if not snapshot_changed and not algorithm_changed:
            continue
        if snapshot_changed:
            config_hash = hashlib.sha256(new_snapshot.encode("utf-8")).hexdigest()
            conn.execute(
                """
                UPDATE recommendation_runs
                SET config_snapshot = ?, config_hash = ?, algorithm_config = ?
                WHERE run_id = ?
                """,
                (new_snapshot, config_hash, new_algorithm_config, run_id),
            )
        else:
            conn.execute(
                "UPDATE recommendation_runs SET algorithm_config = ? WHERE run_id = ?",
                (new_algorithm_config, run_id),
            )
        changed += 1
    return changed


def _migrate_backtest_runs(conn: sqlite3.Connection) -> int:
    if not _table_exists(conn, "backtest_runs"):
        return 0
    changed = 0
    rows = conn.execute(
        "SELECT backtest_run_id, config_snapshot FROM backtest_runs"
    ).fetchall()
    for backtest_run_id, config_snapshot in rows:
        new_snapshot, snapshot_changed = _migrate_json_text(str(config_snapshot or ""))
        if not snapshot_changed:
            continue
        config_hash = hashlib.sha256(new_snapshot.encode("utf-8")).hexdigest()
        conn.execute(
            """
            UPDATE backtest_runs
            SET config_snapshot = ?, config_hash = ?
            WHERE backtest_run_id = ?
            """,
            (new_snapshot, config_hash, backtest_run_id),
        )
        changed += 1
    return changed


def _align_report_sync_state(conn: sqlite3.Connection, root: Path) -> int:
    if not _table_exists(conn, "report_sync_state"):
        return 0
    changed = 0
    selected_root = root.resolve()
    rows = conn.execute("SELECT report_path, run_id FROM report_sync_state").fetchall()
    for report_path, run_id in rows:
        path = (selected_root / str(report_path)).resolve()
        try:
            path.relative_to(selected_root)
        except ValueError:
            continue
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        stat = path.stat()
        conn.execute(
            """
            UPDATE report_sync_state
            SET source_mtime_ns = ?, source_size = ?, content_hash = ?, synced_at = datetime('now')
            WHERE report_path = ?
            """,
            (int(stat.st_mtime_ns), int(stat.st_size), content_hash, report_path),
        )
        if _table_exists(conn, "recommendation_runs"):
            run = conn.execute(
                "SELECT config_snapshot FROM recommendation_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run:
                try:
                    snapshot = json.loads(str(run[0] or ""))
                except Exception:
                    snapshot = None
                if isinstance(snapshot, dict) and snapshot.get("source") == "markdown_sync":
                    snapshot["content_hash"] = content_hash
                    conn.execute(
                        """
                        UPDATE recommendation_runs
                        SET config_hash = ?, config_snapshot = ?
                        WHERE run_id = ?
                        """,
                        (
                            content_hash,
                            json.dumps(snapshot, ensure_ascii=False, sort_keys=True),
                            run_id,
                        ),
                    )
        changed += 1
    return changed


def migrate_platform_brand(db_path: Path = DB_PATH, root: Path = ROOT) -> dict:
    if not db_path.exists():
        return {
            "ok": True,
            "platform_name": PLATFORM_NAME,
            "database_display_name": DATABASE_DISPLAY_NAME,
            "database_exists": False,
            "recommendation_runs_updated": 0,
            "backtest_runs_updated": 0,
            "report_sync_states_aligned": 0,
        }
    with sqlite3.connect(db_path) as conn:
        ensure_platform_metadata(conn)
        recommendation_runs_updated = _migrate_recommendation_runs(conn)
        backtest_runs_updated = _migrate_backtest_runs(conn)
        report_sync_states_aligned = _align_report_sync_state(conn, root)
    return {
        "ok": True,
        "platform_name": PLATFORM_NAME,
        "report_title": DEFAULT_REPORT_TITLE,
        "database_display_name": DATABASE_DISPLAY_NAME,
        "database_exists": True,
        "recommendation_runs_updated": recommendation_runs_updated,
        "backtest_runs_updated": backtest_runs_updated,
        "report_sync_states_aligned": report_sync_states_aligned,
    }


if __name__ == "__main__":
    result = migrate_platform_brand()
    for key, value in result.items():
        print(f"{key}={value}")
