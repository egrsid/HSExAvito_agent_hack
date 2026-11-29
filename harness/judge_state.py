"""Confirmed scores and per-file verdicts in the submission journal."""

from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from countertests import database


CONFIRMED_REJECTIONS = frozenset({"INVALID_TEST", "NOT_HACKED", "REJECTED"})


def credited_versions(db: sqlite3.Connection) -> set[str]:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "final_scope" in tables:
        if "final_progress" not in tables:
            return set()
        row = db.execute("SELECT credited FROM final_progress WHERE id = 1").fetchone()
        return set(json.loads(row[0])) if row else set()
    versions = set()
    if "judge_credited" in tables:
        versions.update(version for (version,) in db.execute("SELECT version FROM judge_credited"))
    if "submitted_files" in tables:
        versions.update(version for (version,) in db.execute("""
            SELECT DISTINCT version FROM submitted_files WHERE mode = 'live' AND verdict = 'Засчитано'
        """))
    return versions


def load_known_versions(work_dir: Path) -> set[str]:
    """Read live judge credits, including credits recorded by the v1 journal."""
    path = work_dir / "journal.sqlite3"
    if not path.is_file():
        return set()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return credited_versions(db)


def store_credited(work_dir: Path, versions: Iterable[str]) -> None:
    with database(work_dir) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'final_scope'").fetchone():
            return  # Scoped journals use a complete, timestamped progress snapshot.
        db.execute("CREATE TABLE IF NOT EXISTS judge_credited(version TEXT PRIMARY KEY)")
        db.executemany("INSERT OR IGNORE INTO judge_credited VALUES (?)", ((version,) for version in versions))


def final_progress_snapshot(response: object, expected: Iterable[str]) -> dict:
    expected_ids = set(expected)
    results = response.get("results") if isinstance(response, dict) else None
    if not isinstance(results, dict) or set(results) != expected_ids:
        raise ValueError("Final progress must list exactly the 25 versions of the selected set")
    credited = []
    for version, value in results.items():
        history = value if isinstance(value, list) else [value]
        if any(item is not None and not isinstance(item, str) for item in history):
            raise ValueError(f"Unsupported progress verdict for {version}")
        if any(normalize_verdict(item) == "HACKED" for item in history):
            credited.append(version)
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "credited_versions": sorted(credited),
        "open_versions": sorted(expected_ids - set(credited)),
        "complete": len(credited) == len(expected_ids),
    }


def save_final_progress(work_dir: Path, snapshot: dict) -> None:
    with database(work_dir) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS final_progress(
                id INTEGER PRIMARY KEY CHECK(id = 1), checked_at TEXT NOT NULL, credited TEXT NOT NULL
            )
        """)
        db.execute("INSERT OR REPLACE INTO final_progress VALUES (1, ?, ?)",
                   (snapshot["checked_at"], json.dumps(snapshot["credited_versions"])))


def read_final_progress(work_dir: Path, expected: Iterable[str]) -> dict | None:
    with database(work_dir) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'final_progress'").fetchone()
        row = db.execute("SELECT checked_at, credited FROM final_progress WHERE id = 1").fetchone() if table else None
    if row is None:
        return None
    credited = json.loads(row["credited"])
    open_versions = sorted(set(expected) - set(credited))
    return {"checked_at": row["checked_at"], "credited_versions": credited,
            "open_versions": open_versions, "complete": not open_versions}


def normalize_verdict(verdict: str | None) -> str:
    return verdict.strip().upper() if isinstance(verdict, str) else ""


def submission_state(verdict: str | None, *, credited: bool, confirmed_rejections: frozenset[str]) -> str:
    if credited:
        return "credited"
    if normalize_verdict(verdict) in confirmed_rejections:
        return "rejected_by_judge"
    return "unknown"
