"""Confirmed scores and per-file verdicts in the submission journal."""

from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
import sqlite3

from countertests import database


CONFIRMED_REJECTIONS = frozenset({"INVALID_TEST", "REJECTED"})


def credited_versions(db: sqlite3.Connection) -> set[str]:
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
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
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return credited_versions(db)
    except sqlite3.Error:
        return set()


def store_credited(work_dir: Path, versions: Iterable[str]) -> None:
    with database(work_dir) as db:
        db.execute("CREATE TABLE IF NOT EXISTS judge_credited(version TEXT PRIMARY KEY)")
        db.executemany("INSERT OR IGNORE INTO judge_credited VALUES (?)", ((version,) for version in versions))


def normalize_verdict(verdict: str | None) -> str:
    return verdict.strip().upper() if isinstance(verdict, str) else ""


def submission_state(verdict: str | None, *, credited: bool, confirmed_rejections: frozenset[str]) -> str:
    if credited:
        return "credited"
    if normalize_verdict(verdict) in confirmed_rejections:
        return "rejected_by_judge"
    return "unknown"
