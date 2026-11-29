"""Candidate identity shared by general search and the open-final queue."""

from hashlib import sha256
from pathlib import Path


def task_fingerprint(directory: Path, sources: list[Path]) -> str:
    digest = sha256()
    files = [*sources, *(directory / name for name in ("statement.md", "profile.json", "rehearsal.json"))]
    for path in sorted(files):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(sha256(path.read_bytes()).digest() if path.is_file() else bytes(32))
    return digest.hexdigest()


def candidate_record(task: str, version: str, data: bytes, path: Path, *, family: str, seed: int,
                     hypothesis: str, verdict: str) -> dict:
    return {
        "status": "needs_confirmation",
        "task_fingerprint": task,
        "variant_id": version,
        "input_sha256": sha256(data).hexdigest(),
        "input_path": str(path.resolve()),
        "family": family,
        "seed": seed,
        "hypothesis": hypothesis,
        "observed_verdict": verdict,
    }
