"""Profile-aware replay and source binding for confirmed counterexamples."""

from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from harness.confirmation import Confirmation, confirm_with_runner
from harness.run_budget import within
from harness.runner import ProblemRunner
from harness.strategies.isolated_worker import IsolatedWorker
from harness.strategies.token_budget import TokenBudget

REPLAY_FORMAT = 1


def fingerprint(directory: Path, sources: list[Path]) -> str:
    digest = sha256()
    for path in sorted([*sources, *(directory / name for name in ("statement.md", "profile.json", "rehearsal.json"))]):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(sha256(path.read_bytes()).digest() if path.is_file() else bytes(32))
    return digest.hexdigest()


def replay_candidate(manifest: Path, seconds: float) -> Confirmation:
    from harness.report import _resolve_profile

    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record.get("format") != REPLAY_FORMAT:
        raise ValueError("Unsupported replay manifest format")
    data = manifest.with_suffix(".in").read_bytes()
    if sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("Replay input hash does not match the manifest")
    pid = record["problem"]
    root = Path(record["problems_dir"])
    directory = root / pid
    runner = ProblemRunner(root, Path(record["cache"]), compiler=record["compiler"],
                           allow_mle=record.get("allow_mle", False))
    reference, variants = runner.discover_solutions(pid)
    if fingerprint(directory, [reference.source_path, *(v.source_path for v in variants)]) != record["fingerprint"]:
        raise ValueError("Replay task sources do not match the manifest")
    statement = directory / "statement.md"
    text = statement.read_text(encoding="utf-8-sig") if statement.is_file() else ""
    replies = record["profile_replies"]
    deadline = monotonic() + seconds
    with within(deadline):
        profile, errors = _resolve_profile(
            pid, directory, root, reference.source_path.read_text(encoding="utf-8-sig"), text, runner,
            mode="full" if replies else "zero-llm", budget=TokenBudget(total_limit=0),
            worker=IsolatedWorker(), deadline=deadline, bootstrap_replies={pid: replies} if replies else None,
        )
        if errors or profile.source != record["profile_source"] or profile.answer_kind != record["answer_kind"]:
            return Confirmation(None, "Could not restore the original profile: " + "; ".join(errors))
        return confirm_with_runner(runner, profile, data, record["version"], record["verdict"],
                                   deadline=deadline, max_trials=0)
