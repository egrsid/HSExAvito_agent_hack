"""Confirm and shorten an observed counterexample before it is stored."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from time import monotonic
from typing import Any

from harness.input_gate import InputBudgetExceeded, validate_candidate
from harness.runner.runner import BatchEvaluation, ProblemRunner
from harness.task_profile import TaskProfile

Evaluator = Callable[[bytes, str, float | None], BatchEvaluation]
_INTEGER_TOKEN = re.compile(rb"(?<!\S)[+-]?[0-9]{1,25}(?!\S)")
_STRUCTURED_REDUCTION_LIMIT = 256 * 1024


@dataclass(frozen=True)
class Confirmation:
    data: bytes | None
    reason: str
    attempts: int = 0
    status: str = "UNCONFIRMED"


def _failure_status(verdict: str) -> str:
    if verdict in {"INVALID_INPUT", "SKIPPED_BUDGET"}:
        return verdict
    if verdict in {"COMPILE_ERROR", "LAUNCH_ERROR", "ENVIRONMENT_ERROR"}:
        return "ENVIRONMENT_ERROR"
    return "UNCONFIRMED"


def _reductions(profile: TaskProfile, data: bytes) -> Iterator[bytes]:
    if profile.schema is not None and len(data) <= _STRUCTURED_REDUCTION_LIMIT:
        yield from profile.schema.reductions(data)
    else:
        # The validator decides whether a line is optional or structurally required.
        for line in re.finditer(rb"[^\n]+(?:\n|$)", data):
            yield data[:line.start()] + data[line.end():]
    for token in _INTEGER_TOKEN.finditer(data):
        old = int(token.group())
        half = (abs(old) // 2) * (-1 if old < 0 else 1)
        for value in dict.fromkeys((0, 1, -1, half)):
            if abs(value) < abs(old):
                yield data[:token.start()] + str(value).encode() + data[token.end():]


def confirm_counterexample(
    profile: TaskProfile,
    data: bytes,
    version_id: str,
    verdict: str,
    evaluate: Evaluator,
    *,
    deadline: float | None = None,
    max_trials: int = 24,
    trace: list[dict[str, Any]] | None = None,
) -> Confirmation:
    """Return reproducible bytes, or leave the version open with a concrete reason.

    ``evaluate(data, version_id, deadline)`` must rerun the reference and selected
    version. Its TLE result must already include the runner's repeated measurement
    and margin checks. The caller owns persistence and report updates.
    """
    if verdict not in {"WA", "RE", "TLE"}:
        return Confirmation(None, f"Unsupported confirmation verdict {verdict}")
    # A witness checker may be incomplete. The repeat must then supply objective evidence.
    issue = profile.confirmation_issue(verdict, objective_mismatch=True)
    if issue is not None:
        return Confirmation(None, issue)

    attempts = 0

    def expired() -> bool:
        return deadline is not None and monotonic() >= deadline

    def verify(candidate: bytes) -> Confirmation | None:
        nonlocal attempts

        record: dict[str, Any] | None = None

        def failure(status: str, reason: str) -> Confirmation:
            if record is not None:
                if record["validation"] == "PENDING":
                    record["validation"] = status
                record.update(status=status, reason=reason)
            return Confirmation(None, reason, attempts, status)

        def budget_failure() -> Confirmation:
            return failure("SKIPPED_BUDGET", "Confirmation deadline exceeded")

        if expired():
            return budget_failure()
        attempts += 1
        if trace is not None:
            record = {"input_sha256": sha256(candidate).hexdigest(), "validation": "PENDING"}
            trace.append(record)
        try:
            validate_candidate(candidate, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
        except InputBudgetExceeded as exc:
            return failure("SKIPPED_BUDGET", str(exc))
        except ValueError as exc:
            return failure("INVALID_INPUT", str(exc))
        except Exception as exc:
            return failure("VALIDATOR_ERROR", str(exc) or type(exc).__name__)
        if record is not None:
            record["validation"] = "OK"
        if expired():
            return budget_failure()
        try:
            result = evaluate(candidate, version_id, deadline)
        except (OSError, RuntimeError, ValueError) as exc:
            return failure("ENVIRONMENT_ERROR", str(exc) or type(exc).__name__)
        if record is not None:
            record["evaluation"] = result.to_dict()
        if expired():
            return budget_failure()
        if result.problem_id != profile.problem_id or result.input_bytes != len(candidate):
            return failure("ENVIRONMENT_ERROR", "Evaluation does not match the problem profile or input")
        if result.reference.verdict != "OK":
            reference = result.reference
            return failure(_failure_status(reference.verdict), f"Reference {reference.verdict}: {reference.reason}")
        observed = next((version for version in result.versions if version.version_id == version_id), None)
        if observed is None:
            return failure("ENVIRONMENT_ERROR", f"Version {version_id} was not evaluated")
        if observed.verdict != verdict or not observed.is_hack:
            return failure(_failure_status(observed.verdict),
                           f"Expected confirmed {verdict}, got {observed.verdict}: {observed.reason}")
        issue = profile.confirmation_issue(verdict, objective_mismatch=observed.is_tier1_objective)
        if issue is not None:
            return failure("UNCONFIRMED", issue)
        if record is not None:
            record["status"] = "MATCHED"
        return None

    failure = verify(data)
    if failure is not None:
        return failure
    if verdict == "TLE":
        return Confirmation(data, "Reproduced calibrated TLE", attempts, "CONFIRMED")
    failure = verify(data)
    if failure is not None:
        return failure

    best = data
    seen = {sha256(data).digest()}
    remaining = max_trials
    while remaining > 0 and not expired():
        # Start a fresh pass after each accepted change to repair counters against the new input.
        for candidate in chain((best.rstrip() + b"\n",), _reductions(profile, best)):
            if remaining <= 0 or expired():
                break
            if len(candidate) >= len(best):
                continue
            digest = sha256(candidate).digest()
            if digest in seen:
                continue
            remaining -= 1
            seen.add(digest)
            if verify(candidate) is None and verify(candidate) is None:
                best = candidate
                break
        else:
            break
        if remaining <= 0 or expired():
            break

    return Confirmation(best, f"Reproduced {verdict}; shortened from {len(data)} to {len(best)} bytes", attempts, "CONFIRMED")


def confirm_with_runner(
    runner: ProblemRunner,
    profile: TaskProfile,
    data: bytes,
    version_id: str,
    verdict: str,
    *,
    deadline: float | None = None,
    max_trials: int = 24,
    trace: list[dict[str, Any]] | None = None,
) -> Confirmation:
    """Replay using the given profile and the runner's usual resource calibration."""
    def evaluate(candidate: bytes, version: str, current_deadline: float | None) -> BatchEvaluation:
        return runner.evaluate_input(
            profile.problem_id, candidate, input_name=f"confirm:{version}", versions=[version],
            checker=profile.checker, validate=profile.validate, deadline=current_deadline,
        )

    return confirm_counterexample(
        profile, data, version_id, verdict, evaluate, deadline=deadline, max_trials=max_trials, trace=trace,
    )


def main() -> int:
    """Replay one saved candidate against a checked task profile."""
    import argparse
    import json
    from pathlib import Path
    from platform import platform

    from harness.task_profile import load_declarative_profile, self_check

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("problems", type=Path)
    parser.add_argument("version")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--verdict", choices=("WA", "RE", "TLE"), default="WA")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--compiler", help="C++ compiler executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    problem, separator, version = args.version.partition("-")
    if not separator or not version or not problem.isalnum() or not version.isalnum():
        parser.error("version must have the form problem-version")
    if not 0 < args.seconds < float("inf"):
        parser.error("--seconds must be finite and positive")

    deadline = monotonic() + args.seconds
    digest = None
    trace: list[dict[str, Any]] = []
    profile_source = None
    try:
        data = args.candidate.read_bytes()
        digest = sha256(data).hexdigest()
        loaded = load_declarative_profile(args.problems / problem, problem)
        if loaded is None:
            result = Confirmation(None, "Task profile is missing", status="ENVIRONMENT_ERROR")
        else:
            profile, controls = loaded
            profile_source = profile.source
            issues = self_check(profile, controls, deadline=deadline)
            if monotonic() >= deadline:
                result = Confirmation(None, "Profile check deadline exceeded", status="SKIPPED_BUDGET")
            elif issues:
                result = Confirmation(None, "; ".join(issues), status="VALIDATOR_ERROR")
            else:
                runner = ProblemRunner(problems_dir=args.problems, compiler=args.compiler)
                result = confirm_with_runner(
                    runner, profile, data, args.version, args.verdict, deadline=deadline, trace=trace,
                )
        if result.data is not None:
            args.output.write_bytes(result.data)
    except (OSError, ValueError, RuntimeError) as exc:
        result = Confirmation(None, str(exc), status="ENVIRONMENT_ERROR")
    print(json.dumps({
        "version_id": args.version,
        "input_sha256": digest,
        "verdict": args.verdict,
        "environment": platform(),
        "profile_source": profile_source,
        "replays": trace,
        "status": result.status,
        "reason": result.reason,
        "attempts": result.attempts,
        "confirmed_sha256": sha256(result.data).hexdigest() if result.data is not None else None,
        "output": str(args.output) if result.data is not None else None,
    }, ensure_ascii=False))
    return 0 if result.status == "CONFIRMED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
