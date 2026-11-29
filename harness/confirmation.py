"""Confirm and shorten an observed counterexample before it is stored."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from time import monotonic

from harness.input_gate import validate_candidate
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
) -> Confirmation:
    """Return reproducible bytes, or leave the version open with a concrete reason.

    ``evaluate(data, version_id, deadline)`` must rerun the reference and selected
    version. Its TLE result must already include the runner's repeated measurement
    and margin checks. The caller owns persistence and report updates.
    """
    if verdict not in {"WA", "RE", "TLE", "MLE"}:
        return Confirmation(None, f"Unsupported confirmation verdict {verdict}")
    # A witness checker may be incomplete. The repeat must then supply objective evidence.
    issue = profile.confirmation_issue(verdict, objective_mismatch=True)
    if issue is not None:
        return Confirmation(None, issue)

    attempts = 0
    evidence = ""

    def expired() -> bool:
        return deadline is not None and monotonic() >= deadline

    def verify(candidate: bytes) -> str | None:
        nonlocal attempts, evidence
        if expired():
            return "Confirmation deadline exceeded"
        attempts += 1
        try:
            validate_candidate(candidate, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            if expired():
                return "Confirmation deadline exceeded"
            result = evaluate(candidate, version_id, deadline)
        except (OSError, RuntimeError, ValueError) as exc:
            return f"Confirmation could not reach a verdict: {exc or type(exc).__name__}"
        if expired():
            return "Confirmation deadline exceeded"
        if result.problem_id != profile.problem_id or result.input_bytes != len(candidate):
            return "Evaluation does not match the problem profile or input"
        if result.reference.verdict != "OK":
            return f"Reference {result.reference.verdict}: {result.reference.reason}"
        observed = next((version for version in result.versions if version.version_id == version_id), None)
        if observed is None:
            return f"Version {version_id} was not evaluated"
        if observed.verdict != verdict or not observed.is_hack:
            return f"Expected confirmed {verdict}, got {observed.verdict}: {observed.reason}"
        evidence = observed.reason
        return profile.confirmation_issue(verdict, objective_mismatch=observed.is_tier1_objective)

    failure = verify(data)
    if failure is not None:
        return Confirmation(None, failure, attempts)
    if verdict == "TLE":
        return Confirmation(data, f"Reproduced calibrated TLE: {evidence}", attempts)
    failure = verify(data)
    if failure is not None:
        return Confirmation(None, failure, attempts)
    if verdict == "MLE":
        return Confirmation(data, f"Reproduced Linux memory-limit failure twice: {evidence}", attempts)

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

    return Confirmation(best, f"Reproduced {verdict}; shortened from {len(data)} to {len(best)} bytes", attempts)


def confirm_with_runner(
    runner: ProblemRunner,
    profile: TaskProfile,
    data: bytes,
    version_id: str,
    verdict: str,
    *,
    deadline: float | None = None,
    max_trials: int = 24,
    observe: Callable[[BatchEvaluation], None] | None = None,
) -> Confirmation:
    """Replay using the given profile and the runner's usual resource calibration."""
    def evaluate(candidate: bytes, version: str, current_deadline: float | None) -> BatchEvaluation:
        result = runner.evaluate_input(
            profile.problem_id, candidate, input_name=f"confirm:{version}", versions=[version],
            checker=profile.checker, validate=profile.validate, deadline=current_deadline,
        )
        if observe is not None:
            observe(result)
        return result

    return confirm_counterexample(
        profile, data, version_id, verdict, evaluate, deadline=deadline, max_trials=max_trials,
    )
