"""Confirm and shorten an observed counterexample before it is stored."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
from time import monotonic

from harness.input_gate import validate_candidate
from harness.runner.runner import BatchEvaluation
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
    if verdict not in {"WA", "RE", "TLE"}:
        return Confirmation(None, f"Unsupported confirmation verdict {verdict}")
    issue = profile.confirmation_issue(verdict)
    if issue is not None:
        return Confirmation(None, issue)

    attempts = 0

    def expired() -> bool:
        return deadline is not None and monotonic() >= deadline

    def verify(candidate: bytes) -> str | None:
        nonlocal attempts
        if expired():
            return "Confirmation deadline exceeded"
        attempts += 1
        try:
            validate_candidate(candidate, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            if expired():
                return "Confirmation deadline exceeded"
            result = evaluate(candidate, version_id, deadline)
        except (OSError, RuntimeError, ValueError) as exc:
            return f"Confirmation could not reach a verdict: {exc}"
        if expired():
            return "Confirmation deadline exceeded"
        if result.reference.verdict != "OK":
            return f"Reference {result.reference.verdict}: {result.reference.reason}"
        observed = next((version for version in result.versions if version.version_id == version_id), None)
        if observed is None:
            return f"Version {version_id} was not evaluated"
        if observed.verdict != verdict or not observed.is_hack:
            return f"Expected confirmed {verdict}, got {observed.verdict}: {observed.reason}"
        return None

    failure = verify(data)
    if failure is not None:
        return Confirmation(None, failure, attempts)
    if verdict == "TLE":
        return Confirmation(data, "Reproduced calibrated TLE", attempts)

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
