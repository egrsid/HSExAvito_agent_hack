"""Shared input limits and local verdict calibration for contest candidates."""

from collections.abc import Callable

MAX_INPUT_BYTES = 15 * 1024 * 1024
CONTEST_PROBLEM_IDS = frozenset(str(task) for task in range(1, 11))


class InputBudgetExceeded(ValueError):
    """The local validator or runner cannot safely process this input."""


def validate_candidate(
    data: bytes, *, validate: Callable[[bytes], None], max_input_bytes: int
) -> None:
    if len(data) > max_input_bytes:
        raise ValueError("input byte limit exceeded")
    if not data.strip():
        raise ValueError("empty input")
    validate(data)


def validate_contest_candidate(problem_id: str | int, data: bytes) -> None:
    from check_answers import validate_input

    validate_candidate(
        data,
        validate=lambda data: validate_input(int(problem_id), data),
        max_input_bytes=MAX_INPUT_BYTES,
    )


def eligible_result(
    kind: str,
    *,
    reference_cpu: float,
    candidate_cpu: float,
    cpu_limit: float,
    wall_timeout_seconds: float | None,
) -> bool:
    if kind != "TLE":
        return kind in {"WA", "RE"}
    hard_timeout = wall_timeout_seconds is not None and wall_timeout_seconds > 2.5 * cpu_limit
    return reference_cpu <= 0.35 * cpu_limit and (candidate_cpu >= 1.8 * cpu_limit or hard_timeout)
