"""Checker registry routing problem IDs to custom or default checkers."""

from __future__ import annotations

from typing import Callable

from harness.checkers.base import CheckResult, check_default_tokens
from harness.checkers.problem3 import check_problem3
from harness.checkers.problem7 import check_problem7

CheckerFn = Callable[[str, str, str], CheckResult]

CUSTOM_CHECKERS: dict[str, CheckerFn] = {
    "3": check_problem3,
    "7": check_problem7,
}


def get_checker(problem_id: str | int) -> CheckerFn:
    """Return the checker function for a problem ID (custom for 3 and 7, token-match otherwise)."""
    return CUSTOM_CHECKERS.get(str(problem_id).strip(), check_default_tokens)


def check_answer(
    problem_id: str | int,
    input_text: str,
    expected_output: str,
    candidate_output: str,
) -> CheckResult:
    """Check candidate_output against input_text and expected_output for problem_id."""
    checker = get_checker(problem_id)
    return checker(input_text, expected_output, candidate_output)


__all__ = [
    "CheckResult",
    "CheckerFn",
    "CUSTOM_CHECKERS",
    "get_checker",
    "check_answer",
    "check_default_tokens",
    "check_problem3",
    "check_problem7",
]
