"""Local evaluation harness (Role 2 runner + Role 3 checkers) for HSExAvito hackathon."""

from harness.checkers import CheckResult, check_answer
from harness.runner import BatchEvaluation, ProblemRunner, RunResult, VersionEvaluation

__all__ = [
    "CheckResult",
    "check_answer",
    "ProblemRunner",
    "RunResult",
    "VersionEvaluation",
    "BatchEvaluation",
]
