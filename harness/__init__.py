"""Local evaluation harness (Role 2 runner + Role 3 checkers) for HSExAvito hackathon."""

from harness.catalog import discover_catalog
from harness.checkers import CheckResult, check_answer
from harness.report import run_autonomous_pipeline
from harness.runner import BatchEvaluation, ProblemRunner, RunResult, VersionEvaluation

__all__ = [
    "CheckResult",
    "check_answer",
    "discover_catalog",
    "run_autonomous_pipeline",
    "ProblemRunner",
    "RunResult",
    "VersionEvaluation",
    "BatchEvaluation",
]
