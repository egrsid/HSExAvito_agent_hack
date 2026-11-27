"""Base types and default token-based answer checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CheckResult:
    """Structured result of checking a candidate output against an input and reference output."""

    ok: bool
    verdict: str  # "OK", "WA", "CHECKER_ERROR"
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def check_default_tokens(
    input_text: str,
    expected_output: str,
    candidate_output: str,
) -> CheckResult:
    """Default competitive-programming token comparison (whitespace-insensitive)."""
    del input_text  # unused for exact token comparison
    exp_tokens = expected_output.split()
    cand_tokens = candidate_output.split()

    if exp_tokens == cand_tokens:
        return CheckResult(ok=True, verdict="OK", reason="Exact token match")

    min_len = min(len(exp_tokens), len(cand_tokens))
    for idx in range(min_len):
        if exp_tokens[idx] != cand_tokens[idx]:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=(
                    f"Token mismatch at index {idx}: "
                    f"expected {exp_tokens[idx]!r}, got {cand_tokens[idx]!r}"
                ),
                details={
                    "mismatch_index": idx,
                    "expected_token": exp_tokens[idx],
                    "candidate_token": cand_tokens[idx],
                    "expected_count": len(exp_tokens),
                    "candidate_count": len(cand_tokens),
                },
            )

    return CheckResult(
        ok=False,
        verdict="WA",
        reason=(
            f"Token count mismatch: expected {len(exp_tokens)} tokens, "
            f"got {len(cand_tokens)} tokens"
        ),
        details={
            "expected_count": len(exp_tokens),
            "candidate_count": len(cand_tokens),
        },
    )
