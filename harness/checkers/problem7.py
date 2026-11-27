"""Checker for Problem 7 (Турнир / Hockey Tournament).

Validates that the candidate output:
1. Is a K x K matrix of integers (K non-empty lines, K integers per line, no extra output).
2. Every cell M[i][j] is in {0, 1, 2}.
3. Main diagonal is all zeros: M[i][i] == 0 for all 0 <= i < K.
4. For every pair i < j, M[i][j] + M[j][i] == 2 (valid match outcome: 2+0, 1+1, or 0+2).
5. Row sums match the input score vector: sum(M[i]) == scores[i] for all 0 <= i < K.
   (Since input scores are non-increasing, teams with equal scores can be in any order
   and still satisfy sum(M[i]) == scores[i] for every row i.)
"""

from __future__ import annotations

from dataclasses import dataclass

from harness.checkers.base import CheckResult


@dataclass(frozen=True)
class Problem7Input:
    k: int
    scores: list[int]


def parse_problem7_input(input_text: str) -> Problem7Input:
    tokens = input_text.split()
    if not tokens:
        raise ValueError("Empty input for Problem 7")

    try:
        k = int(tokens[0])
    except ValueError as exc:
        raise ValueError(f"Invalid K in Problem 7 input: {tokens[0]!r}") from exc

    if k < 1:
        raise ValueError(f"Invalid K={k} (must be >= 1)")

    if len(tokens) != k + 1:
        raise ValueError(f"Expected {k} scores, got {len(tokens) - 1}")

    scores: list[int] = []
    for idx, tok in enumerate(tokens[1:], start=1):
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid score at position {idx}: {tok!r}") from exc
        if not (0 <= val <= 2 * (k - 1)):
            raise ValueError(f"Score {val} at position {idx} out of range 0..{2 * (k - 1)}")
        scores.append(val)

    for i in range(k - 1):
        if scores[i] < scores[i + 1]:
            raise ValueError(
                f"Input scores must be non-increasing, but scores[{i}]={scores[i]} < scores[{i + 1}]={scores[i + 1]}"
            )

    return Problem7Input(k=k, scores=scores)


def check_problem7(
    input_text: str,
    expected_output: str,
    candidate_output: str,
) -> CheckResult:
    """Validate candidate tournament table for Problem 7."""
    del expected_output  # Any valid table matching the input scores is accepted
    try:
        parsed = parse_problem7_input(input_text)
    except ValueError as exc:
        return CheckResult(
            ok=False,
            verdict="CHECKER_ERROR",
            reason=f"Failed to parse input: {exc}",
        )

    k = parsed.k
    lines = [line.strip() for line in candidate_output.splitlines() if line.strip() != ""]
    if len(lines) != k:
        return CheckResult(
            ok=False,
            verdict="WA",
            reason=f"Expected {k} non-empty rows, got {len(lines)}",
            details={"expected_rows": k, "actual_rows": len(lines)},
        )

    matrix: list[list[int]] = []
    for row_idx, line in enumerate(lines):
        parts = line.split()
        if len(parts) != k:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=f"Row {row_idx + 1}: expected {k} values, got {len(parts)}",
                details={"row": row_idx + 1, "expected_cols": k, "actual_cols": len(parts)},
            )
        row: list[int] = []
        for col_idx, tok in enumerate(parts):
            try:
                val = int(tok)
            except ValueError:
                return CheckResult(
                    ok=False,
                    verdict="WA",
                    reason=f"Cell ({row_idx + 1}, {col_idx + 1}): not an integer ({tok!r})",
                    details={"row": row_idx + 1, "col": col_idx + 1},
                )
            if val not in (0, 1, 2):
                return CheckResult(
                    ok=False,
                    verdict="WA",
                    reason=f"Cell ({row_idx + 1}, {col_idx + 1}): value {val} not in {{0, 1, 2}}",
                    details={"row": row_idx + 1, "col": col_idx + 1, "value": val},
                )
            row.append(val)
        matrix.append(row)

    # Check main diagonal
    for i in range(k):
        if matrix[i][i] != 0:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=f"Main diagonal cell ({i + 1}, {i + 1}) is {matrix[i][i]}, expected 0",
                details={"row": i + 1, "col": i + 1, "value": matrix[i][i]},
            )

    # Check symmetry: M[i][j] + M[j][i] == 2 for all i < j
    for i in range(k):
        for j in range(i + 1, k):
            pair_sum = matrix[i][j] + matrix[j][i]
            if pair_sum != 2:
                return CheckResult(
                    ok=False,
                    verdict="WA",
                    reason=(
                        f"Inconsistent match ({i + 1}, {j + 1}): "
                        f"M[{i + 1}][{j + 1}]={matrix[i][j]} and M[{j + 1}][{i + 1}]={matrix[j][i]} "
                        f"(sum={pair_sum}, expected 2)"
                    ),
                    details={
                        "i": i + 1,
                        "j": j + 1,
                        "m_ij": matrix[i][j],
                        "m_ji": matrix[j][i],
                    },
                )

    # Check row sums
    for i in range(k):
        row_sum = sum(matrix[i])
        if row_sum != parsed.scores[i]:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=(
                    f"Row {i + 1} sum is {row_sum}, expected {parsed.scores[i]}"
                ),
                details={
                    "row": i + 1,
                    "actual_sum": row_sum,
                    "expected_sum": parsed.scores[i],
                },
            )

    return CheckResult(
        ok=True,
        verdict="OK",
        reason=f"Valid {k}x{k} tournament table matching scores {parsed.scores}",
    )
