"""Checker for Problem 3 (Файловый менеджер / Fur Manager).

Validates that the candidate output:
1. Consists of exactly k blocks (matching the k target files in the input).
2. In each block i (1-indexed), starts with integer L_i followed by L_i keypress lines.
3. Uses only valid keys: 'down', 'up', 'Alt', or a single lowercase Latin letter 'a'..'z'.
4. Every lowercase letter appears only after an 'Alt' key (within an Alt+prefix sequence),
   and every 'Alt' is followed by at least one lowercase Latin letter.
5. Releasing Alt moves the cursor to the nearest file (minimum 'down' steps, cycling
   modulo N, starting at current position step=0) whose name starts with the typed prefix;
   if current file already matches or no file matches, cursor stays in place.
6. After simulating block i starting from previous file (file 1 for block 1, a_{i-1} for block i),
   the cursor lands exactly on target file a_i.
7. The length L_i equals the optimal length L*_i produced by the reference solution.
"""

from __future__ import annotations

from dataclasses import dataclass

from harness.checkers.base import CheckResult


@dataclass(frozen=True)
class Problem3Input:
    n: int
    names: list[str]
    k: int
    targets: list[int]  # 0-based indices


def parse_problem3_input(input_text: str) -> Problem3Input:
    lines = [line.strip() for line in input_text.splitlines() if line.strip() != ""]
    if not lines:
        raise ValueError("Empty input for Problem 3")

    try:
        n = int(lines[0])
    except ValueError as exc:
        raise ValueError(f"Invalid N in Problem 3 input: {lines[0]!r}") from exc

    if n < 1 or len(lines) < n + 3:
        raise ValueError(
            f"Problem 3 input truncated: N={n}, total non-empty lines={len(lines)}"
        )

    names = lines[1 : n + 1]
    try:
        k = int(lines[n + 1])
    except ValueError as exc:
        raise ValueError(f"Invalid k in Problem 3 input: {lines[n + 1]!r}") from exc

    target_tokens = " ".join(lines[n + 2 :]).split()
    if len(target_tokens) != k:
        raise ValueError(
            f"Expected {k} target file indices, got {len(target_tokens)}"
        )

    targets: list[int] = []
    for tok in target_tokens:
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid target index: {tok!r}") from exc
        if not (1 <= val <= n):
            raise ValueError(f"Target index {val} out of range 1..{n}")
        targets.append(val - 1)

    return Problem3Input(n=n, names=names, k=k, targets=targets)


def _strip_trailing_empty_lines(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def _parse_blocks(output_text: str, k: int) -> tuple[list[tuple[int, list[str]]] | None, str]:
    """Parse k blocks of (L, [key_1, ..., key_L]). Returns (blocks, error_reason)."""
    lines = _strip_trailing_empty_lines(output_text)
    pos = 0
    blocks: list[tuple[int, list[str]]] = []

    for block_idx in range(k):
        if pos >= len(lines):
            return (
                None,
                f"Block {block_idx + 1}/{k}: unexpected end of output (expected length L)",
            )
        raw_len = lines[pos]
        pos += 1
        try:
            length = int(raw_len)
        except ValueError:
            return (
                None,
                f"Block {block_idx + 1}/{k}: expected integer L, got {raw_len!r}",
            )
        if length < 0:
            return (
                None,
                f"Block {block_idx + 1}/{k}: negative keypress count L={length}",
            )
        if pos + length > len(lines):
            available = len(lines) - pos
            return (
                None,
                f"Block {block_idx + 1}/{k}: declared L={length} keys, but only {available} lines remain",
            )
        keys = lines[pos : pos + length]
        pos += length
        blocks.append((length, keys))

    if pos != len(lines):
        return (
            None,
            f"Extra output after {k} blocks: {len(lines) - pos} unexpected trailing line(s) starting with {lines[pos]!r}",
        )

    return blocks, ""


def _apply_alt_prefix(names: list[str], cur: int, prefix: str) -> int:
    n = len(names)
    for step in range(n):
        idx = (cur + step) % n
        if names[idx].startswith(prefix):
            return idx
    return cur


def _simulate_block(
    names: list[str],
    start: int,
    keys: list[str],
    block_num: int,
) -> tuple[int | None, str]:
    """Simulate a single block of keypresses. Returns (final_pos, error_reason)."""
    n = len(names)
    cur = start
    in_alt = False
    prefix_chars: list[str] = []

    def flush_alt() -> tuple[bool, str]:
        nonlocal cur, in_alt, prefix_chars
        if not in_alt:
            return True, ""
        if not prefix_chars:
            return False, f"Block {block_num}: 'Alt' must be followed by at least one lowercase letter"
        cur = _apply_alt_prefix(names, cur, "".join(prefix_chars))
        in_alt = False
        prefix_chars = []
        return True, ""

    for step_idx, key in enumerate(keys, start=1):
        if key == "down":
            ok, err = flush_alt()
            if not ok:
                return None, err
            cur = (cur + 1) % n
        elif key == "up":
            ok, err = flush_alt()
            if not ok:
                return None, err
            cur = (cur - 1) % n
        elif key == "Alt":
            ok, err = flush_alt()
            if not ok:
                return None, err
            in_alt = True
            prefix_chars = []
        elif len(key) == 1 and "a" <= key <= "z":
            if not in_alt:
                return (
                    None,
                    f"Block {block_num}, key {step_idx}: letter {key!r} pressed without preceding 'Alt'",
                )
            prefix_chars.append(key)
        else:
            return (
                None,
                f"Block {block_num}, key {step_idx}: invalid key token {key!r}",
            )

    ok, err = flush_alt()
    if not ok:
        return None, err

    return cur, ""


def check_problem3(
    input_text: str,
    expected_output: str,
    candidate_output: str,
) -> CheckResult:
    """Validate candidate output for Problem 3 using reference output for optimal lengths."""
    try:
        parsed = parse_problem3_input(input_text)
    except ValueError as exc:
        return CheckResult(
            ok=False,
            verdict="CHECKER_ERROR",
            reason=f"Failed to parse input: {exc}",
        )

    ref_blocks, ref_err = _parse_blocks(expected_output, parsed.k)
    if ref_blocks is None:
        return CheckResult(
            ok=False,
            verdict="CHECKER_ERROR",
            reason=f"Reference output failed to parse: {ref_err}",
        )

    # Sanity-verify reference lengths & routes as well.
    ref_cur = 0
    optimal_lengths: list[int] = []
    for i, ((ref_len, ref_keys), target) in enumerate(zip(ref_blocks, parsed.targets), start=1):
        end_pos, sim_err = _simulate_block(parsed.names, ref_cur, ref_keys, i)
        if end_pos is None or end_pos != target:
            return CheckResult(
                ok=False,
                verdict="CHECKER_ERROR",
                reason=(
                    f"Reference output invalid on block {i}: "
                    f"{sim_err or f'ended at {end_pos + 1}, expected {target + 1}'}"
                ),
            )
        optimal_lengths.append(ref_len)
        ref_cur = target

    cand_blocks, cand_err = _parse_blocks(candidate_output, parsed.k)
    if cand_blocks is None:
        return CheckResult(
            ok=False,
            verdict="WA",
            reason=cand_err,
        )

    cur = 0
    for i, ((cand_len, cand_keys), opt_len, target) in enumerate(
        zip(cand_blocks, optimal_lengths, parsed.targets), start=1
    ):
        end_pos, sim_err = _simulate_block(parsed.names, cur, cand_keys, i)
        if end_pos is None:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=sim_err,
                details={"block": i},
            )
        if end_pos != target:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=(
                    f"Block {i}: route from file {cur + 1} ended at file {end_pos + 1} "
                    f"({parsed.names[end_pos]!r}), expected file {target + 1} ({parsed.names[target]!r})"
                ),
                details={
                    "block": i,
                    "start": cur + 1,
                    "expected_target": target + 1,
                    "actual_target": end_pos + 1,
                    "candidate_len": cand_len,
                    "optimal_len": opt_len,
                },
            )
        if cand_len > opt_len:
            return CheckResult(
                ok=False,
                verdict="WA",
                reason=(
                    f"Block {i}: suboptimal length {cand_len} > optimal {opt_len} "
                    f"(from file {cur + 1} to {target + 1})"
                ),
                details={
                    "block": i,
                    "candidate_len": cand_len,
                    "optimal_len": opt_len,
                },
            )
        if cand_len < opt_len:
            return CheckResult(
                ok=False,
                verdict="CHECKER_ERROR",
                reason=(
                    f"Block {i}: candidate found valid shorter route ({cand_len} < reference {opt_len})"
                ),
                details={
                    "block": i,
                    "candidate_len": cand_len,
                    "optimal_len": opt_len,
                },
            )
        cur = target

    return CheckResult(
        ok=True,
        verdict="OK",
        reason=f"Valid optimal route across all {parsed.k} block(s)",
        details={"optimal_lengths": optimal_lengths},
    )
