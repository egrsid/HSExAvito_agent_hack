"""Trusted profiles for the five statements bundled with the open final."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation, localcontext
from functools import partial
from hashlib import sha256
from heapq import heappop, heappush
from itertools import combinations
from pathlib import Path

from harness.checkers import CheckResult
from harness.input_schema import Field, InputSchema, Repeat
from harness.task_profile import (
    OutputControl,
    ProfileControls,
    ProfileUncertain,
    TaskProfile,
    sample_controls,
    validate_batch_locally,
)

_STATEMENTS = {
    "1": "a5e55563555941cc0d2c1609932e2db880efad778ff9deb1af5152cbf7881d16",
    "2": "8ff8094f1c18f71d0f9a6866949362c95793ee86462dbb3623dda008f16fa3ca",
    "3": "006647304501490ed969188bdb133f075634f216c40e24f04bc9e4d249a7eaf5",
    "4": "c0bd3ec6d3dcdd84b71eba7e8a34a648328e7893a869075ad06f9ba60e16dbec",
    "5": "8f1b1f80d35e534ffb6a61761122234f14aa8a664dbd9c9f2660a3ed37b5f491",
}
_SORT = InputSchema((Field("N", 0, 10**6), Repeat("N", (Field("element", -10**9, 10**9),))))
_SEGMENTS = InputSchema((
    Field("t", 1, 10**4),
    Repeat("t", (
        Field("n", 2, 200_000),
        Repeat("n", (Field("element", 0, (1 << 18) - 1),)),
    ), sum_max=(("n", 200_000),)),
))
_INTEGER = re.compile(rb"[+-]?[0-9]+")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_EPS = Decimal("0.000001")
_MAX_OVERLAP_PAIRS = 1_000_000
_INVALID_CONTROLS = {
    "1": b"2\n1\n",
    "2": b"3\n0 0\n0 0\n1 1\n",
    "3": b"3 1\n1 0 2 2 B\n2 1 null null R\n3 2 null null R\n",
    "4": b"2 1 1\n0 0 0 1 1 2\n0 0 1 1 1 3\n",
    "5": b"1\n2\n0 262144\n",
}


def _integer(token: bytes) -> int:
    if not _INTEGER.fullmatch(token):
        raise ValueError(f"Expected an integer, got {token[:40]!r}")
    return int(token)


def _validate_sort(data: bytes) -> None:
    lines = data.rstrip().splitlines()
    if not lines or len(lines[0].split()) != 1 or len(lines) > 2:
        raise ValueError("Expected a size line followed by an array line")
    _SORT.validate(data)


def _points(data: bytes) -> list[tuple[int, int]]:
    n, *coords = map(_integer, data.split())
    if not 3 <= n <= 1200 or len(coords) != 2 * n:
        raise ValueError("Expected 3 to 1200 points with two coordinates each")
    if any(abs(coordinate) > 10_000 for coordinate in coords):
        raise ValueError("Point coordinate outside [-10000, 10000]")
    points = list(zip(coords[::2], coords[1::2]))
    if len(set(points)) != n:
        raise ValueError("Tower locations must be distinct")
    return points


def _validate_tree(data: bytes) -> None:
    tokens = data.split()
    if not tokens:
        raise ValueError("Missing tree size")
    n = _integer(tokens[0])
    if not 0 <= n <= 100_000 or len(tokens) != (2 + 5 * n if n else 1):
        raise ValueError("Tree size or number of vertex fields is invalid")
    if n == 0:
        return
    root = _integer(tokens[1])
    if not 1 <= root <= n:
        raise ValueError("Root outside vertex range")
    children: dict[int, tuple[int, ...]] = {}
    has_parent: set[int] = set()
    for i in range(2, len(tokens), 5):
        v, key, left, right, color = tokens[i:i + 5]
        vertex = _integer(v)
        value = _integer(key)
        if not -(1 << 63) <= value < 1 << 63:
            raise ProfileUncertain("Key is outside the reference's signed 64-bit range")
        if vertex in children or not 1 <= vertex <= n or color not in {b"B", b"R"}:
            raise ValueError("Invalid vertex number or color")
        row = tuple(_integer(child) for child in (left, right) if child != b"null")
        for child in row:
            if not 1 <= child <= n or child == root or child in has_parent:
                raise ValueError("A child is outside the tree or has more than one parent")
            has_parent.add(child)
        children[vertex] = row

    stack = [root]
    reached = 0
    while stack:
        reached += 1
        stack.extend(children[stack.pop()])
    if reached != n:
        raise ValueError("The root does not reach all vertices")


Block = tuple[int, int, int, int, int, int]


def _blocks(data: bytes) -> tuple[int, int, list[Block]]:
    n, width, length, *coords = map(_integer, data.split())
    if not (1 <= n <= 100_000 and 1 <= width <= 10_000 and 1 <= length <= 10_000):
        raise ValueError("Block count or field size outside the allowed range")
    if len(coords) != 6 * n:
        raise ValueError("Expected six coordinates per block")
    blocks = list(zip(*(coords[i::6] for i in range(6))))
    for x1, y1, z1, x2, y2, z2 in blocks:
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= length and 0 <= z1 < z2 <= 10**9):
            raise ValueError("Invalid block coordinates")
    return width, length, blocks


def _sweep_axis(blocks: list[Block]) -> tuple[int, list[Block]]:
    # Count interval overlaps cheaply to prefer the axis with the fewest possible pairs.
    best_axis = 0
    best_order = sorted(blocks)
    best_count = _MAX_OVERLAP_PAIRS + 1
    for axis in range(3):
        order = best_order if axis == 0 else sorted(blocks, key=lambda b: b[axis])
        active: list[int] = []
        count = 0
        for block in order:
            while active and active[0] <= block[axis]:
                heappop(active)
            count += len(active)
            if count >= best_count:
                break
            heappush(active, block[axis + 3])
        else:
            best_axis, best_order, best_count = axis, order, count
            if count == 0:
                break
    return best_axis, best_order


def _validate_blocks(data: bytes) -> None:
    _, _, blocks = _blocks(data)
    axis, order = _sweep_axis(blocks)
    other, third = (axis + 1) % 3, (axis + 2) % 3
    active: list[tuple[int, int, Block]] = []
    comparisons = 0
    for index, block in enumerate(order):
        while active and active[0][0] <= block[axis]:
            heappop(active)
        for _, _, previous in active:
            comparisons += 1
            if comparisons > _MAX_OVERLAP_PAIRS:
                raise ProfileUncertain("Block non-intersection was not proved within the validation budget")
            if (block[other] < previous[other + 3] and previous[other] < block[other + 3]
                    and block[third] < previous[third + 3] and previous[third] < block[third + 3]):
                raise ValueError("Two blocks overlap in their interiors")
        heappush(active, (block[axis + 3], index, block))


def _integer_answer(
    input_text: str, reference: str, candidate: str, *, lo: int, hi: int,
) -> CheckResult:
    count = int(input_text.split(maxsplit=1)[0])

    def parse(output: str) -> list[int]:
        tokens = output.encode("ascii").split()
        if len(tokens) != count:
            raise ValueError(f"Expected {count} integers")
        values = list(map(_integer, tokens))
        if any(not lo <= value <= hi for value in values):
            raise ValueError("An answer value is outside the possible range")
        return values

    try:
        expected = parse(reference)
    except ValueError as exc:
        return CheckResult(False, "CHECKER_ERROR", f"Invalid reference output: {exc}")
    try:
        actual = parse(candidate)
    except ValueError as exc:
        return CheckResult(False, "WA", str(exc))
    match = actual == expected
    return CheckResult(match, "OK" if match else "WA", "Integer answers match" if match else "Wrong integer answer")


def _tree_answer(input_text: str, reference: str, candidate: str) -> CheckResult:
    expected = reference.split()
    if expected not in (["YES"], ["NO"]):
        return CheckResult(False, "CHECKER_ERROR", "Reference must output YES or NO")
    match = candidate.split() == expected
    return CheckResult(match, "OK" if match else "WA", f"Expected {expected[0]}")


def _radio_answer(input_text: str, reference: str, candidate: str) -> CheckResult:
    points = _points(input_text.encode("utf-8"))

    def power(token: str) -> Decimal:
        if not _DECIMAL.fullmatch(token):
            raise ValueError("Expected a finite decimal power")
        value = Decimal(token)
        if not 0 <= value <= 20_000:
            raise ValueError("Power outside the possible range")
        return value

    expected = reference.split(maxsplit=1)
    try:
        optimum = power(expected[0])
    except (IndexError, InvalidOperation, ValueError) as exc:
        return CheckResult(False, "CHECKER_ERROR", f"Invalid reference power: {exc}")
    tokens = candidate.split()
    if len(tokens) != len(points) + 1:
        return CheckResult(False, "WA", "Expected the power and one frequency per tower")
    try:
        actual = power(tokens[0])
        frequencies = [_integer(token.encode("ascii")) for token in tokens[1:]]
    except (InvalidOperation, ValueError) as exc:
        return CheckResult(False, "WA", str(exc))
    if any(color not in (1, 2) for color in frequencies):
        return CheckResult(False, "WA", "Frequencies must be 1 or 2")
    with localcontext() as ctx:
        ctx.prec = 40
        if abs(optimum - actual) > _EPS:
            return CheckResult(False, "WA", "Power differs from the optimum by more than 1e-6")
        minimum_squared = max(Decimal(0), 2 * actual - 2 * _EPS) ** 2
        for frequency in (1, 2):
            group = (point for point, color in zip(points, frequencies) if color == frequency)
            if any((x - u)**2 + (y - v)**2 < minimum_squared
                   for (x, y), (u, v) in combinations(group, 2)):
                return CheckResult(False, "WA", "Same-frequency towers are too close")
    return CheckResult(True, "OK", "Optimal power and admissible frequencies")


def _roof_answer(input_text: str, reference: str, candidate: str) -> CheckResult:
    width, length, blocks = _blocks(input_text.encode("utf-8"))

    def parse(output: str) -> list[int] | None:
        tokens = output.encode("ascii").split()
        if tokens == [b"NO"]:
            return None
        if len(tokens) < 3 or tokens[0] != b"YES":
            raise ValueError("Expected NO or YES followed by a count and block indices")
        count = _integer(tokens[1])
        ids = list(map(_integer, tokens[2:]))
        if count != len(ids) or len(set(ids)) != count or not all(1 <= i <= len(blocks) for i in ids):
            raise ValueError("Invalid count or block indices")
        return ids

    try:
        expected = parse(reference)
    except ValueError as exc:
        return CheckResult(False, "CHECKER_ERROR", f"Invalid reference output: {exc}")
    try:
        actual = parse(candidate)
    except ValueError as exc:
        return CheckResult(False, "WA", str(exc))
    if actual is None or expected is None:
        match = actual is expected
        return CheckResult(match, "OK" if match else "WA", "Feasibility agrees" if match else "Wrong feasibility")
    if len(actual) != len(expected):
        return CheckResult(False, "WA", "The number of selected blocks is not optimal")
    selected = [blocks[i - 1] for i in actual]
    common_height = max(b[2] for b in selected) < min(b[5] for b in selected)
    total_area = sum((x2 - x1) * (y2 - y1) for x1, y1, _, x2, y2, _ in selected)
    if not common_height or total_area != width * length:
        return CheckResult(False, "WA", "Selected blocks do not cover a layer of positive thickness")
    return CheckResult(True, "OK", "Optimal roof with full coverage")


def load_final_profile(
    task_dir: Path, problem_id: str, statement: str, samples: list[tuple[bytes, str]],
) -> tuple[TaskProfile, ProfileControls] | None:
    if task_dir.parent.name != "problems_final" or task_dir.name != problem_id or problem_id not in _STATEMENTS:
        return None
    fingerprint = sha256(" ".join(statement.split()).encode("utf-8")).hexdigest()
    if fingerprint != _STATEMENTS[problem_id]:
        return None
    validators = {"1": _validate_sort, "2": _points, "3": _validate_tree, "4": _validate_blocks, "5": _SEGMENTS.validate}
    checkers = {
        "1": partial(_integer_answer, lo=-10**9, hi=10**9),
        "2": _radio_answer,
        "3": _tree_answer,
        "4": _roof_answer,
        "5": partial(_integer_answer, lo=0, hi=(1 << 18) - 1),
    }
    validate = validators[problem_id]
    profile = TaskProfile(
        problem_id, validate, checkers[problem_id],
        answer_kind={"2": "float_witness", "4": "multiple"}.get(problem_id, "exact"),
        source="open_final",
        eps=float(_EPS) if problem_id == "2" else None,
        schema={"1": _SORT, "5": _SEGMENTS}.get(problem_id),
        validate_batch=partial(validate_batch_locally, validate=validate),
    )
    inputs = tuple(data for data, _ in samples)
    controls = list(sample_controls(samples))
    if problem_id == "2":
        square = "4\n0 0\n0 1\n1 0\n1 1\n"
        reference = "0.707106781186548\n1 2 2 1\n"
        controls.extend((
            OutputControl(square, reference, "0.707106781186548\n2 1 1 2\n", True),
            OutputControl(square, reference, "0.707106781186548\n1 1 1 2\n", False),
        ))
    elif problem_id == "4":
        layers = "2 1 1\n0 0 0 1 1 1\n0 0 1 1 1 2\n"
        inputs += (layers.encode(),)
        controls.extend((
            OutputControl(layers, "YES\n1\n1\n", "YES\n1\n2\n", True),
            OutputControl(layers, "YES\n1\n1\n", "YES\n1\n3\n", False),
        ))
    return profile, ProfileControls(inputs, (b"", _INVALID_CONTROLS[problem_id]), tuple(controls))
