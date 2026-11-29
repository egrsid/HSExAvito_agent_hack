"""Generate and measure resource-test families for the six open final versions."""

from __future__ import annotations

import argparse
import json
import platform
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from math import ceil, isfinite, sqrt
from pathlib import Path
from random import Random
from time import monotonic

from harness.input_gate import validate_candidate
from harness.runner import ProblemRunner
from harness.strategies.final_search import _rows
from harness.task_profile import load_declarative_profile, self_check


@dataclass(frozen=True)
class StressFamily:
    problem: str
    name: str
    versions: tuple[str, ...]
    sizes: tuple[int, ...]
    generate: Callable[[int, Random], bytes]


def _radio(n: int, rng: Random, *, jitter: bool) -> bytes:
    if jitter:
        cells = ceil(sqrt(n))
        stride = 20_001 // cells
        points = [(i % cells * stride + rng.randrange(stride) - 10_000,
                   i // cells * stride + rng.randrange(stride) - 10_000) for i in range(n)]
    else:
        points = [(i // 20_001 - 10_000, i % 20_001 - 10_000)
                  for i in rng.sample(range(20_001**2), n)]
    return _rows((n,), *points)


def _roof_area(side: int, rng: Random, *, split: bool) -> bytes:
    if split:
        mid = side // 2
        return _rows((2, side, side), (0, 0, 0, mid, side, 1), (mid, 0, 0, side, side, 1))
    return _rows((1, side, side), (0, 0, 0, side, side, 1))


def _roof_repeated_layers(side: int, rng: Random) -> bytes:
    # Keep the bitmap under the memory limit and revisit it for each layer.
    count = 8
    return _rows((count, side, side), *((0, 0, 2 * i, side, side, 2 * i + 1) for i in range(count)))


def _roof_events(n: int, rng: Random, *, step_order: bool) -> bytes:
    if step_order:
        # Each pair is presented high first, then low. Later insertions still shift many events.
        levels = (n - 1 - i // 2 if i % 2 == 0 else i // 2 for i in range(n))
    else:
        levels = range(n - 1, -1, -1)
    return _rows((n, 1, 1), *((0, 0, 2 * level, 1, 1, 2 * level + 1) for level in levels))


def _merging_roof(n: int, rng: Random, *, outside_in: bool) -> bytes:
    # At each transition, one merged block replaces two cells without losing coverage.
    # Variant 4-5 copies the entire active set every time its size improves.
    height = 7
    pairs = n // 3
    width = 2 * (pairs // height)
    rows = []
    if outside_in:
        order = (pairs - 1 - i // 2 if i % 2 == 0 else i // 2 for i in range(pairs))
    else:
        order = range(pairs - 1, -1, -1)
    for pair in order:
        column, y = divmod(pair, height)
        x, z = 2 * column, pair + 1
        rows.extend((
            (x, y, z, x + 2, y + 1, pairs + 1),
            (x, y, 0, x + 1, y + 1, z),
            (x + 1, y, 0, x + 2, y + 1, z),
        ))
    return _rows((n, width, height), *rows)


def _array(items: Sequence[int]) -> bytes:
    return _rows((1,), (len(items),), items)


def _monotone(n: int, rng: Random, *, reverse: bool) -> bytes:
    return _array(range(n, 0, -1) if reverse else range(1, n + 1))


_MAX_VALUE = (1 << 18) - 1


def _alternating_peaks(n: int, rng: Random) -> bytes:
    # The only complementary XOR-prefix pairs are adjacent, so no permitted subarray attains MAX_VALUE.
    prefixes = [i // 2 if i % 2 == 0 else _MAX_VALUE ^ (i // 2) for i in range(n + 1)]
    return _array([a ^ b for a, b in zip(prefixes, prefixes[1:])])


def _cpp_priorities(seed: int) -> Iterator[int]:
    # Seed CPython's MT19937 with the same initial state as std::mt19937(seed).
    state = [seed]
    for i in range(1, 624):
        previous = state[-1]
        state.append((1812433253 * (previous ^ (previous >> 30)) + i) & 0xFFFFFFFF)
    rng = Random()
    rng.setstate((3, tuple(state + [624]), None))
    while True:
        value = rng.getrandbits(32)
        yield value if value < 1 << 31 else value - (1 << 32)


def _priority_chain(priorities: list[int], start: int, end: int, *, descending: bool, step: int) -> list[int]:
    tails: list[int] = []
    tail_positions: list[int] = []
    previous_positions: dict[int, int] = {}
    for position in range(start, end, step):
        priority = -priorities[position] if descending else priorities[position]
        length = bisect_left(tails, priority)
        previous_positions[position] = tail_positions[length - 1] if length else -1
        if length == len(tails):
            tails.append(priority)
            tail_positions.append(position)
        else:
            tails[length] = priority
            tail_positions[length] = position
    chain = []
    position = tail_positions[-1] if tail_positions else -1
    while position != -1:
        chain.append(position)
        position = previous_positions[position]
    return chain


def _encode_peaks(prefixes: list[int], positions: list[int], first_key: int) -> bytes:
    # Keep peaks nonadjacent so each complementary pair remains isolated.
    previous = -2
    key = first_key
    for position in sorted(positions):
        if position == previous + 1:
            continue
        prefixes[position] = key
        prefixes[position + 1] = key ^ _MAX_VALUE
        previous = position
        key += 1
    return _array([a ^ b for a, b in zip(prefixes, prefixes[1:])])


def _priority_peaks(n: int, rng: Random, *, left: bool) -> bytes:
    # Variant 5-2 breaks equal maxima using signed std::mt19937(777) priorities.
    # Order these priorities so that ties still pick a boundary peak.
    source = _cpp_priorities(777)
    priorities = [next(source) for _ in range(n)]
    start, end = (0, n // 2) if left else ((n // 2 + 1) // 2 * 2, n)
    chain = _priority_chain(priorities, start, end, descending=left, step=2)
    return _encode_peaks([i % 4096 for i in range(n + 1)], chain, 4096)


def _two_sided_priority_peaks(n: int, rng: Random, *, narrow: bool) -> bytes:
    source = _cpp_priorities(777)
    priorities = [next(source) for _ in range(n)]
    width = n // (3 if narrow else 2)
    chain = _priority_chain(priorities, 0, width, descending=True, step=1)
    chain.extend(_priority_chain(priorities, n - width, n, descending=False, step=1))
    # Random lower prefix states spread the trie across more nodes. Reserve one
    # disjoint low prefix per complementary peak.
    first_key = (1 << 17) - len(chain)
    prefixes = [rng.randrange(first_key) for _ in range(n + 1)]
    return _encode_peaks(prefixes, chain, first_key)


def _spaced_peaks(n: int, rng: Random) -> bytes:
    positions = list(range(0, n, 3))
    first_key = (1 << 17) - len(positions)
    prefixes = [rng.randrange(first_key) for _ in range(n + 1)]
    return _encode_peaks(prefixes, positions, first_key)


def _sparse_masks(n: int, rng: Random, *, alternate: bool) -> bytes:
    # Across the central maximum, nonempty left and right prefixes have different
    # low two bits. MAX is unattainable, so the query cannot stop after finding it.
    middle = (n - 1) // 2
    if alternate:
        values = [rng.randrange(1 << 15) << 2 for _ in range(n)]
    else:
        values = [((i & 32767) ^ ((i + 1) & 32767)) << 2 for i in range(n)]
    values[middle - 1] |= 1
    values[middle] = (1 << 17) | 3
    values[middle + 1] |= 2
    return _array(values)


_RADIO_SIZES = (300, 600, 900, 1200)
_AREA_SIZES = (1000, 3000, 6000, 10000)
_EVENT_SIZES = (10000, 30000, 60000, 100000)
_MERGE_SIZES = (10500, 31500, 63000, 99981)
_ARRAY_SIZES = (20000, 80000, 140000, 200000)
_MASK_SIZES = (4000, 16000, 64000, 200000)
FAMILIES = (
    StressFamily("4", "whole-large-slab", ("4-4",), _AREA_SIZES, partial(_roof_area, split=False)),
    StressFamily("4", "split-large-slab", ("4-4",), _AREA_SIZES, partial(_roof_area, split=True)),
    StressFamily("4", "repeated-large-slabs", ("4-4",), (1000, 2000, 3000, 4500), _roof_repeated_layers),
    StressFamily("4", "descending-events", ("4-5",), _EVENT_SIZES, partial(_roof_events, step_order=False)),
    StressFamily("4", "outside-in-events", ("4-5",), _EVENT_SIZES, partial(_roof_events, step_order=True)),
    StressFamily("4", "merging-layer-cells", ("4-5",), _MERGE_SIZES, partial(_merging_roof, outside_in=False)),
    StressFamily("4", "outside-in-layer-merges", ("4-5",), _MERGE_SIZES, partial(_merging_roof, outside_in=True)),
    StressFamily("2", "uniform-points", ("2-5",), _RADIO_SIZES, partial(_radio, jitter=False)),
    StressFamily("2", "jittered-grid", ("2-5",), _RADIO_SIZES, partial(_radio, jitter=True)),
    StressFamily("5", "ascending-array", ("5-1", "5-2"), _ARRAY_SIZES, partial(_monotone, reverse=False)),
    StressFamily("5", "descending-array", ("5-1", "5-2"), _ARRAY_SIZES, partial(_monotone, reverse=True)),
    StressFamily("5", "alternating-prefix-peaks", ("5-1",), _ARRAY_SIZES, _alternating_peaks),
    StressFamily("5", "spaced-prefix-peaks", ("5-1",), _ARRAY_SIZES, _spaced_peaks),
    StressFamily("5", "priority-peaks-left", ("5-2",), _ARRAY_SIZES, partial(_priority_peaks, left=True)),
    StressFamily("5", "priority-peaks-right", ("5-1", "5-2"), _ARRAY_SIZES, partial(_priority_peaks, left=False)),
    StressFamily("5", "two-sided-peaks-thirds", ("5-2",), _ARRAY_SIZES, partial(_two_sided_priority_peaks, narrow=True)),
    StressFamily("5", "two-sided-peaks-halves", ("5-2",), _ARRAY_SIZES, partial(_two_sided_priority_peaks, narrow=False)),
    StressFamily("5", "sparse-mask-prefix-walk", ("5-3",), _MASK_SIZES, partial(_sparse_masks, alternate=False)),
    StressFamily("5", "sparse-mask-random-prefixes", ("5-3",), _MASK_SIZES, partial(_sparse_masks, alternate=True)),
)
VERSIONS = tuple(sorted({version for family in FAMILIES for version in family.versions}))


def _shortlist(rows: list[dict], versions: tuple[str, ...]) -> dict[str, list[dict]]:
    selection: dict[str, list[dict]] = {}
    for version in versions:
        candidates = []
        for row in rows:
            evaluation = row.get("evaluation", {})
            if evaluation.get("reference", {}).get("verdict") != "OK":
                continue
            for observed in evaluation["versions"]:
                verdict = observed["verdict"]
                if observed["version_id"] != version or verdict not in {"TLE", "TLE_UNCONFIRMED", "MLE"}:
                    continue
                if verdict == "TLE" and observed["is_hack"]:
                    strength = 0
                else:
                    strength = 1 if verdict == "MLE" else 2
                candidates.append((strength, row, observed))

        candidates.sort(key=lambda item: (
            item[0], -item[1]["size"] if item[2]["verdict"] == "MLE" else item[1]["bytes"], item[1]["family"],
        ))
        selected_families = set()
        selected = []
        for _, row, observed in candidates:
            if row["family"] in selected_families:
                continue
            selected_families.add(row["family"])
            selected.append({
                **{key: row[key] for key in ("input", "sha256", "family", "size", "bytes")},
                "verdict": observed["verdict"],
                "reason": observed["reason"],
                "reference_cpu_s": row["evaluation"]["reference"]["cpu_time_s"],
                "version_cpu_s": observed["cpu_time_s"],
            })
            if len(selected) == 2:
                break
        selection[version] = selected
    return selection


def run_matrix(
    problems: Path, work: Path, *, versions: tuple[str, ...] = VERSIONS, seed: int = 27,
    seconds: float = 480.0, compiler: str | None = None, generate_only: bool = False,
    families: tuple[str, ...] = (),
) -> dict:
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive finite time budget")
    if not versions or not set(versions) <= set(VERSIONS):
        raise ValueError("Expected versions from the six resource targets")
    if not set(families) <= {family.name for family in FAMILIES}:
        raise ValueError("Expected known resource-test families")
    selected_families = tuple(
        family for family in FAMILIES
        if set(family.versions).intersection(versions) and (not families or family.name in families)
    )
    if not selected_families:
        raise ValueError("No resource-test families for the requested versions")
    covered = {version for family in selected_families for version in family.versions}
    versions = tuple(v for v in versions if v in covered)
    work.mkdir(parents=True, exist_ok=True)
    runner = ProblemRunner(problems, cache_dir=work / "cache", compiler=compiler)
    profiles = {}
    for problem in sorted({version.split("-")[0] for version in versions}):
        _, known_versions = runner.discover_solutions(problem)
        available = {version.version_id for version in known_versions}
        missing = {version for version in versions if version.startswith(problem + "-")} - available
        if missing:
            raise ValueError(f"Missing target versions: {', '.join(sorted(missing))}")
        loaded = load_declarative_profile(problems / problem, problem)
        if loaded is None or loaded[0].source != "open_final":
            raise ValueError(f"Expected a trusted open-final profile for task {problem}")
        profile, controls = loaded
        errors = self_check(profile, controls)
        if errors:
            raise ValueError(f"Final profile {problem}: {'; '.join(errors)}")
        profiles[problem] = profile

    started = monotonic()
    deadline = started + seconds
    rows: list[dict] = []
    report = {
        "mode": "generate" if generate_only else "measure",
        "seed": seed, "seconds": seconds,
        "system": platform.system(), "architecture": platform.machine(),
        "python": platform.python_version(), "compiler": runner.compiler.compiler,
        "targets": list(versions), "matrix": rows,
    }
    for family in selected_families:
        targets = sorted(set(family.versions).intersection(versions))
        profile = profiles[family.problem]
        for size in family.sizes:
            data = family.generate(size, Random(seed))
            validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            path = Path("cases") / family.problem / f"{family.name}-{size}.in"
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_bytes(data)
            row = {
                "problem": family.problem, "family": family.name, "size": size, "seed": seed,
                "versions": targets, "input": path.as_posix(), "bytes": len(data),
                "sha256": sha256(data).hexdigest(), "status": "generated",
            }
            if not generate_only:
                if monotonic() >= deadline:
                    row["status"] = "skipped_budget"
                else:
                    evaluation = runner.evaluate_input(
                        family.problem, data, input_name=path.name, versions=targets,
                        checker=profile.checker, validate=profile.validate, deadline=deadline,
                    )
                    row.update(status="measured", evaluation=evaluation.to_dict())
            rows.append(row)
        # A separate file keeps the last completed family available if a later measurement is interrupted.
        report["handoff"] = _shortlist(rows, versions)
        report["elapsed_seconds"] = round(monotonic() - started, 3)
        temporary = work / "stress-report.tmp"
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(work / "stress-report.json")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problems", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--version", choices=VERSIONS, action="append")
    parser.add_argument("--family", choices=[family.name for family in FAMILIES], action="append")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--seconds", type=float, default=480.0)
    parser.add_argument("--cxx")
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    try:
        run_matrix(
            args.problems, args.work, versions=tuple(dict.fromkeys(args.version or VERSIONS)),
            seed=args.seed, seconds=args.seconds, compiler=args.cxx, generate_only=args.generate_only,
            families=tuple(args.family or ()),
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.work / "stress-report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
