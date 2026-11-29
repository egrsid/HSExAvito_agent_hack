"""Local WA/RE queue for the explicitly selected five-task open final."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import unified_diff
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import monotonic

from harness.checkers.base import check_default_tokens
from harness.runner import ProblemRunner
from harness.strategies.search_artifacts import candidate_record, task_fingerprint
from harness.task_profile import load_declarative_profile, make_header_witness_checker, self_check


@dataclass(frozen=True)
class FinalCase:
    data: bytes
    family: str
    seed: int


def _rows(*rows) -> bytes:
    return ("\n".join(" ".join(map(str, row)) for row in rows) + "\n").encode("ascii")


def _merge_cases(rng: Random):
    for items in (
        (), (1,), (2, 1), (3, 1, 2), (2, 1, 3, 4), (4, 3, 2, 1), (5, 4, 3, 2, 1),
        (1, 2, 3, 4, 5, 6, 7), (7, 6, 5, 4, 3, 2, 1), (-1, 0, -1), (10**9, -10**9),
    ):
        yield "merge sizes and order", _rows((len(items),), items)
    for size in (6, 7, 8, 9, 15, 16, 17):
        items = [rng.randint(-5, 5) for _ in range(size)]
        yield "uneven merge boundaries", _rows((size,), items)
    for size in (2, 3, 4, 5):
        for items in product((-1, 0, 1), repeat=size):
            yield "small exhaustive arrays", _rows((size,), items)


def _radio_cases(rng: Random):
    patterns = (
        ("collinear", ((0, 0), (1, 0), (2, 0))),
        ("equal-distance cycle", ((0, 0), (1, 0), (1, 1), (0, 1))),
        ("odd cycle", ((0, 0), (2, 0), (1, 2))),
        ("disconnected frequency constraints", ((0, 0), (1, 0), (50, 0), (51, 0), (50, 1))),
        ("diagonal distances", ((-1, -1), (0, 0), (1, 1), (1, 0), (0, 1))),
    )
    for scale in (1, 2, 137):
        for family, points in patterns:
            for offset in (0, -1000):
                rows = [(scale * x + offset, scale * y + offset) for x, y in points]
                rng.shuffle(rows)
                yield family, _rows((len(rows),), *rows)
    # Full coordinate range tests optimal R > 2000 and R > 10000 (up to 10000*sqrt(2) ~= 14142).
    # Placed after small/medium patterns so 2-3 hits portable precision WA instead of ARM64 long-double RE.
    yield "full-range diagonal optimum", _rows((3,), (-10000, -10000), (-10000, -9999), (10000, 10000))
    yield "large-range collinear optimum", _rows((3,), (-10000, 0), (0, 0), (10000, 0))
    grid = list(product(range(-2, 3), repeat=2))
    for size in (3, 4, 5, 7, 9):
        for _ in range(6):
            points = rng.sample(grid, size)
            yield "small distinct-point sets", _rows((size,), *points)


def _tree_cases(rng: Random):
    def tree(children, keys, colors, permute=False):
        ids = list(range(1, len(keys) + 1))
        if permute:
            ids = ids[1:] + ids[:1]
        rows = [(ids[i], keys[i], *(ids[v] if v is not None else "null" for v in edges), colors[i])
                for i, edges in enumerate(children)]
        if permute:
            rng.shuffle(rows)
        return _rows((len(ids), ids[0]), *rows)

    leaf = (None, None)
    yield "empty tree", b"0\n"
    for color in "BR":
        yield "root color", tree([leaf], [0], color)
    for permute in (False, True):
        for keys, colors in (
            ((2, 1, 3), "BBB"), ((2, 1, 3), "BRR"), ((2, 2, 3), "BRR"),
            ((2, 3, 4), "BRR"), ((2, 1, 3), "BBR"),
        ):
            yield "BST order and black height", tree([(1, 2), leaf, leaf], keys, colors, permute)
        balanced = [(1, 2), (3, 4), (5, 6), leaf, leaf, leaf, leaf]
        for keys, colors in (
            ((4, 2, 6, 1, 3, 5, 7), "BRRBBBB"), ((4, 2, 6, 1, 5, 5, 7), "BRRBBBB"),
            ((4, 2, 6, 1, 5, 6, 7), "BRRBBBB"), ((4, 2, 6, 1, 3, 5, 7), "BRRBRBB"),
        ):
            yield "ancestor bounds or red parent", tree(balanced, keys, colors, permute)
    for size in (2, 3, 4, 6, 8):
        for left in (True, False):
            children = [(i + 1, None) if left else (None, i + 1) for i in range(size - 1)] + [leaf]
            keys = list(range(-size, 0))[::-1] if left else list(range(size))
            yield "unbalanced tree", tree(children, keys, "B" + "R" * (size - 1), True)


def _block_cases(rng: Random):
    for width, length in ((1, 1), (2, 2), (3, 2), (4, 3), (7, 1), (100, 3)):
        # Columns have non-overlapping footprints. Within a column use disjoint altitude bands.
        middle = max(1, width // 2)
        xs = sorted({0, middle, width})
        columns = [(left, 0, right, length) for left, right in zip(xs, xs[1:])]
        columns_xy = [(a, b, c, d) for a, c in zip(xs, xs[1:]) for b, d in ((0, 1), (1, length)) if b < d]
        single = (0, 0, 4, width, length, 6)
        for family, rows in (
            ("one full layer", [single]),
            ("shared height and face", [(a, b, 0, c, d, 3) for a, b, c, d in columns]),
            ("different costs by height", [(a, b, 0, c, d, 4) for a, b, c, d in columns_xy] + [single]),
            ("touching without common thickness", [(a, b, 2 * i, c, d, 2 * i + 2)
                                                   for i, (a, b, c, d) in enumerate(columns)]),
            ("staggered starts with positive intersection", [(a, b, i, c, d, i + 3)
                                                              for i, (a, b, c, d) in enumerate(columns)]),
            ("incomplete low layer", [(a, b, 0, c, d, 1) for a, b, c, d in columns_xy[1:]] + [single]),
        ):
            rng.shuffle(rows)
            yield family, _rows((len(rows), width, length), *rows)


def _segment_cases(rng: Random):
    def pack(*arrays):
        return _rows((len(arrays),), *(row for a in arrays for row in ((len(a),), a)))

    special = ((0, 0), (0, 1), (1, 0), (3, 1, 3), (7, 1, 7, 0, 7),
               (2**17, 2**17 - 1), (2**18 - 1, 2**17, 0, 2**18 - 1))
    for items in special:
        yield "bit boundaries and repeated maxima", pack(items)
    yield "several arrays in one run", pack(*special)
    # Long-range bit-cancellation gap (exceeds fixed local window heuristics like j <= i + 7500)
    yield "long-range mask cancellation", pack((196608, 65536) + (0,) * 7500 + (65536,))
    # Symmetric repeated-zero buffers test bounded prefix-XOR bucket eviction (e.g. last-3 slots)
    yield "prefix-xor bucket eviction", pack(
        (131072, 65536, 0, 0, 0, 0, 131072, 65536, 196608, 65536, 131072, 0, 0, 0, 0, 65536, 131072)
    )
    for size in (2, 3, 4, 5):
        arrays = list(product(range(4), repeat=size))
        rng.shuffle(arrays)
        for start in range(0, len(arrays), 6):
            yield "small exhaustive segment arrays", pack(*arrays[start:start + 6])


_TASKS = {
    "1": ("сортировка слиянием", _merge_cases, None),
    "2": ("радио байтик", _radio_cases, "float_witness"),
    "3": ("проверка красно-черного дерева", _tree_cases, None),
    "4": ("нгу-стройка", _block_cases, "multiple"),
    "5": ("интересные отрезки", _segment_cases, None),
}


def generate_final_cases(problem_id: str, *, seed: int, limit: int) -> Iterator[FinalCase]:
    _, generator, _ = _TASKS[problem_id]
    seen: set[bytes] = set()
    for family, data in generator(Random(seed)):
        if len(seen) >= limit:
            return
        if data not in seen:
            seen.add(data)
            yield FinalCase(data, family, seed)


def _source_difference(reference: str, variant: str) -> list[str]:
    ref_lines = [line.strip() for line in reference.splitlines() if line.strip()]
    var_lines = [line.strip() for line in variant.splitlines() if line.strip()]
    delta = [line for line in unified_diff(ref_lines, var_lines, n=0)
             if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
    if len(delta) <= 8:
        return delta
    return delta[:4] + delta[-4:]


def run_final_search(
    problems: Path, work: Path, *, credited: set[str] | None = None,
    seed: int = 27, limit: int = 32, seconds: float = 90.0,
) -> dict:
    """Run a bounded local queue. Its candidates still require independent confirmation."""
    if limit < 1 or seconds <= 0:
        raise ValueError("Case and time limits must be positive")
    runner = ProblemRunner(problems_dir=problems, cache_dir=work / "cache")
    credited = credited or set()
    directories = [problems / pid for pid in _TASKS if (problems / pid).is_dir()]
    if not directories:
        raise ValueError("No open-final task directories found")

    tasks = []
    allowed = set()
    for directory in directories:
        pid = directory.name
        title, _, kind = _TASKS[pid]
        statement = (directory / "statement.md").read_text(encoding="utf-8-sig").casefold().replace("ё", "е")
        if title not in statement:
            raise ValueError(f"Task {pid} does not match the open-final statement")
        reference, variants = runner.discover_solutions(pid)
        allowed.update(spec.version_id for spec in variants)
        tasks.append((directory, reference, variants, kind))
    if unknown := credited - allowed:
        raise ValueError(f"Unknown final version IDs: {', '.join(sorted(unknown))}")

    output = {"seed": seed, "case_limit": limit, "seconds": seconds, "tasks": {}}
    deadline = monotonic() + seconds
    for index, (directory, reference, variants, kind) in enumerate(tasks):
        pid = directory.name
        now = monotonic()
        task_deadline = now + max(0, deadline - now) / (len(tasks) - index)
        reference_src = reference.source_path.read_text(encoding="utf-8-sig")
        fingerprint = task_fingerprint(directory, [reference.source_path, *(spec.source_path for spec in variants)])
        profile_data = load_declarative_profile(directory, pid)
        profile = None
        profile_issues = []
        if profile_data is not None:
            candidate_profile, controls = profile_data
            profile_issues = self_check(candidate_profile, controls, deadline=task_deadline)
            if not profile_issues and candidate_profile.input_trust != "uncertain":
                profile = candidate_profile
        checker = profile.checker if profile else check_default_tokens
        if kind and (not profile or profile.answer_kind != kind):
            checker = make_header_witness_checker(kind, eps=1e-6, tolerance="absolute")
        case_count = 0
        results = {spec.version_id: {
            "status": "credited" if spec.version_id in credited else "open",
            "source_difference": _source_difference(reference_src, spec.source_path.read_text(encoding="utf-8-sig")),
            "checked": 0,
        } for spec in variants}
        task_result = {"versions": results, "profile_issues": profile_issues, "task_fingerprint": fingerprint,
                       "output_scope": "objective" if kind and checker is not getattr(profile, "checker", None) else "checker"}
        output["tasks"][pid] = task_result

        for case in generate_final_cases(pid, seed=seed, limit=limit):
            pending = [vid for vid, result in results.items() if result["status"] == "open"]
            if not pending or monotonic() >= task_deadline:
                break
            case_count += 1
            evaluation = runner.evaluate_input(
                pid, case.data, input_name=case.family, versions=pending, checker=checker,
                validate=profile.validate if profile else None, deadline=task_deadline,
            )
            if evaluation.reference.verdict != "OK":
                task_result["last_reference_issue"] = evaluation.reference.to_dict()
                if evaluation.reference.verdict in {"COMPILE_ERROR", "LAUNCH_ERROR"}:
                    break
                continue
            for version in evaluation.versions:
                result = results[version.version_id]
                result["checked"] += 1
                tried = result.setdefault("tried_families", [])
                if case.family not in tried:
                    tried.append(case.family)
                result.update(family=case.family, bytes=len(case.data), verdict=version.verdict, reason=version.reason)
                if version.is_hack and version.verdict in {"WA", "RE"}:
                    digest = sha256(case.data).hexdigest()
                    candidate = work / "local-candidates" / version.version_id / f"{digest}.in"
                    candidate.parent.mkdir(parents=True, exist_ok=True)
                    candidate.write_bytes(case.data)
                    result.update(status="needs_confirmation", candidate=str(candidate.resolve()), sha256=digest)
                    result["search_candidate"] = candidate_record(
                        fingerprint, version.version_id, case.data, candidate, family=case.family,
                        seed=case.seed, hypothesis=case.family, verdict=version.verdict,
                    )
                elif version.verdict in {"COMPILE_ERROR", "LAUNCH_ERROR"}:
                    result["status"] = "environment_error"
        task_result["cases_attempted"] = case_count
        task_result["stop"] = "deadline" if monotonic() >= task_deadline else "completed_round"
        for result in results.values():
            if result["status"] == "open":
                tried = set(result.get("tried_families") or ())
                _, generator, _ = _TASKS[pid]
                result["next_hypothesis"] = next(
                    (family for family, _ in generator(Random(seed + 1)) if family not in tried),
                    "Try a scaled resource/TLE stress family or a new suspect-threshold boundary",
                )

    work.mkdir(parents=True, exist_ok=True)
    (work / "final-search.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problems", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--credited", action="append", default=[])
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=90)
    args = parser.parse_args()
    try:
        run_final_search(args.problems, args.work, credited=set(args.credited), seed=args.seed,
                         limit=args.cases, seconds=args.seconds)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.work / "final-search.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
