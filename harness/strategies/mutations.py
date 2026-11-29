"""Strategy 7 (metamorphic input transformations) + Strategy 5 (constructive generators)."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class MutatedCase:
    name: str
    input_text: str


# --- Task 2: Euclid GCD (A, B) ---

def mutate_problem2(input_text: str) -> list[MutatedCase]:
    tokens = input_text.split()
    if len(tokens) != 2:
        return []
    a, b = tokens[0], tokens[1]
    out: list[MutatedCase] = []
    if a != b:
        out.append(MutatedCase("swap_ab", f"{b}\n{a}\n"))
    return out


# --- Task 3: File Manager (circular rotation of file list) ---

def mutate_problem3(input_text: str) -> list[MutatedCase]:
    lines = [ln.strip() for ln in input_text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return []
    try:
        n = int(lines[0])
        names = lines[1 : n + 1]
        k = int(lines[n + 1])
        targets = [int(x) for x in " ".join(lines[n + 2 :]).split()]
    except (ValueError, IndexError):
        return []
    if len(names) != n or len(targets) != k or n < 2:
        return []

    out: list[MutatedCase] = []
    # Rotate circular list by 1 and by n//2 (shifting targets accordingly)
    for shift in sorted({1, max(1, n // 2)}):
        if shift % n == 0:
            continue
        rotated = names[shift:] + names[:shift]
        # Original file idx (0-based) moves to (idx - shift) % n
        # Since cursor always starts at file 1 (0-based 0), prepend target for old file 1 if needed,
        # or keep exact equivalence when shift rotates the whole problem cyclically.
        new_targets = [((t - 1 - shift) % n) + 1 for t in targets]
        body = "\n".join([str(n), *rotated, str(k), " ".join(map(str, new_targets))]) + "\n"
        out.append(MutatedCase(f"rotate_{shift}", body))
    return out


# --- Task 5: Cashiers (circular time shift modulo 1440 + row permutation) ---

def mutate_problem5(input_text: str) -> list[MutatedCase]:
    lines = [ln.strip() for ln in input_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    try:
        n = int(lines[0])
        rows = [list(map(int, ln.split())) for ln in lines[1 : n + 1]]
    except ValueError:
        return []
    if len(rows) != n or any(len(r) != 4 for r in rows):
        return []

    out: list[MutatedCase] = []
    # Shift all opening/closing times by +180 min (3h) and +720 min (12h) modulo 1440
    for delta in (180, 720):
        shifted = []
        for h1, m1, h2, m2 in rows:
            t1 = (h1 * 60 + m1 + delta) % 1440
            t2 = (h2 * 60 + m2 + delta) % 1440
            shifted.append(f"{t1 // 60} {t1 % 60} {t2 // 60} {t2 % 60}")
        out.append(MutatedCase(f"shift_{delta}m", f"{n}\n" + "\n".join(shifted) + "\n"))

    if n >= 2:
        rev_rows = [" ".join(map(str, r)) for r in reversed(rows)]
        out.append(MutatedCase("reverse_cashiers", f"{n}\n" + "\n".join(rev_rows) + "\n"))
    return out


# --- Task 8: Graph shortest-path extra edges (swap S/T, flip edges, relabel vertices) ---

def mutate_problem8(input_text: str) -> list[MutatedCase]:
    lines = [ln.strip() for ln in input_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    try:
        n, m = map(int, lines[0].split())
        edges = [tuple(map(int, ln.split())) for ln in lines[1 : m + 1]]
        s, t = map(int, lines[m + 1].split())
    except (ValueError, IndexError):
        return []
    if len(edges) != m or any(len(e) != 2 for e in edges):
        return []

    out: list[MutatedCase] = []
    # 1. Swap S and T (exact answer invariant on undirected graph)
    if s != t:
        edge_lines = [f"{u} {v}" for u, v in edges]
        out.append(MutatedCase("swap_s_t", "\n".join([f"{n} {m}", *edge_lines, f"{t} {s}"]) + "\n"))

    # 2. Reverse every edge direction (u, v) -> (v, u)
    flipped_lines = [f"{v} {u}" for u, v in edges]
    out.append(MutatedCase("flip_edges", "\n".join([f"{n} {m}", *flipped_lines, f"{s} {t}"]) + "\n"))

    # 3. Relabel vertices: v -> (n + 1 - v) (reverses vertex numbering!)
    relabeled = [f"{n + 1 - u} {n + 1 - v}" for u, v in edges]
    out.append(
        MutatedCase(
            "reverse_vertex_ids",
            "\n".join([f"{n} {m}", *relabeled, f"{n + 1 - s} {n + 1 - t}"]) + "\n",
        )
    )
    return out


# --- Task 10: Point in simple polygon (reverse order, rotate start, reflect/translate) ---

def mutate_problem10(input_text: str) -> list[MutatedCase]:
    lines = [ln.strip() for ln in input_text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return []
    try:
        n, px, py = map(int, lines[0].split())
        verts = [tuple(map(int, ln.split())) for ln in lines[1 : n + 1]]
    except (ValueError, IndexError):
        return []
    if len(verts) != n or any(len(v) != 2 for v in verts):
        return []

    def fmt(x: int, y: int, vs: list[tuple[int, int]]) -> str:
        return "\n".join([f"{n} {x} {y}", *(f"{a} {b}" for a, b in vs)]) + "\n"

    out = [
        MutatedCase("reverse_order", fmt(px, py, list(reversed(verts)))),
        MutatedCase("rotate_start_1", fmt(px, py, verts[1:] + verts[:1])),
        MutatedCase("reflect_x", fmt(-px, py, [(-a, b) for a, b in verts])),
        MutatedCase("swap_xy", fmt(py, px, [(b, a) for a, b in verts])),
        MutatedCase("translate_100", fmt(px + 100, py - 50, [(a + 100, b - 50) for a, b in verts])),
    ]
    return out


MUTATORS = {
    "2": mutate_problem2,
    "3": mutate_problem3,
    "5": mutate_problem5,
    "8": mutate_problem8,
    "10": mutate_problem10,
}


def apply_mutations(problem_id: str | int, input_text: str) -> list[MutatedCase]:
    """Generate answer-preserving metamorphic mutations for supported problems."""
    fn = MUTATORS.get(str(problem_id).strip())
    if fn is None:
        return []
    return fn(input_text)


def mutate_multitest_duplicate(input_text: str) -> list[MutatedCase]:
    """Universal multi-test mutation: double test count t -> 2*t to catch unreset globals."""
    lines = [ln.strip() for ln in input_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return []
    first = lines[0].split()
    if len(first) != 1 or not first[0].isdigit():
        return []
    t = int(first[0])
    if not (1 <= t <= 50):
        return []
    body = lines[1:]
    out = [
        MutatedCase("multitest_duplicate", "\n".join([str(2 * t), *body, *body]) + "\n"),
    ]
    if t == 1 and len(body) >= 2:
        # Also test reversed-line or repeated-body variants when t == 1
        out.append(MutatedCase("multitest_triple", "\n".join(["3", *body, *body, *body]) + "\n"))
    return out


# --- Strategy 5: Constructive valid tournament generator for larger K (5..12) ---

def tournament_scores(count: int, results: Iterable[int]) -> tuple[int, ...]:
    scores = [0] * count
    for (a, b), points in zip(combinations(range(count), 2), results):
        scores[a] += points
        scores[b] += 2 - points
    return tuple(sorted(scores, reverse=True))


def generate_valid_tournaments(
    sizes: tuple[int, ...] = (5, 6, 7, 8),
    per_size: int = 25,
    seed: int = 42,
) -> list[str]:
    """Construct guaranteed-realizable Problem 7 score vectors by simulating random tournaments."""
    rng = random.Random(seed)
    seen: set[tuple[int, tuple[int, ...]]] = set()
    inputs: list[str] = []
    for k in sizes:
        attempts = 0
        added = 0
        while added < per_size and attempts < per_size * 10:
            attempts += 1
            pair_count = k * (k - 1) // 2
            outcomes = (rng.choice((0, 1, 2)) for _ in range(pair_count))
            ordered = tournament_scores(k, outcomes)
            key = (k, ordered)
            if key not in seen:
                seen.add(key)
                inputs.append(f"{k}\n" + " ".join(map(str, ordered)) + "\n")
                added += 1
    return inputs
