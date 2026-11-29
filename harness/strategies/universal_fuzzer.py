"""Phase 2 shape-inferred & static-signal-driven 0-token micro-fuzzer."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from itertools import product, repeat
from random import Random
from string import ascii_lowercase
from time import monotonic

from harness.input_gate import InputBudgetExceeded, validate_candidate
from harness.input_schema import Field, InputSchema, Repeat
from harness.strategies.mutations import apply_mutations, mutate_multitest_duplicate, tournament_scores
from harness.strategies.signals import SuspectCard

_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")
_WORD_TOKEN_RE = re.compile(r"^[a-z]+$")

COMMON_NUMBER_TRAPS = (
    0,
    1,
    2,
    -1,
    7,
    29,
    49,
    46341,
    46342,
    50000,
    999999999,
    1000000000,
    2147483647,
    2147483648,
)


def _infer_shape(sample_bytes: bytes) -> str:
    text = sample_bytes.decode("utf-8", errors="replace").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "unknown"
    rows = [ln.split() for ln in lines]

    if (
        len(rows) >= 4
        and len(rows[0]) == 3
        and all(_INT_TOKEN_RE.match(t) for t in rows[0])
        and int(rows[0][0]) == len(rows) - 1
        and all(len(r) == 2 and all(_INT_TOKEN_RE.match(t) for t in r) for r in rows[1:])
    ):
        return "polygon"

    if (
        len(rows) >= 4
        and len(rows[0]) == 2
        and all(_INT_TOKEN_RE.match(t) for t in rows[0])
        and int(rows[0][1]) in (len(rows) - 2, len(rows) - 1)
        and all(len(r) == 2 and all(_INT_TOKEN_RE.match(t) for t in r) for r in rows[1:])
    ):
        return "graph"

    if (
        len(rows) >= 4
        and len(rows[0]) == 1
        and _INT_TOKEN_RE.match(rows[0][0])
    ):
        n = int(rows[0][0])
        if 1 <= n <= len(rows) - 2 and all(len(r) == 1 and _WORD_TOKEN_RE.match(r[0]) for r in rows[1 : n + 1]):
            return "string_list"

    if (
        len(rows) == 2
        and len(rows[0]) == 1
        and _INT_TOKEN_RE.match(rows[0][0])
        and len(rows[1]) == int(rows[0][0])
        and all(_INT_TOKEN_RE.match(t) for t in rows[1])
    ):
        k = int(rows[0][0])
        vals = [int(t) for t in rows[1]]
        if k >= 2 and vals == sorted(vals, reverse=True) and sum(vals) == k * (k - 1):
            return "tournament"
        return "single_array"

    # Multi-testcase arrays: row 0 is t >= 1, followed by t pairs of (header with n, n ints)
    if (
        len(rows) >= 3
        and len(rows[0]) == 1
        and _INT_TOKEN_RE.match(rows[0][0])
    ):
        t = int(rows[0][0])
        if 1 <= t <= 50 and len(rows) == 1 + 2 * t:
            ok_multi = True
            for i in range(t):
                hdr = rows[1 + 2 * i]
                arr = rows[2 + 2 * i]
                if not (
                    1 <= len(hdr) <= 3
                    and all(_INT_TOKEN_RE.match(tok) for tok in hdr)
                    and len(arr) == int(hdr[0])
                    and all(_INT_TOKEN_RE.match(tok) for tok in arr)
                ):
                    ok_multi = False
                    break
            if ok_multi:
                return "multi_test_arrays"

    if len(rows) == 1 and len(rows[0]) == 1 and not _INT_TOKEN_RE.match(rows[0][0]):
        return "single_string"

    if (
        len(rows) >= 2
        and len(rows[0]) == 1
        and _INT_TOKEN_RE.match(rows[0][0])
        and len(rows) == int(rows[0][0]) + 1
        and all(len(r) == 1 and not _INT_TOKEN_RE.match(r[0]) for r in rows[1:])
    ):
        return "multi_test_strings"

    if len(rows) <= 2 and all(len(r) <= 5 and all(_INT_TOKEN_RE.match(t) for t in r) for r in rows):
        return "small_ints"

    if (
        len(rows) >= 2
        and len(rows[0]) == 1
        and _INT_TOKEN_RE.match(rows[0][0])
        and len(rows) == int(rows[0][0]) + 1
        and all(len(r) == 1 and _INT_TOKEN_RE.match(t) for r in rows[1:] for t in r)
    ):
        return "int_queries"

    if len(rows) == 2 and len(rows[0]) == 1 and len(rows[1]) >= 10 and all(_INT_TOKEN_RE.match(t) for t in rows[1]):
        return "rate_table"

    if len(rows) == 3 and len(rows[0]) == 2 and all(_INT_TOKEN_RE.match(t) for r in rows for t in r):
        return "knapsack"

    if (
        len(rows) >= 2
        and len(rows[0]) == 1
        and _INT_TOKEN_RE.match(rows[0][0])
        and len(rows) == int(rows[0][0]) + 1
        and all(len(r) == 4 and all(_INT_TOKEN_RE.match(t) for t in r) for r in rows[1:])
    ):
        return "intervals"

    return "generic"


def _sample_constant_probes(samples: list[bytes], card: SuspectCard) -> Iterator[bytes]:
    probe_values: list[int] = []
    seen_vals: set[int] = set()
    for c in card.suspect_constants[:8]:
        for delta in (-1, 0, 1):
            v = c + delta
            if v not in seen_vals:
                seen_vals.add(v)
                probe_values.append(v)
    for v in (0, 1, 2, -1, 49, 46341, 1000000000):
        if v not in seen_vals:
            seen_vals.add(v)
            probe_values.append(v)

    for sample in samples[:2]:
        text = sample.decode("utf-8", errors="replace")
        for mut in mutate_multitest_duplicate(text):
            yield mut.input_text.encode("utf-8")
        lines = text.splitlines()
        tokens_per_line = [ln.split() for ln in lines if ln.strip()]
        # Detect small header bound n (e.g. graph vertices / query index limit) to prioritize in-range probes
        header_n: int | None = None
        if len(tokens_per_line) >= 2 and tokens_per_line[0] and _INT_TOKEN_RE.match(tokens_per_line[0][0]):
            cand_n = int(tokens_per_line[0][0])
            if 1 <= cand_n <= 50:
                header_n = cand_n
        int_positions = [
            (li, ti)
            for li, row in enumerate(tokens_per_line)
            for ti, tok in enumerate(row)
            if _INT_TOKEN_RE.match(tok)
        ]
        # Probe single-position substitutions and uniform scalar fills across small samples
        for li, ti in int_positions[:6]:
            orig_val = int(tokens_per_line[li][ti])
            # For body positions that look like 1..n indices, try in-range values first
            if header_n is not None and li > 0 and 1 <= orig_val <= header_n:
                local_vals = [v for v in (1, header_n, max(1, header_n - 1), 2, 0) if v != orig_val]
                ordered_vals = local_vals + [v for v in probe_values if v not in local_vals and v != orig_val]
            else:
                ordered_vals = [v for v in probe_values if v != orig_val]
            for val in ordered_vals:
                mutated = [row.copy() for row in tokens_per_line]
                mutated[li][ti] = str(val)
                yield ("\n".join(" ".join(r) for r in mutated) + "\n").encode("utf-8")
        if 1 <= len(int_positions) <= 5:
            for c in card.suspect_constants[:6]:
                for delta in (-1, 0, 1):
                    mutated = [row.copy() for row in tokens_per_line]
                    for li, ti in int_positions:
                        mutated[li][ti] = str(c + delta)
                    yield ("\n".join(" ".join(r) for r in mutated) + "\n").encode("utf-8")


def _small_int_cases(samples: list[bytes], card: SuspectCard) -> Iterator[bytes]:
    if not samples:
        return
    lines = [ln.split() for ln in samples[0].decode("utf-8", errors="replace").splitlines() if ln.strip()]
    counts = [len(r) for r in lines]
    if counts == [1, 1]:
        for a, b in product(range(1, 9), repeat=2):
            yield f"{a}\n{b}\n".encode("ascii")
        for a, b in (
            (46341, 46341),
            (50000, 50001),
            (999999999, 1000000000),
            (1000000000, 1000000000),
            (1, 999999999),
        ):
            yield f"{a}\n{b}\n".encode("ascii")
    elif len(counts) == 1 and counts[0] == 5:
        for c in (2, *card.suspect_constants[:6]):
            for delta in (-1, 0, 1):
                v = max(1, c + delta)
                yield f"{v} 1 {v} 1 1\n".encode("ascii")
                yield f"{v} {v} {v} 1 2\n".encode("ascii")


def _knapsack_cases() -> Iterator[bytes]:
    for count, capacity in product((1, 2), repeat=2):
        for values in product((1, 2), repeat=2 * count):
            w = " ".join(map(str, values[:count]))
            c = " ".join(map(str, values[count:]))
            yield f"{count} {capacity}\n{w}\n{c}\n".encode("ascii")


def _intervals_cases() -> Iterator[bytes]:
    for body in (
        "1\n0 0 0 0\n",
        "1\n23 0 2 0\n",
        "1\n10 5 10 20\n",
        "1\n10 20 10 5\n",
        "2\n22 0 2 0\n1 0 3 0\n",
        "3\n22 0 5 0\n23 0 4 0\n1 0 3 0\n",
        "2\n9 0 17 0\n10 30 18 15\n",
        "2\n14 0 18 0\n10 0 14 1\n",
        "2\n9 0 10 0\n10 0 11 0\n",
        "2\n22 0 4 0\n23 0 2 0\n",
        "3\n1 0 23 0\n12 0 12 0\n22 0 2 0\n",
        "2\n9 30 14 0\n14 15 21 0\n",
    ):
        yield body.encode("ascii")


def _rate_table_cases(samples: list[bytes]) -> Iterator[bytes]:
    width = len(samples[0].decode("utf-8", errors="replace").splitlines()[1].split()) if samples else 31
    # IEEE-754 float reciprocal traps (e.g. 1.0 / (1.0 / 49) > 49)
    for trap in (7, 29, 49, 98, 99):
        rates = [trap] + [1] * max(0, width - 1)
        yield f"{trap}\n{' '.join(map(str, rates))}\n".encode("ascii")
    yield ("150\n" + " ".join(map(str, [3, 37, 28, 99, 62] + [1] * max(0, width - 5))) + "\n").encode("ascii")
    rng = Random(27)
    for _ in range(30):
        sec = rng.randint(1, 24)
        rates = [rng.randint(1, 12) for _ in range(min(5, width))] + [1] * max(0, width - 5)
        yield f"{sec}\n{' '.join(map(str, rates))}\n".encode("ascii")
    for idx in range(36):
        sec = (29, 30, 31, 49, 59, 60, 61)[idx % 7]
        rates = [rng.randint(1, 30) for _ in range(min(5, width))] + [1] * max(0, width - 5)
        yield f"{sec}\n{' '.join(map(str, rates))}\n".encode("ascii")


def _tournament_cases() -> Iterator[bytes]:
    seen: set[tuple[int, tuple[int, ...]]] = set()
    for count in (2, 3, 4):
        pair_count = count * (count - 1) // 2
        for results in product((0, 1, 2), repeat=pair_count):
            ordered = tournament_scores(count, results)
            if (count, ordered) not in seen:
                seen.add((count, ordered))
                yield f"{count}\n{' '.join(map(str, ordered))}\n".encode("ascii")
    rng = Random(42)
    for k in (5, 6, 7, 8):
        # Skewed + uniform random realizable tournaments catch greedy re-sort failures quickly
        for idx in range(18):
            if idx % 2 == 0:
                strength = [rng.random() for _ in range(k)]
                outcomes = []
                for a in range(k):
                    for b in range(a + 1, k):
                        if abs(strength[a] - strength[b]) < 0.2:
                            outcomes.append(1)
                        elif strength[a] > strength[b]:
                            outcomes.append(2 if rng.random() < 0.85 else 1)
                        else:
                            outcomes.append(0 if rng.random() < 0.85 else 1)
            else:
                pair_count = k * (k - 1) // 2
                outcomes = [rng.choice((0, 1, 2)) for _ in range(pair_count)]
            ordered = tournament_scores(k, outcomes)
            if (k, ordered) not in seen:
                seen.add((k, ordered))
                yield f"{k}\n{' '.join(map(str, ordered))}\n".encode("ascii")


def _graph_cases(samples: list[bytes], card: SuspectCard) -> Iterator[bytes]:
    yield b"3 2\n1 2\n2 3\n3 1\n"
    yield b"4 4\n1 2\n1 3\n2 4\n3 4\n1 4\n"

    signal_codes = {s.code for s in card.signals}
    if "BUFFER_BOUND" in signal_codes or not signal_codes:
        yield ("\n".join(["2 100000", *repeat("1 2", 100_000), "1 2"]) + "\n").encode("ascii")

    # Layered diamond chain kills unvisited shortest-path traversal (2^k blowup)
    for diamonds in (4, 15, 24):
        edges: list[str] = []
        for idx in range(diamonds):
            base = 1 + 3 * idx
            a, b, c, nxt = base, base + 1, base + 2, base + 3
            edges.extend((f"{a} {b}", f"{a} {c}", f"{b} {nxt}", f"{c} {nxt}"))
        n_v = 1 + 3 * diamonds
        yield ("\n".join([f"{n_v} {len(edges)}", *edges, f"1 {n_v}"]) + "\n").encode("ascii")

    if {"QUADRATIC_ALLOCATION", "HIGHER_LOOP_DEPTH"} & signal_codes:
        for n_path in (40_000, 100_000):
            edges = [f"{i} {i + 1}" for i in range(1, n_path)]
            yield ("\n".join([f"{n_path} {n_path - 1}", *edges, f"1 {n_path}"]) + "\n").encode("ascii")

    for s in samples[:1]:
        for mut in apply_mutations("8", s.decode("utf-8", errors="replace")):
            yield mut.input_text.encode("utf-8")


def _string_list_cases(card: SuspectCard) -> Iterator[bytes]:
    yield ("\n".join(["8", *("a" * i for i in range(1, 9)), "4", "5 5 1 8"]) + "\n").encode("ascii")
    # Increasing prefix chain exercises up vs down vs Alt asymmetry
    yield ("\n".join(["20", *("a" * i for i in range(1, 21)), "4", "12 1 10 20"]) + "\n").encode("ascii")
    # Classic small-alphabet random prefix/suffix collisions (e.g. "abx", "az", "cbx")
    rng = Random(27)
    for _ in range(40):
        n = rng.randint(5, 10)
        pool: set[str] = set()
        while len(pool) < n:
            length = rng.randint(1, 5)
            pool.add("".join(rng.choice("abc") for _ in range(length)))
        names = list(pool)
        targets = [rng.randint(1, n) for _ in range(rng.randint(2, 6))]
        yield ("\n".join([str(n), *names, str(len(targets)), " ".join(map(str, targets))]) + "\n").encode("ascii")
    # Diverse ~800 files triggers small polynomial hash mod collisions
    many: list[str] = []
    for i in range(800):
        c1, c2, c3 = ascii_lowercase[i % 26], ascii_lowercase[(i // 26) % 26], ascii_lowercase[(i // 676) % 26]
        many.append(f"{c3}{c2}{c1}x{c1}{c2}")
    yield ("\n".join([str(len(many)), *many, "6", "1 100 250 400 600 800"]) + "\n").encode("ascii")

    if any(s.code == "HIGHER_LOOP_DEPTH" for s in card.signals):
        long_names = [
            "a" * 1997 + f"{ascii_lowercase[(i // 676) % 26]}{ascii_lowercase[(i // 26) % 26]}{ascii_lowercase[i % 26]}"
            for i in range(1000)
        ]
        yield ("\n".join(["1000", *long_names, "10", " ".join(["1 500"] * 5)]) + "\n").encode("ascii")
        yield ("\n".join(["950", *long_names[:950], "2", "1 950"]) + "\n").encode("ascii")


def _polygon_cases() -> Iterator[bytes]:
    # Degenerate vertex counts and extreme local-min/max vertex points
    yield b"1 0 0\n0 0\n"
    yield b"2 0 0\n0 0\n2 0\n"
    yield b"3 0 0\n0 0\n2 2\n-2 2\n"
    yield b"3 0 2\n0 0\n2 -2\n-2 -2\n"
    # C-shaped concave pocket tests convex-hull / polar-sort bugs
    yield b"8 4 3\n0 0\n6 0\n6 2\n2 2\n2 4\n6 4\n6 6\n0 6\n"
    shapes = (
        ((0, 0), (6, 0), (6, 6), (0, 6)),
        ((0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)),
        ((0, 0), (6, 2), (4, 6), (2, 6)),
        ((0, 0), (8, 0), (8, 8), (5, 3), (3, 8), (0, 8)),
    )
    points = ((1, 1), (1, 4), (4, 1), (4, 4), (3, 7), (-1, 1), (0, 0))
    for shape in shapes:
        for x, y in points:
            rows = [f"{len(shape)} {x} {y}", *(f"{a} {b}" for a, b in shape)]
            yield ("\n".join(rows) + "\n").encode("ascii")
            rev = list(reversed(shape))
            yield ("\n".join([f"{len(shape)} {x} {y}", *(f"{a} {b}" for a, b in rev)]) + "\n").encode("ascii")


def _int_queries_cases(card: SuspectCard) -> Iterator[bytes]:
    yield b"1\n1000000016000000064\n"
    yield b"4\n0\n1\n2\n4\n"
    signal_codes = {s.code for s in card.signals}
    if "PYTHON_BIGINT_STR_DIGITS" in signal_codes or not signal_codes:
        yield ("1\n" + "9" * 4500 + "\n").encode("ascii")
        yield ("1\n" + "9" * 5000 + "\n").encode("ascii")
    if "HIGHER_LOOP_DEPTH" in signal_codes:
        yield ("40\n" + ("9" * 5000 + "\n") * 40).encode("ascii")
    if "PYTHON_SLOW_IO" in signal_codes:
        count = 450_000
        yield (f"{count}\n" + "1\n" * count).encode("ascii")


def _single_array_cases(seed: int = 27) -> Iterator[bytes]:
    # Classic degenerate & boundary 1D arrays (N=0, 1, 2, 3, negatives, duplicates, bit patterns)
    for body in (
        "0\n",
        "0\n\n",
        "1\n0\n",
        "1\n-1\n",
        "1\n1000000000\n",
        "2\n2 1\n",
        "2\n1 1\n",
        "2\n-1000000000 1000000000\n",
        "3\n3 2 1\n",
        "3\n1 2 3\n",
        "3\n-5 0 -5\n",
        "4\n4 3 2 1\n",
        "4\n2 1 2 1\n",
        "5\n5 4 3 2 1\n",
        "5\n0 0 0 0 0\n",
    ):
        yield body.encode("ascii")
    rng = Random(seed)
    for n in (3, 4, 5, 6, 7, 8, 9, 15, 16, 17):
        for lo, hi in ((-5, 5), (0, 3), (-10**9, 10**9)):
            arr = [rng.randint(lo, hi) for _ in range(n)]
            yield f"{n}\n{' '.join(map(str, arr))}\n".encode("ascii")
    # Worst-case stress arrays for O(N^2) sorts/D&C and recursion depth
    for n in (50_000, 200_000):
        yield f"{n}\n{' '.join(map(str, range(n, 0, -1)))}\n".encode("ascii")
        yield f"{n}\n{' '.join(map(str, range(1, n + 1)))}\n".encode("ascii")
        yield f"{n}\n{' '.join(['1'] * n)}\n".encode("ascii")


def _multi_test_array_cases(samples: list[bytes], seed: int = 27) -> Iterator[bytes]:
    hdr_len = 1
    second_vals: list[int] = []
    if samples:
        rows = [ln.split() for ln in samples[0].decode("utf-8", errors="replace").splitlines() if ln.strip()]
        if len(rows) >= 3:
            hdr_len = len(rows[1])
            if hdr_len >= 2 and _INT_TOKEN_RE.match(rows[1][1]):
                second_vals.append(int(rows[1][1]))

    def fmt_case(arr: list[int], extra: int = 2) -> str:
        n = len(arr)
        hdr = str(n) if hdr_len == 1 else f"{n} {extra}"
        return f"{hdr}\n{' '.join(map(str, arr))}"

    def pack(cases: list[str]) -> bytes:
        return (f"{len(cases)}\n" + "\n".join(cases) + "\n").encode("ascii")

    # Small edge cases & multi-test state-leak cases
    small_arrays = [
        [0, 0],
        [1, 1],
        [1, 2],
        [2, 1],
        [0, 1],
        [1, 0],
        [3, 1, 2],
        [7, 7, 7],
        [1, 2, 4, 8],
        [8, 4, 2, 1],
        [0, 7, 3, 7, 0],
        [1, 1, 2, 2, 3, 3],
        [15, 14, 13, 12, 11],
        [1, 3, 5, 7, 9, 11],
    ]
    for arr in small_arrays:
        yield pack([fmt_case(arr, max(1, min(len(arr), 2)))])
    # Multi-test state leak probe: 6 varied cases in one run
    yield pack([fmt_case(a, max(1, min(len(a), 2))) for a in small_arrays[:6]])

    rng = Random(seed)
    for _ in range(16):
        batch = []
        for _ in range(rng.randint(2, 5)):
            n = rng.randint(2, 12)
            hi = rng.choice((1, 7, 31, 1000))
            arr = [rng.randint(0, hi) for _ in range(n)]
            extra = rng.randint(1, max(1, n))
            batch.append(fmt_case(arr, extra))
        yield pack(batch)

    # Stress cases: strictly decreasing / increasing / equal for O(N^2) D&C & many tiny tests
    for n in (50_000, 150_000, 200_000):
        yield pack([fmt_case(list(range(n, 0, -1)), 2)])
        yield pack([fmt_case(list(range(1, n + 1)), 2)])
        yield pack([fmt_case([1] * n, 2)])
    # Many tiny test cases kill per-test O(MAXN) array clearing
    yield pack([fmt_case([1, 2], 1) for _ in range(10_000)])


def _string_single_or_multi_cases(samples: list[bytes], *, is_multi: bool, seed: int = 27) -> Iterator[bytes]:
    alphabet = "01?"
    sample_len = 4
    if samples:
        rows = [ln.strip() for ln in samples[0].decode("utf-8", errors="replace").splitlines() if ln.strip()]
        toks = rows[1:] if is_multi and len(rows) > 1 else rows
        chars = sorted({ch for t in toks for ch in t if not ch.isspace()})
        if chars:
            alphabet = "".join(chars)
        if toks:
            sample_len = max(1, min(20, len(toks[0])))

    rng = Random(seed)
    pool: list[str] = []
    for ch in alphabet[:6]:
        pool.append(ch)
        pool.append(ch * 2)
        pool.append(ch * sample_len)
    for _ in range(25):
        length = rng.choice((1, 2, 3, sample_len))
        pool.append("".join(rng.choice(alphabet) for _ in range(length)))

    if is_multi:
        for s in pool[:15]:
            yield f"1\n{s}\n".encode("utf-8")
        yield (f"{len(pool)}\n" + "\n".join(pool) + "\n").encode("utf-8")
    else:
        for s in pool:
            yield f"{s}\n".encode("utf-8")


def _schema_cases(schema: InputSchema, constants: tuple[int, ...], *, seed: int, scalar_rows: bool) -> Iterator[bytes]:
    """Build small records recursively, using declared bounds for counters and their dependents."""
    rng = Random(seed)
    probes = tuple(dict.fromkeys(edge + delta for edge in constants[:8] for delta in (-1, 0, 1)))
    patterns = ("low", "zero", "high", "alternate", "ascending", "descending", *probes, "random")

    def build(fields: tuple[Field | Repeat, ...], parent: dict[str, int], position: int) -> list[list[bytes]]:
        nonlocal records_left, ordinal
        if records_left <= 0:
            raise ValueError("Small record limit")
        records_left -= 1
        counts = {item.count for item in fields if isinstance(item, Repeat)}
        values = parent.copy()
        rows: list[list[bytes]] = []
        row: list[bytes] = []
        for item in fields:
            if isinstance(item, Repeat):
                if row:
                    rows.append(row)
                    row = []
                records = []
                for index in range(values[item.count]):
                    ordinal += 1
                    records.extend(build(item.fields, values, index))
                if len(item.fields) == 1 and isinstance(item.fields[0], Field) and not scalar_rows:
                    rows.append([token for record in records for token in record])
                else:
                    rows.extend(records)
                continue

            if item.choices:
                index = (ordinal + shape) % len(item.choices)
                row.append(item.choices[index])
                continue

            lower = values[item.lower] if isinstance(item.lower, str) else item.lower
            upper = values[item.upper] if isinstance(item.upper, str) else item.upper
            if item.name in counts:
                lo, hi = max(0, lower or 0), min(8, upper if upper is not None else 8)
                if lo > hi:
                    raise ValueError("Counter does not allow small records")
                value = min(lo + (shape + position) % 4, hi)
            else:
                lo = lower if lower is not None else min(-2, upper if upper is not None else -2)
                hi = upper if upper is not None else max(2, lo)
                if lo > hi:
                    raise ValueError("Unsatisfiable dependent bounds")
                if isinstance(pattern, int):
                    value = pattern
                elif pattern == "random":
                    value = rng.randint(lo, hi)
                else:
                    value = {
                        "low": lo, "zero": 0, "high": hi, "alternate": (lo, hi)[position % 2],
                        "ascending": lo + ordinal, "descending": hi - ordinal,
                    }[pattern]
                value = min(hi, max(lo, value))
            values[item.name] = value
            row.append(str(value).encode("ascii"))
        if row:
            rows.append(row)
        return rows

    for pattern_index, pattern in enumerate((*patterns, "random", "random", "random")):
        for offset in range(4):
            shape = (offset + (pattern_index if pattern == "random" else 0)) % 4
            records_left, ordinal = 64, 0
            try:
                rows = build(schema.fields, {}, 0)
                data = b"\n".join(b" ".join(row) for row in rows) + b"\n"
                schema.validate(data)
            except ValueError:
                continue
            yield data


def generate_universal_cases(
    statement_text: str,
    cards: list[SuspectCard],
    validate_fn,
    *,
    max_input_bytes: int,
    max_cases: int = 260,
    validate_batch_fn=None,
    schema: InputSchema | None = None,
    seed: int = 27,
    deadline: float | None = None,
) -> Iterator[bytes]:
    """Yield deduplicated, validated 0-token candidates driven by sample shape & static signals."""
    from harness.task_profile import extract_samples

    samples = [inp for inp, _ in extract_samples(statement_text)]
    merged_consts: list[int] = []
    merged_signals = []
    for card in cards:
        for c in card.suspect_constants:
            if c not in merged_consts:
                merged_consts.append(c)
        merged_signals.extend(card.signals)
    combined_card = SuspectCard(
        language=cards[0].language if cards else "cpp",
        signals=tuple(merged_signals),
        suspect_constants=tuple(merged_consts),
    )

    streams: list[Iterator[bytes]] = []
    shapes = {_infer_shape(s) for s in samples}
    if schema is not None:
        streams.append(_schema_cases(
            schema, combined_card.suspect_constants, seed=seed,
            scalar_rows=bool(shapes & {"int_queries", "string_list", "multi_test_strings"}),
        ))
    if "single_array" in shapes:
        streams.append(_single_array_cases(seed))
    if "multi_test_arrays" in shapes:
        streams.append(_multi_test_array_cases(samples, seed))
    if "single_string" in shapes:
        streams.append(_string_single_or_multi_cases(samples, is_multi=False, seed=seed))
    if "multi_test_strings" in shapes:
        streams.append(_string_single_or_multi_cases(samples, is_multi=True, seed=seed))
    if "small_ints" in shapes:
        streams.append(_small_int_cases(samples, combined_card))
    if "knapsack" in shapes:
        streams.append(_knapsack_cases())
    if "intervals" in shapes:
        streams.append(_intervals_cases())
    if "rate_table" in shapes:
        streams.append(_rate_table_cases(samples))
    if "tournament" in shapes:
        streams.append(_tournament_cases())
    if "graph" in shapes:
        streams.append(_graph_cases(samples, combined_card))
    if "string_list" in shapes:
        streams.append(_string_list_cases(combined_card))
    if "polygon" in shapes:
        streams.append(_polygon_cases())
    if "int_queries" in shapes:
        streams.append(_int_queries_cases(combined_card))
    streams.append(_sample_constant_probes(samples, combined_card))

    def raw_candidates() -> Iterator[bytes]:
        seen_hashes: set[bytes] = set()
        for stream in streams:
            for data in stream:
                if len(seen_hashes) >= max_cases * 3 or (deadline is not None and monotonic() >= deadline):
                    return
                if len(data) > max_input_bytes or not data.strip():
                    continue
                digest = hashlib.sha256(data).digest()
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    yield data

    def valid_candidates() -> Iterator[bytes]:
        for data in raw_candidates():
            if validate_batch_fn is not None:
                yield data
                continue
            try:
                validate_candidate(data, validate=validate_fn, max_input_bytes=max_input_bytes)
            except (InputBudgetExceeded, ValueError):
                continue
            yield data

    if max_cases <= 0:
        return
    from itertools import islice

    candidates = valid_candidates()
    if validate_batch_fn is None:
        yield from islice(candidates, max_cases)
        return
    emitted = 0
    while chunk := list(islice(candidates, min(16, max_cases - emitted))):
        if deadline is not None and monotonic() >= deadline:
            return
        for data, err in zip(chunk, validate_batch_fn(chunk)):
            if err is None:
                emitted += 1
                yield data
