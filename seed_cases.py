"""Воспроизводимые входы из брифа и небольшие серии по его семействам."""

from itertools import chain, product, repeat
from random import Random

from countertests import VERSIONS, Runner, database, digest
from harness.input_gate import InputBudgetExceeded
from harness.judge_state import credited_versions
from harness.strategies.mutations import tournament_scores
from harness.strategies.online_cases import GENERATOR_VERSION, generate_cases, lines
from search_wa import review_case

DEFAULT_SEED = 27
DEFAULT_LIMIT = 32
ONLINE_PROBLEMS = frozenset({2, 3, 6, 7, 8, 10})


def knapsack():
    yield lines("2 1", "1 1", "1 2")
    for count, capacity in product((1, 2), repeat=2):
        for values in product((1, 2), repeat=2 * count):
            weights = " ".join(map(str, values[:count]))
            costs = " ".join(map(str, values[count:]))
            yield lines(f"{count} {capacity}", weights, costs)


def cards():
    yield lines(150, " ".join(map(str, [3, 37, 28, 99, 62] + [1] * 26)))
    random = Random(27)
    for _ in range(40):
        seconds = random.randint(1, 24)
        rates = [random.randint(1, 12) for _ in range(5)] + [1] * 26
        yield lines(seconds, " ".join(map(str, rates)))
    for index in range(150):
        seconds = (29, 30, 31, 59, 60, 61)[index % 6]
        rates = [random.randint(1, 30) for _ in range(5)] + [1] * 26
        yield lines(seconds, " ".join(map(str, rates)))


def tournaments():
    seen = set()
    for count in (2, 3, 4):
        pair_count = count * (count - 1) // 2
        for results in product((0, 1, 2), repeat=pair_count):
            ordered = tournament_scores(count, results)
            if ordered not in seen:
                seen.add(ordered)
                yield lines(count, " ".join(map(str, ordered)))


def polygons():
    shapes = (
        ((0, 0), (6, 0), (6, 6), (0, 6)),
        ((0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)),
        ((0, 0), (6, 2), (4, 6), (2, 6)),
    )
    points = ((1, 1), (1, 4), (4, 1), (3, 4), (4, 4), (3, 7), (-1, 1), (7, 1), (-2, -2))
    for shape in shapes:
        for x, y in points:
            edges = zip(shape, shape[1:] + shape[:1])
            if any(
                (x - a) * (d - b) == (y - b) * (c - a)
                and min(a, c) <= x <= max(a, c) and min(b, d) <= y <= max(b, d)
                for (a, b), (c, d) in edges
            ):
                continue
            for order in (shape, shape[::-1], shape[1:] + shape[:1]):
                yield lines(f"{len(shape)} {x} {y}", *(f"{a} {b}" for a, b in order))


def parallel_edge_overflow():
    """Valid N=2, M=10^5 graph overflowing 8-3's edgeB[10002] by ~360 KB without blowing up N^2 variants."""
    return lines("2 100000", *repeat("1 2", 100_000), "1 2")


def problem8_backup_cases():
    """Alternative valid M=10^5 topologies for 8-3 across GCC/Clang .bss and heap layouts."""
    path_chord = lines(
        "100000 100000",
        *(f"{i} {i + 1}" for i in range(1, 100_000)),
        "1 3",
        "1 100000",
    )
    rng = Random(42)
    edges = [(i, i + 1) for i in range(1, 50_000)]
    for _ in range(50_001):
        edges.append((1, 2) if rng.randrange(2) else (rng.randint(1, 10_000), rng.randint(1, 50_000)))
    edges = [(u, v if u != v else (u % 50_000) + 1) for u, v in edges]
    rng.shuffle(edges)
    shuffled_realloc = lines(
        "50000 100000",
        *(f"{u} {v}" for u, v in edges),
        "1 50000",
    )
    return {
        "path_chord": path_chord,
        "shuffled_realloc": shuffled_realloc,
    }


def seed(problems, work, compiler=None, *, seed_value=DEFAULT_SEED, limit=DEFAULT_LIMIT):
    if limit < 0:
        raise ValueError("Число входов должно быть неотрицательным")
    runner = Runner(work, compiler=compiler)
    with database(work) as db:
        credited = credited_versions(db)
        known = {tuple(row) for row in db.execute("SELECT version, sha256 FROM candidates WHERE kind IN ('WA', 'RE')")}
    tasks = {
        1: (lines("2 1 2 1 2"), lines("301 1 301 1 1"), lines("2 2 2 1 2")),
        2: (lines(a, b) for a, b in product(range(1, 9), repeat=2)),
        3: (lines(8, *("a" * index for index in range(1, 9)), 4, "5 5 1 8"),),
        4: knapsack(),
        5: (
            lines(1, "0 0 0 0"), lines(1, "23 0 2 0"),
            lines(1, "10 5 10 20"), lines(1, "10 20 10 5"),
            lines(2, "22 0 2 0", "1 0 3 0"),
            lines(3, "22 0 5 0", "23 0 4 0", "1 0 3 0"),
            lines(2, "9 0 17 0", "10 30 18 15"),
            lines(2, "14 0 18 0", "10 0 14 1"),
            lines(2, "9 0 10 0", "10 0 11 0"), lines(2, "22 0 4 0", "23 0 2 0"),
            lines(3, "1 0 23 0", "12 0 12 0", "22 0 2 0"),
            lines(2, "9 30 14 0", "14 15 21 0"),
        ),
        6: cards(),
        7: tournaments(),
        8: (lines("3 2", "1 2", "2 3", "3 1"), parallel_edge_overflow()),
        9: (lines(1, 1000000016000000064),),
        10: polygons(),
    }
    report = {}
    for task, cases in tasks.items():
        prefix = f"{task}-"
        open_versions = [version for version in VERSIONS if version.startswith(prefix) and version not in credited]
        available = [int(version.removeprefix(prefix)) for version in open_versions]
        found, issues, seen = set(), set(), set()
        checked = 0
        entry = {}
        if task in ONLINE_PROBLEMS:
            cases = chain(cases, generate_cases(str(task), seed=seed_value, limit=limit))
            entry["generator"] = {"version": GENERATOR_VERSION, "seed": seed_value, "limit": limit}
        for data in cases:
            if not available:
                break
            sha256 = digest(data)
            if sha256 in seen:
                continue
            seen.add(sha256)
            try:
                observations = review_case(problems / str(task), data, runner, work, versions=available)
                checked += 1
            except InputBudgetExceeded as error:
                issues.add(f"skipped_budget: {error}")
                continue
            except (ValueError, OSError) as error:
                issues.add(str(error))
                if str(error).startswith(("Ошибка сборки", "Компилятор C++")):
                    break
                continue
            for version, result in observations.items():
                if result.startswith(("WA, ", "RE, ")):
                    if (version, sha256) not in known:
                        found.add(version)
                elif result.startswith(("Ошибка сборки", "Компилятор C++")):
                    issues.add(result)
                    available.remove(int(version.removeprefix(prefix)))
                elif result not in {"Допустимый ответ", "Совпало с эталоном"}:
                    issues.add(f"{version}: {result}")
        entry.update(checked=checked, found=sorted(found), issues=sorted(issues),
                     without_new_wa=[version for version in open_versions if version not in found])
        report[task] = entry
    return report
