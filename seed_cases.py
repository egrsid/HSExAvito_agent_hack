"""Воспроизводимые входы из брифа и небольшие серии по его семействам."""

from itertools import product
from random import Random

from countertests import Runner, database
from harness.input_gate import InputBudgetExceeded
from search_wa import review_case


def lines(*rows):
    return ("\n".join(str(row) for row in rows) + "\n").encode("ascii")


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
        pairs = [(a, b) for a in range(count) for b in range(a + 1, count)]
        for results in product((0, 1, 2), repeat=len(pairs)):
            scores = [0] * count
            for (a, b), points in zip(pairs, results):
                scores[a] += points
                scores[b] += 2 - points
            ordered = tuple(sorted(scores, reverse=True))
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


def seed(problems, work, compiler=None):
    runner = Runner(work, compiler=compiler)
    with database(work) as db:
        known = {row[0] for row in db.execute("SELECT DISTINCT version FROM candidates WHERE kind = 'WA'")}
    tasks = {
        1: (range(1, 6), (lines("2 1 2 1 2"), lines("301 1 301 1 1"), lines("2 2 2 1 2"))),
        2: ((1, 2, 3), (lines(a, b) for a, b in product(range(1, 9), repeat=2))),
        3: ((1,), (lines(8, *("a" * index for index in range(1, 9)), 4, "5 5 1 8"),)),
        4: (range(1, 6), knapsack()),
        5: (range(1, 6), (
            lines(1, "0 0 0 0"), lines(1, "23 0 2 0"),
            lines(1, "10 5 10 20"), lines(1, "10 20 10 5"),
            lines(2, "22 0 2 0", "1 0 3 0"),
            lines(3, "22 0 5 0", "23 0 4 0", "1 0 3 0"),
            lines(2, "9 0 17 0", "10 30 18 15"), lines(2, "14 0 18 0", "10 0 14 1"),
            lines(2, "9 0 10 0", "10 0 11 0"), lines(2, "22 0 4 0", "23 0 2 0"),
            lines(3, "1 0 23 0", "12 0 12 0", "22 0 2 0"),
            lines(2, "9 30 14 0", "14 15 21 0"),
        )),
        6: ((1, 2, 3, 5), cards()),
        7: ((1, 2, 3), tournaments()),
        8: ((1,), (lines("3 2", "1 2", "2 3", "3 1"),)),
        9: ((1, 2, 4), (lines(1, 1000000016000000064),)),
        10: ((2, 3, 4), polygons()),
    }
    report = {}
    for task, (targets, cases) in tasks.items():
        remaining = {number for number in targets if f"{task}-{number}" not in known}
        found, issues = [], set()
        checked = 0
        for data in cases:
            if not remaining:
                break
            try:
                observations = review_case(
                    problems / str(task), data, runner, work,
                    versions=sorted(remaining),
                )
                checked += 1
            except InputBudgetExceeded as error:
                issues.add(f"skipped_budget: {error}")
                continue
            except (ValueError, OSError) as error:
                issues.add(str(error))
                break
            for version, result in observations.items():
                if result.startswith("WA, "):
                    found.append(version)
                    remaining.remove(int(version.split("-")[1]))
                elif result.startswith(("Ошибка сборки", "Компилятор C++")):
                    issues.add(result)
                    remaining.remove(int(version.split("-")[1]))
        report[task] = {"checked": checked, "found": found, "issues": sorted(issues),
                        "without_new_wa": [f"{task}-{n}" for n in sorted(remaining)]}
    return report
