"""Constructive, reproducible input families for the online contest problems."""

from collections.abc import Iterator
from itertools import repeat
from random import Random
from string import ascii_lowercase

from harness.strategies.mutations import tournament_scores

GENERATOR_VERSION = 1
INTEGER_LIMIT = 10**9


def lines(*rows: object) -> bytes:
    return ("\n".join(map(str, rows)) + "\n").encode("ascii")


def _row(values) -> str:
    return " ".join(map(str, values))


def _gcd_case(rng: Random, index: int) -> bytes:
    family = index % 5
    if family == 0:
        pair = (1, INTEGER_LIMIT - rng.randrange(64))
    elif family == 1:
        value = INTEGER_LIMIT - rng.randrange(64)
        pair = (value, value + rng.randrange(min(2, INTEGER_LIMIT - value) + 1))
    elif family == 2:
        pair = (1, 1)
        for _ in range(rng.randrange(12, 43)):
            a, b = pair
            pair = (b, a + b)
    elif family == 3:
        factor = rng.randint(2, 1000)
        pair = tuple(factor * rng.randint(1, INTEGER_LIMIT // factor) for _ in range(2))
    else:
        value = rng.randint(2, INTEGER_LIMIT - 1)
        pair = (value, value + 1)
    return lines(*(pair[::-1] if index % 2 else pair))


def _files_case(rng: Random, index: int) -> bytes:
    count = 1 if index == 0 else rng.randint(4, 28)
    prefix = rng.choice(ascii_lowercase)
    family = index % 3
    if family == 0:
        names = [prefix * length for length in range(1, count + 1)]
    elif family == 1:
        names = [
            ascii_lowercase[i % 4] + prefix + ascii_lowercase[i // 4]
            for i in range(count)
        ]
    else:
        length = rng.choice((1, 4, 1998))
        names = [
            prefix * length + ascii_lowercase[i // 26] + ascii_lowercase[i % 26]
            for i in range(count)
        ]
    rng.shuffle(names)
    targets = [1, count, count] + rng.choices(range(1, count + 1), k=rng.randrange(8))
    return lines(count, *names, len(targets), _row(targets))


def _cards_case(rng: Random, index: int) -> bytes:
    threshold = 1 << rng.randrange(1, 30)
    bounds = (1, INTEGER_LIMIT, threshold - 1, threshold, threshold + 1)
    seconds = bounds[index % len(bounds)]
    family = index % 4
    if family == 0:
        rates = [rng.choice((1, 2, 3, INTEGER_LIMIT))] * 31
    elif family == 1:
        rates = [min(INTEGER_LIMIT, max(1, (1 << power) + rng.randint(-2, 2)))
                 for power in range(31)]
    elif family == 2:
        rates = [1] * 31
        for level in rng.sample(range(31), 5):
            rates[level] = rng.randint(1, INTEGER_LIMIT)
    else:
        rates = rng.choices(bounds, k=31)
    return lines(seconds, _row(rates))


def _tournament_case(rng: Random, index: int) -> bytes:
    count = {0: 1, 1: 100}.get(index % 17)
    if count is None:
        count = rng.randint(3, 22)
    family = index % 4
    pair_count = count * (count - 1) // 2
    if family == 0:
        results = repeat(1, pair_count)
    elif family == 1:
        results = repeat(2, pair_count)
    elif family == 2:
        results = (2 * rng.randrange(2) for _ in range(pair_count))
    else:
        results = (rng.randrange(3) for _ in range(pair_count))
    return lines(count, _row(tournament_scores(count, results)))


def _graph_case(rng: Random, index: int) -> bytes:
    count = 2 if index == 0 else rng.randint(4, 32)
    vertices = list(range(1, count + 1))
    rng.shuffle(vertices)
    family = index % 5
    if family == 0:
        edges = list(zip(vertices, vertices[1:]))
    elif family == 1:
        edges = [(vertices[0], vertex) for vertex in vertices[1:]]
    else:
        edges = [(vertices[rng.randrange(i)], vertex) for i, vertex in enumerate(vertices[1:], 1)]
        edges.extend(tuple(rng.sample(vertices, 2)) for _ in range(rng.randint(1, count)))
        if family == 4:
            edges.extend(rng.choices(edges, k=rng.randint(1, count)))
    rng.shuffle(edges)
    start, end = rng.sample(vertices, 2)
    return lines(f"{count} {len(edges)}", *(_row(edge) for edge in edges), f"{start} {end}")


def _polygon_case(rng: Random, index: int) -> bytes:
    width, height = rng.randint(4, 40), rng.randint(4, 40)
    vertices = [(0, 0), (width, 0), (width, height), (0, height)]
    outside = (width + 1, 1)
    if index % 2:
        notch_x, notch_y = rng.randint(2, width - 1), rng.randint(2, height - 1)
        vertices[2:3] = [(width, notch_y), (notch_x, notch_y), (notch_x, height)]
        outside = (width, notch_y + 1)
    points = ((1, 1), outside, (0, height // 2), (0, 0))
    x, y = points[(index // 2) % len(points)]

    offset_x, offset_y = rng.randint(-9900, 9900), rng.randint(-9900, 9900)
    sign_x, sign_y = rng.choice((-1, 1)), rng.choice((-1, 1))
    x, y = offset_x + sign_x * x, offset_y + sign_y * y
    vertices = [(offset_x + sign_x * a, offset_y + sign_y * b) for a, b in vertices]
    first = rng.randrange(len(vertices))
    vertices = vertices[first:] + vertices[:first]
    return lines(f"{len(vertices)} {x} {y}", *(_row(vertex) for vertex in vertices))


_PROFILES = {
    "2": _gcd_case,
    "3": _files_case,
    "6": _cards_case,
    "7": _tournament_case,
    "8": _graph_case,
    "10": _polygon_case,
}


def generate_cases(problem_id: str, *, seed: int, limit: int) -> Iterator[bytes]:
    """Yield at most `limit` cases, in an order independent of the requested limit."""
    if problem_id not in _PROFILES:
        raise ValueError(f"Нет генератора для задачи {problem_id}")
    if limit < 0:
        raise ValueError("Число входов должно быть неотрицательным")
    generate = _PROFILES[problem_id]
    rng = Random(seed)
    for index in range(limit):
        yield generate(rng, index)
