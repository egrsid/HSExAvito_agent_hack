"""Construct resource workloads for the five checked open-final profiles."""

from collections.abc import Iterator
from random import Random


def resource_cases(problem: str, seed: int) -> Iterator[tuple[str, int, bytes]]:
    """Increase each workload's size without violating the associated input constraints."""
    rng = Random(seed)
    if problem == "1":
        for n in (4_096, 32_768, 196_608):
            for label, values in (("descending array", range(n, 0, -1)), ("equal array", [1] * n)):
                yield label, n, f"{n}\n{' '.join(map(str, values))}\n".encode()
    elif problem == "2":
        for n in (64, 320, 1_200):
            points = rng.sample(range(1_296), n)
            lines = "".join(f"{point // 36} {point % 36}\n" for point in points)
            yield "distinct dense points", n, f"{n}\n{lines}".encode()
    elif problem == "3":
        for n in (128, 768, 4_096):
            lines = "".join(f"{i} {i} null {i + 1} B\n" for i in range(1, n))
            yield "tree chain", n, f"{n}\n1\n{lines}{n} {n} null null B\n".encode()
    elif problem == "4":
        for n in (128, 1_024, 8_192):
            lines = "".join(f"{i} 0 {i} {i + 1} 10000 {n + i}\n" for i in range(n))
            yield "staggered disjoint blocks", n, f"{n} {n} 10000\n{lines}".encode()
    elif problem == "5":
        for n in (512, 8_192, 131_072):
            for label, values in (("increasing segment array", range(n)), ("repeated maximum", [131_071] * n)):
                yield label, n, f"1\n{n}\n{' '.join(map(str, values))}\n".encode()
