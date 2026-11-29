"""Declarative token formats for counted records, arrays, and nested test cases."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


_INTEGER = re.compile(rb"[+-]?[0-9]+\Z")
_TOKEN = re.compile(rb"\S+")


@dataclass(frozen=True)
class Field:
    name: str
    lower: int | str | None = None
    upper: int | str | None = None
    choices: tuple[bytes, ...] = ()


@dataclass(frozen=True)
class Repeat:
    count: str
    fields: tuple[Field | Repeat, ...]
    unique_by: tuple[str, ...] = ()
    sum_max: tuple[tuple[str, int], ...] = ()


@dataclass
class _Trace:
    bounds: list[tuple[int, int | None, int | None]] = field(default_factory=list)
    groups: list[tuple[int, tuple[int, ...], bool]] = field(default_factory=list)


def _fields(items: Any, inherited: set[str], depth: int = 0) -> tuple[Field | Repeat, ...]:
    if not isinstance(items, list) or not items or depth > 4:
        raise ValueError("Schema requires nonempty fields with at most four nested repeats")
    numbers = set(inherited)
    names: set[str] = set()
    used_counts: set[str] = set()
    parsed: list[Field | Repeat] = []
    for item in items:
        if "repeat" in item:
            count = item["repeat"]
            if count not in numbers or count in inherited or count in used_counts:
                raise ValueError("Each repeat needs its own preceding integer counter in the same record")
            children = _fields(item["fields"], numbers, depth + 1)
            unique = tuple(item.get("unique_by", ()))
            sums = tuple(item.get("sum_max", {}).items())
            direct = {child.name: child for child in children if isinstance(child, Field)}
            if any(name not in direct for name in unique) or any(
                name not in direct or direct[name].choices or type(limit) is not int
                for name, limit in sums
            ):
                raise ValueError("Repeat constraints must name fields of each record")
            parsed.append(Repeat(count, children, unique, sums))
            used_counts.add(count)
            continue

        name = item["name"]
        if not isinstance(name, str) or not name or name in names or name in inherited:
            raise ValueError("Field names must be distinct within their scope")
        names.add(name)
        lower, upper = item.get("min"), item.get("max")
        for bound in (lower, upper):
            if bound is not None and type(bound) is not int and bound not in numbers:
                raise ValueError("A symbolic bound must name a preceding integer")
        options = item.get("choices", [])
        if not isinstance(options, list) or any(
            not isinstance(choice, str) or len(choice.split()) != 1 or choice.strip() != choice
            for choice in options
        ):
            raise ValueError("Choices must be single tokens")
        if not options:
            numbers.add(name)
        parsed.append(Field(name, lower, upper, tuple(choice.encode() for choice in options)))
    return tuple(parsed)


@dataclass(frozen=True)
class InputSchema:
    fields: tuple[Field | Repeat, ...]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> InputSchema:
        return cls(_fields(config["fields"], set()))

    def _parse(self, tokens: list[bytes], trace: _Trace | None = None) -> None:
        pos = 0

        def read(fields: tuple[Field | Repeat, ...], inherited: dict[str, int | bytes]) -> dict[str, int | bytes]:
            nonlocal pos
            values = dict(inherited)
            indices: dict[str, int] = {}
            for item in fields:
                if isinstance(item, Repeat):
                    count = values[item.count]
                    if not 0 <= count <= len(tokens) - pos:
                        raise ValueError(f"{item.count}: wrong record count")
                    seen: set[tuple[int | bytes, ...]] = set()
                    totals = dict.fromkeys((name for name, _ in item.sum_max), 0)
                    starts = []
                    for _ in range(count):
                        if trace is not None:
                            starts.append(pos)
                        record = read(item.fields, values)
                        if item.unique_by:
                            key = tuple(record[name] for name in item.unique_by)
                            if key in seen:
                                raise ValueError("Repeated record key")
                            seen.add(key)
                        for name in totals:
                            totals[name] += record[name]
                    if any(totals[name] > limit for name, limit in item.sum_max):
                        raise ValueError("Sum across records exceeds its limit")
                    if trace is not None and starts:
                        trace.groups.append((indices[item.count], (*starts, pos), bool(item.unique_by)))
                    continue

                if pos == len(tokens):
                    raise ValueError(f"Missing field {item.name}")
                token = tokens[pos]
                indices[item.name] = pos
                if item.choices:
                    if token not in item.choices:
                        raise ValueError(f"{item.name}: unknown choice")
                    values[item.name] = token
                else:
                    if not _INTEGER.fullmatch(token):
                        raise ValueError(f"{item.name}: expected an integer")
                    value = int(token)
                    lo = values[item.lower] if isinstance(item.lower, str) else item.lower
                    hi = values[item.upper] if isinstance(item.upper, str) else item.upper
                    if (lo is not None and value < lo) or (hi is not None and value > hi):
                        raise ValueError(f"{item.name}: outside [{lo}, {hi}]")
                    values[item.name] = value
                    if trace is not None:
                        trace.bounds.append((pos, lo, hi))
                pos += 1
            return values

        read(self.fields, {})
        if pos != len(tokens):
            raise ValueError("Unexpected trailing fields")

    def validate(self, data: bytes) -> None:
        self._parse(data.split())

    def invalid_controls(self, data: bytes) -> Iterator[bytes]:
        """Break one known rule at a time, keeping the remainder of the sample intact."""
        tokens = data.split()
        trace = _Trace()
        self._parse(tokens, trace)
        offsets = [token.span() for token in _TOKEN.finditer(data)]
        yield data[:offsets[-1][0]]
        yield data + b"\n0\n"
        if trace.groups:
            index, starts, _ = trace.groups[-1]
            yield _edit(data, offsets[index], len(starts))
        for _, starts, unique in trace.groups:
            if unique and len(starts) >= 3:
                first, second, end = (offsets[i][0] if i < len(offsets) else len(data) for i in starts[:3])
                yield data[:second] + data[first:second] + data[end:]
                break
        if trace.bounds:
            # Use both early header fields and a field in the body.
            for index, lo, hi in dict.fromkeys((trace.bounds[0], trace.bounds[-1])):
                if lo is not None:
                    yield _edit(data, offsets[index], lo - 1)
                if hi is not None:
                    yield _edit(data, offsets[index], hi + 1)

    def reductions(self, data: bytes) -> Iterator[bytes]:
        trace = _Trace()
        self._parse(data.split(), trace)
        offsets = [token.span() for token in _TOKEN.finditer(data)] + [(len(data), len(data))]
        for index, starts, _ in reversed(trace.groups):
            count = len(starts) - 1
            # Try contiguous slices, from half a group down to one record.
            step = max(1, count // 2)
            while step:
                for start in range(0, count, step):
                    stop = min(start + step, count)
                    left, right = offsets[starts[start]][0], offsets[starts[stop]][0]
                    yield _edit(data[:left] + data[right:], offsets[index], count - stop + start)
                step //= 2


def _edit(data: bytes, span: tuple[int, int], replacement: int) -> bytes:
    start, end = span
    return data[:start] + str(replacement).encode() + data[end:]
