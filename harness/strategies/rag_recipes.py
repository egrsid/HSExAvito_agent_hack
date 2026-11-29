"""Small data-only recipes for cards that match a counted integer array."""

from harness.input_schema import Field, InputSchema, Repeat
from harness.strategies.rag_bank import RagCard
from harness.strategies.universal_fuzzer import _schema_cases


def recipe_inputs(card: RagCard, schema: InputSchema | None, *, seed: int = 27, constants: tuple[int, ...] = ()):
    if schema is not None and card.input_shape in {"intervals", "geometry", "graph", "grid", "string"}:
        supported = {"COMPARISON_BOUNDARY", "SUSPECT_CONSTANTS", "INT32_OVERFLOW", "INT32_PRODUCT"}
        if supported.intersection(card.signal_codes):
            from itertools import islice

            yield from islice(_schema_cases(schema, constants, seed=seed, scalar_rows=True), 8)
        return
    if schema is None or len(schema.fields) != 2:
        return
    count, body = schema.fields
    if (not isinstance(count, Field) or not isinstance(body, Repeat) or body.count != count.name
            or len(body.fields) != 1 or card.input_shape not in {"array", "single_array"}):
        return
    item = body.fields[0]
    if not isinstance(item, Field) or item.choices or count.choices:
        return
    if any(value is not None and not isinstance(value, int) for value in (count.lower, count.upper, item.lower, item.upper)):
        return
    lo_n, hi_n = max(2, count.lower or 0), min(64, count.upper if count.upper is not None else 64)
    lo = item.lower if item.lower is not None else 0
    hi = item.upper if item.upper is not None else max(lo + 64, 64)
    if hi_n < lo_n or hi < lo:
        return
    for n in dict.fromkeys((lo_n, min(hi_n, lo_n + 3), hi_n)):
        ascending = [min(hi, lo + index) for index in range(n)]
        patterns = (ascending, ascending[::-1]) if card.verdict in {"TLE", "MLE"} else (
            [hi] * n, [lo if i % 2 else hi for i in range(n)],
        )
        for values in patterns:
            yield f"{n}\n{' '.join(map(str, values))}\n".encode()
