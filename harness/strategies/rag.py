"""Local retrieval of reviewed examples for algorithmic correctness testing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal

from harness.input_schema import Field, InputSchema, Repeat
from harness.strategies.signals import SuspectCard
from harness.strategies.token_budget import estimate_tokens

RagMode = Literal["off", "cards", "recipes"]
_HINT_BUDGET = 300


@lru_cache(maxsize=128)
def fingerprint(text: str) -> str:
    normalized = " ".join(text.removeprefix("\ufeff").split())
    return sha256(normalized.encode("utf-8")).hexdigest()


def family_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold().replace("_", " ")))


@lru_cache(maxsize=64)
def statement_shingles(statement: str) -> frozenset[str]:
    words = re.findall(r"\w+", statement.casefold())
    return frozenset(
        sha256(" ".join(words[index:index + 5]).encode()).hexdigest()[:16]
        for index in range(max(0, len(words) - 4))
    )


def input_shape(schema: InputSchema | None) -> str:
    if schema is None:
        return "unknown"

    def describe(fields: tuple[Field | Repeat, ...]) -> str:
        return ",".join(
            f"[{describe(item.fields)}]" if isinstance(item, Repeat)
            else "choice" if item.choices else "int"
            for item in fields
        )

    return describe(schema.fields)


@dataclass(frozen=True)
class RagCard:
    id: str
    family: str
    shape: str
    signals: tuple[str, ...]
    hint: str
    statement_sha256: str
    reference_sha256: str
    recipe: str | None = None
    statement_shingles: frozenset[str] = frozenset()

    def prompt_entry(self, matched: tuple[str, ...]) -> dict:
        return {"id": self.id, "family": self.family, "signals": matched, "hint": self.hint}


class RagIndex:
    def __init__(self, version: str, cards: tuple[RagCard, ...], manifest_sha256: str) -> None:
        self.version = version
        self.cards = cards
        self.manifest_sha256 = manifest_sha256
        self._retrieve = lru_cache(maxsize=256)(self._rank)

    @classmethod
    def load(cls, path: Path) -> RagIndex:
        raw = path.read_bytes()
        bank = json.loads(raw)
        if bank["schema"] != 1:
            raise ValueError("Unsupported RAG bank schema")
        cards = []
        manifest_hash = bank["manifest_sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", manifest_hash):
            raise ValueError("Invalid manifest fingerprint")
        for entry in bank["cards"]:
            fields = entry["card"]
            if not isinstance(fields["signals"], list) or not isinstance(fields["statement_shingles"], list):
                raise ValueError("Invalid RAG card signals or statement fingerprints")
            card = RagCard(**{
                **fields, "signals": tuple(fields["signals"]),
                "statement_shingles": frozenset(fields["statement_shingles"]),
            })
            proof = entry["evidence"]
            if (
                not card.id or not card.hint or not family_key(card.family)
                or not card.signals or any(not isinstance(signal, str) for signal in card.signals)
                or not re.fullmatch(r"[a-f0-9]{64}", card.statement_sha256)
                or not re.fullmatch(r"[a-f0-9]{64}", card.reference_sha256)
                or card.recipe not in {None, "equal-array", "ordered-array"}
                or proof["split"] not in {"dev", "dev20_training"} or proof["verdict"] != "WA"
                or proof["replays"] < 2 or not re.fullmatch(r"[a-f0-9]{64}", proof["input_sha256"])
            ):
                raise ValueError(f"Invalid RAG card: {card.id}")
            cards.append(card)
        if len({card.id for card in cards}) != len(cards):
            raise ValueError("Duplicate RAG card ID")
        return cls(sha256(raw).hexdigest(), tuple(cards), manifest_hash)

    def _rank(
        self, shape: str, signals: tuple[str, ...], statement_hash: str,
        reference_hash: str, shingles: frozenset[str], tried: frozenset[str], recipes_only: bool,
    ) -> tuple[tuple[RagCard, tuple[str, ...]], ...]:
        if shape == "unknown":
            return ()
        scored = []
        for card in self.cards:
            if (
                card.shape != shape or card.statement_sha256 == statement_hash
                or card.reference_sha256 == reference_hash or family_key(card.family) in tried
                or (recipes_only and card.recipe is None)
            ):
                continue
            minimum = min(len(shingles), len(card.statement_shingles))
            if minimum >= 12 and len(shingles & card.statement_shingles) / minimum >= 0.85:
                continue
            if not set(card.signals).issubset(signals):
                continue
            scored.append((card, tuple(sorted(card.signals))))
        scored.sort(key=lambda pair: (-len(pair[1]), pair[0].id))
        selected = []
        families = set()
        for card, matched in scored:
            key = family_key(card.family)
            if key in families:
                continue
            trial = [*selected, (card, matched)]
            if not recipes_only and estimate_tokens(
                {"rag_cards": [item.prompt_entry(codes) for item, codes in trial]}
            ) > _HINT_BUDGET:
                continue
            selected = trial
            families.add(key)
            if len(selected) == 2:
                break
        return tuple(selected)

    def retrieve(
        self, statement: str, reference: str, schema: InputSchema | None, suspect: SuspectCard,
        tried_families: list[str], *, recipes_only: bool = False,
    ) -> tuple[tuple[RagCard, tuple[str, ...]], ...]:
        return self._retrieve(
            input_shape(schema), tuple(sorted({signal.code for signal in suspect.signals})),
            fingerprint(statement), fingerprint(reference), statement_shingles(statement),
            frozenset(family_key(family) for family in tried_families), recipes_only,
        )


def recipe_inputs(recipe: str | None, schema: InputSchema | None) -> tuple[bytes, ...]:
    """Render a small integer-array recipe using explicitly bound schema parameters."""
    if schema is None or len(schema.fields) != 2:
        return ()
    length, repeat = schema.fields
    if (
        not isinstance(length, Field) or length.choices or not isinstance(repeat, Repeat)
        or repeat.count != length.name or len(repeat.fields) != 1
    ):
        return ()
    value = repeat.fields[0]
    if (
        not isinstance(value, Field) or value.choices
        or not all(type(bound) is int for bound in (length.lower, length.upper, value.lower, value.upper))
    ):
        return ()

    first = max(1, length.lower)
    last = min(length.upper, 16)
    if first > last:
        return ()
    rows = []
    for size in sorted({first, min(first + 1, last), last}):
        if recipe == "equal-array" and (not repeat.unique_by or size == 1):
            rows.extend((point,) * size for point in sorted({value.lower, value.upper}))
        elif recipe == "ordered-array" and value.upper - value.lower + 1 >= size:
            sequence = tuple(range(value.lower, value.lower + size))
            rows.extend((sequence, sequence[::-1]))
    return tuple(dict.fromkeys(
        f"{len(row)}\n{' '.join(map(str, row))}\n".encode("ascii") for row in rows
    ))
