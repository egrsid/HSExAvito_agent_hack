"""Local structured RAG ranker & prompt formatter for Qwen synthesis (Participant A, v6).

Ranks verified RagCards by:
  - input structure shape & modifier tags
  - SuspectCard static signals & language/loop alignment
  - reference-vs-variant code diff tokens
  - inferred expected verdict

Enforces strict leak prevention, tried-family exclusion (or explicit new-parameter
annotation), weak-match abstention (returns [] below ``min_score``), and a hard
budget of <= 2 cards and <= 300 tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from harness.strategies.rag_bank import (
    RagBank,
    RagCard,
    extract_diff_keywords,
    infer_expected_verdict,
    infer_input_shape,
    is_near_duplicate,
    normalize_signals,
    statement_fingerprint,
)
from harness.strategies.signals import SuspectCard
from harness.strategies.token_budget import estimate_tokens

MAX_CARDS = 2
MAX_TOKENS = 300
_GENERIC_DIFF = {"for", "while", "return", "break", "continue", "min", "max", "int", "long", "list", "vector", "array"}


@dataclass(frozen=True)
class RetrievedCard:
    card: RagCard
    score: float
    matched_reasons: tuple[str, ...]
    new_parameter_note: str | None = None

    def to_prompt_dict(self, *, max_text: int = 160) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.card.card_id,
            "shape": self.card.input_shape,
            "signal": self.card.diff_signal[:max_text],
            "hypothesis": self.card.hypothesis[:max_text],
            "family": self.card.family[:80],
            "construction": self.card.construction[:max_text],
            "verdict": self.card.verdict,
        }
        if self.new_parameter_note:
            payload["new_param"] = self.new_parameter_note[:100]
        return payload


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _norm(text: str) -> str:
    return " ".join(text.strip().casefold().replace("_", " ").replace("-", " ").split())


def _check_tried_family(card: RagCard, tried_families: Sequence[str]) -> tuple[bool, str | None]:
    """Return (allow_card, new_parameter_note).

    If ``card.family`` matches an already-tried family, reject the card unless it
    specifies concrete ``parameters`` not mentioned in ``tried_families``.
    """
    if not tried_families:
        return True, None
    norm_tried = [_norm(f) for f in tried_families if f and f.strip()]
    if not norm_tried:
        return True, None

    card_fam = _norm(card.family)
    if not card_fam:
        return True, None

    family_already_tried = any(
        card_fam == tf or (len(card_fam) >= 5 and (card_fam in tf or tf in card_fam))
        for tf in norm_tried
    )
    if not family_already_tried:
        return True, None

    # Allow only if the card contributes a genuinely new parameter not yet tried.
    tried_blob = " ".join(norm_tried)
    novel_params = [
        p for p in card.parameters
        if p and _norm(p) not in tried_blob
    ]
    if novel_params:
        return True, f"Same family, adds new parameter(s): {', '.join(novel_params[:3])}"
    return False, None


def score_card(
    card: RagCard,
    *,
    query_shape: str,
    query_tags: set[str],
    query_signals: set[str],
    query_diff_kws: set[str],
    query_verdict: str,
    query_language: str,
    query_loop_increase: bool,
) -> tuple[float, tuple[str, ...]]:
    """Compute a transparent, deterministic relevance score in [0.0, 1.0]."""
    score = 0.0
    reasons: list[str] = []

    # 1. Input shape & structural tags (weight 0.30)
    if card.input_shape == query_shape:
        score += 0.22
        reasons.append(f"shape={query_shape}")
    tag_sim = _jaccard(set(card.structure_tags), query_tags)
    if tag_sim > 0:
        score += 0.08 * tag_sim
        reasons.append(f"tags={tag_sim:.2f}")

    # Signal and diff overlap are normalized by the card's evidence so noisy
    # variants do not bury a specific matching mechanism.
    card_sigs = normalize_signals(card.signal_codes)
    query_signals = normalize_signals(query_signals)
    if card_sigs and query_signals:
        sig_sim = len(card_sigs & query_signals) / len(card_sigs)
        if sig_sim > 0:
            score += 0.30 * sig_sim
            overlap = sorted(card_sigs & query_signals)
            reasons.append("signals=" + ",".join(overlap[:3]))
    if query_loop_increase and ("HIGHER_LOOP_DEPTH" in card_sigs or card.verdict == "TLE"):
        score += 0.03
        reasons.append("loop_growth")
    if card.language == query_language:
        score += 0.02

    # 3. Code diff tokens (weight 0.20)
    card_kws = set(card.diff_keywords) - _GENERIC_DIFF
    query_diff_kws = query_diff_kws - _GENERIC_DIFF
    if card_kws and query_diff_kws:
        kw_sim = len(card_kws & query_diff_kws) / len(card_kws)
        if kw_sim > 0:
            score += 0.20 * kw_sim
            reasons.append(f"diff={kw_sim:.2f}")

    # 4. Expected verdict alignment (weight 0.15)
    if card.verdict == query_verdict:
        score += 0.15
        reasons.append(f"verdict={query_verdict}")

    return round(min(1.0, score), 4), tuple(reasons)


def retrieve_cards(
    bank: RagBank,
    *,
    statement: str,
    reference_src: str,
    variant_src: str,
    suspect_card: SuspectCard,
    schema: Any = None,
    exclude_problem_id: str | None = None,
    exclude_statement_sha256: str | None = None,
    tried_families: Sequence[str] = (),
    max_cards: int = 2,
    max_tokens: int = 300,
    min_score: float = 0.50,
) -> list[RetrievedCard]:
    """Select up to ``max_cards`` non-leaking cards within ``max_tokens``.

    Returns an empty list when no card meets ``min_score`` so weak matches
    leave the Qwen prompt completely untouched.
    """
    if max_cards <= 0 or max_tokens <= 0 or not bank.cards:
        return []

    max_cards = min(max_cards, MAX_CARDS)
    max_tokens = min(max_tokens, MAX_TOKENS)
    excluded_hashes = set(bank.excluded_statement_sha256) | {statement_fingerprint(statement)}
    if exclude_statement_sha256:
        excluded_hashes.add(exclude_statement_sha256)
    query_shape, query_tags_tuple = infer_input_shape(statement, reference_src, schema=schema)
    query_tags = set(query_tags_tuple)
    query_signals = normalize_signals(s.code for s in suspect_card.signals)
    query_diff_kws = set(extract_diff_keywords(reference_src, variant_src))
    query_verdict = infer_expected_verdict(suspect_card, tuple(query_diff_kws))
    query_loop_increase = suspect_card.max_loop_depth_var > suspect_card.max_loop_depth_ref

    candidates: list[RetrievedCard] = []
    for card in bank.cards:
        ver = card.verification or {}
        # Strict anti-leakage checks
        if not ver.get("reverified") or ver.get("statement_sha256") in excluded_hashes:
            continue
        if exclude_problem_id and str(ver.get("problem_id") or "") == str(exclude_problem_id):
            continue

        if card.input_shape != query_shape and not (set(card.structure_tags) & query_tags):
            continue
        allowed, new_param_note = _check_tried_family(card, tried_families)
        if not allowed:
            continue

        score, reasons = score_card(
            card,
            query_shape=query_shape,
            query_tags=query_tags,
            query_signals=query_signals,
            query_diff_kws=query_diff_kws,
            query_verdict=query_verdict,
            query_language=suspect_card.language,
            query_loop_increase=query_loop_increase,
        )
        if score < min_score:
            continue
        candidates.append(
            RetrievedCard(
                card=card,
                score=score,
                matched_reasons=reasons,
                new_parameter_note=new_param_note,
            )
        )

    candidates.sort(key=lambda item: (-item.score, item.card.card_id))

    selected: list[RetrievedCard] = []
    for cand in candidates:
        if len(selected) >= max_cards:
            break
        if any(is_near_duplicate(cand.card, prev.card) for prev in selected):
            continue

        if len(format_retrieved_cards([*selected, cand], max_tokens=max_tokens)) > len(selected):
            selected.append(cand)

    return selected


def format_retrieved_cards(
    retrieved: Sequence[RetrievedCard],
    *,
    max_tokens: int = 300,
) -> list[dict[str, Any]]:
    """Serialize selected cards into compact prompt dicts strictly <= ``max_tokens``."""
    max_tokens = min(max_tokens, MAX_TOKENS)
    out: list[dict[str, Any]] = []
    for item in retrieved:
        if len(out) == MAX_CARDS:
            break
        for limit in (160, 110, 75):
            trial = item.to_prompt_dict(max_text=limit)
            if estimate_tokens([*out, trial]) <= max_tokens:
                out.append(trial)
                break
    return out
