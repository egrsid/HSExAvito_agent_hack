"""Reproducible RAG card bank of re-verified counterexamples (Participant A, v6).

Strictly admits only re-verified counterexamples from allowed training datasets
(e.g. ``problems`` / ``problems_dev`` training split) and hard-excludes holdout,
open-final, and current tasks by both problem ID and statement SHA-256.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from harness.checkers.base import check_default_tokens
from harness.confirmation import confirm_with_runner
from harness.runner import ProblemRunner
from harness.strategies.signals import SuspectCard, analyze_variant
from harness.task_profile import TaskProfile, load_declarative_profile

BANK_SCHEMA_VERSION = 1

_WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")
_OPERATOR_RE = re.compile(r"<=|>=|==|!=|<<|>>|<|>")
_DIFF_PATTERNS = {
    "front_insert": r"\.insert\s*\(\s*0\s*,",
    "dense_2d": r"\[\s*\[\s*(?:0|none)\s*\]\s*\*|\bvector\s*<\s*(?:std::)?vector\b",
    "int32": r"\b(?:u?int32_t|int32|integer32)\b",
    "quadratic_pairs": r"\b(?:itertools\.)?combinations\s*\([^,]+,\s*2\s*\)",
}
SIGNAL_ALIASES = {
    "INT32_PRODUCT": "INT32_OVERFLOW", "INT32_MULTIPLICATION": "INT32_OVERFLOW",
    "MEMORY_ALLOC_RISK": "LARGE_2D_ALLOC_MLE", "QUADRATIC_ALLOCATION": "LARGE_2D_ALLOC_MLE",
    "LOOP_DEPTH_INCREASE": "HIGHER_LOOP_DEPTH", "DEEP_RECURSION": "RECURSION_DEPTH_RISK",
    "STATIC_ARRAY_BOUND": "BUFFER_BOUND", "QUADRATIC_CONTAINER": "QUADRATIC_INSORT_OR_INSERT",
}

_DIFF_KEYWORDS = frozenset({
    "int", "long", "double", "float", "decimal", "setprecision", "fixed",
    "sort", "sorted", "merge", "bisect", "insort", "heapq", "priority_queue",
    "dfs", "bfs", "dijkstra", "union", "find", "dsu", "tree", "root", "bst",
    "dp", "memo", "recursion", "setrecursionlimit", "stack", "queue", "deque",
    "set", "map", "unordered_map", "dict", "vector", "list", "array", "resize",
    "xor", "bit", "bit_width", "mask", "trie", "segment", "fenwick", "sparse",
    "sqrt", "pow", "hypot", "abs", "mod", "gcd", "lcm", "prime", "sieve",
    "min", "max", "inf", "break", "continue", "return", "while", "for",
    "pop", "append", "push_back", "erase", "insert", "lower_bound", "upper_bound",
    "mid", "left", "right", "prefix", "suffix", "window", "two_pointers",
})

_SHAPE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tree", ("дерев", "корень", "вершин", "поддерев", "листь", "кчд", "bst", "tree", "root", "subtree", "parent", "child")),
    ("geometry", ("координат", "точк", "расстояни", "плоскост", "прямоугольник", "блок", "вышк", "радиус", "polygon", "point", "distance", "coord", "hypot", "sqrt")),
    ("graph", ("граф", "ребр", "ориентирован", "связн", "путь", "цикл", "graph", "edge", "vertex", "vertices", "dijkstra", "bfs", "dfs")),
    ("intervals", ("отрезк", "интервал", "подотрез", "запрос", "segment", "interval", "range", "query", "queries")),
    ("grid", ("матриц", "таблиц", "сетк", "клетк", "лабиринт", "grid", "matrix", "cell", "row", "col")),
    ("string", ("строк", "символ", "подстрок", "палиндром", "алфавит", "string", "char", "substring", "palindrome")),
    ("array", ("массив", "последовательност", "элемент", "сортировк", "перестановк", "array", "sequence", "permutation", "sort")),
)

_MODIFIER_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("multi_test", ("наборов входных данных", "тестовых случаев", "test cases", "while (t--)", "while t", "for _ in range(t)")),
    ("bitmask", ("xor", "побитов", "битов", "маск", "bitmask", "bit_width", "trie")),
    ("float_output", ("точность", "10^-6", "1e-6", "веществен", "setprecision", "floating")),
    ("sorting", ("сортировк", "merge", "quicksort", "sort")),
    ("binary_search", ("бинарн", "двоичн", "binsearch", "lower_bound", "upper_bound", "mid =")),
    ("dp", ("динамическ", "подзадач", "dp[")),
    ("number_theory", ("прост", "делител", "нод", "gcd", "модул", "prime", "divisor")),
)


def statement_fingerprint(statement: str) -> str:
    """Return canonical SHA-256 hex digest of a problem statement."""
    normalized = statement.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return sha256(normalized.encode("utf-8")).hexdigest()


def normalize_signals(codes: Iterable[str]) -> set[str]:
    return {SIGNAL_ALIASES.get(code.upper(), code.upper()) for code in codes}


def infer_input_shape(
    statement: str,
    reference_src: str = "",
    schema: Any = None,
) -> tuple[str, tuple[str, ...]]:
    """Classify the primary input shape and structural modifier tags."""
    blob = f"{statement}\n{reference_src}".casefold().replace("ё", "е")
    scores: dict[str, int] = {}
    for shape, kws in _SHAPE_KEYWORDS:
        hits = sum(1 for kw in kws if kw in blob)
        if hits:
            scores[shape] = hits

    if scores:
        primary = max(scores.items(), key=lambda item: (item[1], item[0]))[0]
    else:
        primary = "scalar"

    tags: list[str] = [primary]
    for shape, hits in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        if shape != primary and hits >= 2 and shape not in tags:
            tags.append(shape)

    for tag, kws in _MODIFIER_KEYWORDS:
        if any(kw in blob for kw in kws) and tag not in tags:
            tags.append(tag)

    if schema is not None:
        fields = schema.get("fields") if isinstance(schema, Mapping) else getattr(schema, "fields", None)
        def field_attr(item: Any, name: str) -> Any:
            return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)

        if isinstance(fields, Sequence) and any(field_attr(f, "repeat") or field_attr(f, "count") for f in fields):
            if primary == "scalar":
                primary = "array"
                tags[0] = "array"
            if len(fields) >= 2 and field_attr(fields[0], "name") in {"t", "T", "tests"}:
                if "multi_test" not in tags:
                    tags.append("multi_test")

    return primary, tuple(tags)


def extract_diff_keywords(reference_src: str, variant_src: str) -> tuple[str, ...]:
    """Extract normalized algorithmic/operator tokens appearing in the ref-vs-variant diff."""
    ref_lines = [line.strip() for line in reference_src.splitlines() if line.strip()]
    var_lines = [line.strip() for line in variant_src.splitlines() if line.strip()]
    changed = [
        line[1:]
        for line in unified_diff(ref_lines, var_lines, n=0)
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    ]
    if not changed:
        return ()

    changed_text = "\n".join(changed).lower()
    found = [key for key, pattern in _DIFF_PATTERNS.items() if re.search(pattern, changed_text)]
    seen = set(found)
    for line in changed:
        for op in _OPERATOR_RE.findall(line):
            tok = f"op:{op}"
            if tok not in seen:
                seen.add(tok)
                found.append(tok)
        for word in _WORD_RE.findall(line.lower()):
            if word in _DIFF_KEYWORDS and word not in seen:
                seen.add(word)
                found.append(word)
    return tuple(found[:24])


def infer_expected_verdict(card: SuspectCard, diff_keywords: Sequence[str] = ()) -> str:
    """Infer the most likely failure verdict from SuspectCard signals and diff tokens."""
    codes = normalize_signals(sig.code for sig in card.signals)
    if "LARGE_2D_ALLOC_MLE" in codes or "dense_2d" in diff_keywords:
        return "MLE"
    if {"BUFFER_BOUND", "RECURSION_DEPTH_RISK", "ZERO_DIVISION_RISK"} & codes:
        return "RE"
    if (
        {"HIGHER_LOOP_DEPTH", "QUADRATIC_INSORT_OR_INSERT", "EXPONENTIAL_RECURSION"} & codes
        or card.max_loop_depth_var > card.max_loop_depth_ref
        or {"insort", "front_insert", "quadratic_pairs"}.intersection(diff_keywords)
    ):
        return "TLE"
    if "MEMORY_ALLOC_RISK" in codes or "resize" in diff_keywords:
        return "MLE"
    return "WA"


def summarize_diff_signal(card: SuspectCard, diff_keywords: Sequence[str]) -> str:
    """Build a compact 1-line summary of the ref-vs-variant differential signal."""
    parts: list[str] = []
    if card.signals:
        parts.append("; ".join(f"{s.code}: {s.summary}" for s in card.signals[:2]))
    if card.suspect_constants:
        consts = ", ".join(str(c) for c in card.suspect_constants[:5])
        parts.append(f"variant constants: {consts}")
    if not parts and diff_keywords:
        parts.append("diff tokens: " + ", ".join(diff_keywords[:6]))
    return ("; ".join(parts) or "logic divergence between reference and variant")[:220]


@dataclass(frozen=True)
class RagCard:
    card_id: str
    input_shape: str
    structure_tags: tuple[str, ...]
    signal_codes: tuple[str, ...]
    diff_signal: str
    diff_keywords: tuple[str, ...]
    hypothesis: str
    family: str
    construction: str
    verdict: str
    language: str
    parameters: tuple[str, ...] = ()
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "input_shape": self.input_shape,
            "structure_tags": list(self.structure_tags),
            "signal_codes": list(self.signal_codes),
            "diff_signal": self.diff_signal,
            "diff_keywords": list(self.diff_keywords),
            "hypothesis": self.hypothesis,
            "family": self.family,
            "construction": self.construction,
            "verdict": self.verdict,
            "language": self.language,
            "parameters": list(self.parameters),
            "verification": dict(self.verification),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RagCard:
        return cls(
            card_id=str(raw["card_id"]),
            input_shape=str(raw["input_shape"]),
            structure_tags=tuple(str(x) for x in raw.get("structure_tags", ())),
            signal_codes=tuple(str(x) for x in raw.get("signal_codes", ())),
            diff_signal=str(raw.get("diff_signal", "")),
            diff_keywords=tuple(str(x) for x in raw.get("diff_keywords", ())),
            hypothesis=str(raw.get("hypothesis", "")),
            family=str(raw.get("family", "")),
            construction=str(raw.get("construction", "")),
            verdict=str(raw.get("verdict", "WA")),
            language=str(raw.get("language", "cpp")),
            parameters=tuple(str(x) for x in raw.get("parameters", ())),
            verification=dict(raw.get("verification") or {}),
        )


def make_card_id(
    input_shape: str,
    verdict: str,
    family: str,
    hypothesis: str,
    input_sha256: str = "",
) -> str:
    payload = f"{input_shape}|{verdict}|{family.strip().lower()}|{hypothesis.strip().lower()}|{input_sha256[:16]}"
    return "card-" + sha256(payload.encode("utf-8")).hexdigest()[:12]


def _card_token_set(card: RagCard) -> set[str]:
    text = f"{card.input_shape} {card.verdict} {card.family} {card.hypothesis} {card.construction}"
    tokens = {t.lower() for t in _WORD_RE.findall(text) if len(t) >= 3}
    tokens.update(card.signal_codes)
    tokens.update(card.diff_keywords)
    return tokens


def is_near_duplicate(a: RagCard, b: RagCard, *, threshold: float = 0.80) -> bool:
    """Return True if two cards represent essentially the same countertest pattern."""
    if a.card_id == b.card_id:
        return True
    if (
        a.input_shape == b.input_shape
        and a.verdict == b.verdict
        and a.family.strip().lower() == b.family.strip().lower()
        and tuple(sorted(a.parameters)) == tuple(sorted(b.parameters))
    ):
        return True
    ta, tb = _card_token_set(a), _card_token_set(b)
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    union = len(ta | tb)
    return (inter / union) >= threshold


@dataclass
class RagBank:
    schema_version: int
    bank_version: str
    created_from: list[str]
    excluded_statement_sha256: list[str]
    cards: list[RagCard]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_version": self.bank_version,
            "created_from": list(self.created_from),
            "excluded_statement_sha256": list(self.excluded_statement_sha256),
            "card_count": len(self.cards),
            "cards": [c.to_dict() for c in self.cards],
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path) -> RagBank:
        raw = json.loads(path.read_text(encoding="utf-8"))
        schema_version = int(raw.get("schema_version", 0))
        if schema_version != BANK_SCHEMA_VERSION:
            raise ValueError(f"Unsupported RAG bank schema_version={schema_version} (expected {BANK_SCHEMA_VERSION})")
        cards = [RagCard.from_dict(item) for item in raw.get("cards", [])]
        return cls(
            schema_version=schema_version,
            bank_version=str(raw.get("bank_version", "")),
            created_from=[str(x) for x in raw.get("created_from", [])],
            excluded_statement_sha256=[str(x) for x in raw.get("excluded_statement_sha256", [])],
            cards=cards,
        )


def compute_bank_version(cards: Sequence[RagCard], excluded_hashes: Sequence[str], *, release: str = "v6") -> str:
    canonical = json.dumps(
        {
            "schema_version": BANK_SCHEMA_VERSION,
            "cards": [c.to_dict() for c in sorted(cards, key=lambda item: item.card_id)],
            "excluded": sorted(set(excluded_hashes)),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return f"{release}-rag-" + sha256(canonical.encode("utf-8")).hexdigest()[:12]


def load_excluded_hashes_from_manifest(manifest_path: Path | None) -> tuple[set[str], set[str]]:
    """Return (allowed_training_hashes, excluded_holdout_and_final_hashes) from D's manifest."""
    if manifest_path is None or not manifest_path.exists():
        return set(), set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed: set[str] = set()
    excluded: set[str] = set()
    for section in ("dev", "dev20_training"):
        for task in (data.get(section) or {}).values():
            h = (task.get("sha256") or {}).get("statement.md")
            if h:
                allowed.add(h)
    for section in ("dev20_holdout", "open_final"):
        for task in (data.get(section) or {}).values():
            h = (task.get("sha256") or {}).get("statement.md")
            if h:
                excluded.add(h)
    return allowed, excluded


def collect_statement_hashes(directories: Sequence[Path]) -> set[str]:
    hashes: set[str] = set()
    for root in directories:
        if not root.is_dir():
            continue
        for child in root.iterdir():
            stmt = child / "statement.md"
            if child.is_dir() and stmt.is_file():
                hashes.add(statement_fingerprint(stmt.read_text(encoding="utf-8-sig")))
    return hashes


def build_rag_bank(
    raw_cards: Iterable[RagCard],
    *,
    created_from: Sequence[str],
    excluded_statement_sha256: Iterable[str] = (),
    allowed_statement_sha256: Iterable[str] = (),
    require_reverified: bool = True,
    near_dup_threshold: float = 0.80,
    release: str = "v6",
) -> tuple[RagBank, dict[str, int]]:
    """Filter, validate, deduplicate, and freeze a reproducible RagBank."""
    excluded = {h for h in excluded_statement_sha256 if h}
    allowed = {h for h in allowed_statement_sha256 if h}
    accepted: list[RagCard] = []
    stats = {
        "total_input": 0,
        "accepted": 0,
        "rejected_unverified": 0,
        "rejected_excluded_hash": 0,
        "rejected_not_in_allowed": 0,
        "rejected_near_duplicate": 0,
    }

    for card in raw_cards:
        stats["total_input"] += 1
        ver = card.verification or {}
        if require_reverified and not ver.get("reverified"):
            stats["rejected_unverified"] += 1
            continue
        st_hash = str(ver.get("statement_sha256") or "")
        if st_hash and st_hash in excluded:
            stats["rejected_excluded_hash"] += 1
            continue
        if allowed and st_hash not in allowed:
            stats["rejected_not_in_allowed"] += 1
            continue
        if any(is_near_duplicate(card, existing, threshold=near_dup_threshold) for existing in accepted):
            stats["rejected_near_duplicate"] += 1
            continue
        accepted.append(card)
        stats["accepted"] += 1

    accepted.sort(key=lambda c: c.card_id)
    excluded_sorted = sorted(excluded)
    bank = RagBank(
        schema_version=BANK_SCHEMA_VERSION,
        bank_version=compute_bank_version(accepted, excluded_sorted, release=release),
        created_from=list(created_from),
        excluded_statement_sha256=excluded_sorted,
        cards=accepted,
    )
    return bank, stats


def _describe_input_construction(data: bytes, shape: str, verdict: str) -> tuple[str, tuple[str, ...]]:
    """Derive a concise, generalizable construction recipe and parameter list from a confirmed input."""
    text = data.decode("utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n_bytes = len(data)
    n_lines = len(lines)
    first_tokens = lines[0].split() if lines else []
    params: list[str] = []

    if n_bytes <= 64:
        params.append("size=small")
    elif n_bytes <= 2048:
        params.append("size=medium")
    else:
        params.append("size=large")

    if any(tok.startswith("-") for ln in lines[:10] for tok in ln.split()):
        params.append("negative_values")
    if any(tok == "0" for ln in lines[:10] for tok in ln.split()):
        params.append("zero_boundary")
    if first_tokens and first_tokens[0].isdigit() and int(first_tokens[0]) in {0, 1, 2}:
        params.append(f"n={first_tokens[0]}")

    if verdict in {"TLE", "MLE"}:
        recipe = (
            f"Scale {shape} input up to statement limits (~{n_lines} lines, {n_bytes} B) "
            f"with worst-case monotone/dense structure to trigger {verdict}."
        )
    elif n_bytes <= 128:
        recipe = (
            f"Construct minimal {shape} boundary case ({n_lines} lines, {n_bytes} B) "
            f"targeting edge values ({', '.join(params) or 'small-n'})."
        )
    else:
        recipe = (
            f"Construct structured {shape} case ({n_lines} lines, {n_bytes} B) "
            f"exercising boundary parameters ({', '.join(params) or 'medium-scale'})."
        )
    return recipe[:220], tuple(params)


def extract_verified_cards_from_journal(
    problems_dir: Path,
    journal_db: Path,
    work_dir: Path,
    *,
    source_dataset: str,
    excluded_statement_sha256: set[str] | None = None,
    reverify: bool = True,
    max_versions: int | None = None,
    per_version_seconds: float = 8.0,
) -> list[RagCard]:
    """Extract and re-verify confirmed candidates from a contest/dev SQLite journal."""
    from time import monotonic

    excluded = excluded_statement_sha256 or set()
    if not journal_db.exists():
        return []

    conn = sqlite3.connect(str(journal_db))
    conn.row_factory = sqlite3.Row
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(candidates)").fetchall()}
        verdict_col = "verdict" if "verdict" in cols else "kind"
        reason_col = "reason" if "reason" in cols else "evidence"
        rows = conn.execute(
            f"SELECT version, sha256, path, {verdict_col} AS verdict, {reason_col} AS reason FROM candidates ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    runner = ProblemRunner(problems_dir=problems_dir, cache_dir=work_dir / "rag-build-cache")
    best_by_version: dict[str, sqlite3.Row] = {}
    for row in rows:
        vid = str(row["version"])
        cand_path = journal_db.parent / str(row["path"])
        if not cand_path.is_file():
            continue
        prev = best_by_version.get(vid)
        if prev is None or cand_path.stat().st_size < (journal_db.parent / str(prev["path"])).stat().st_size:
            best_by_version[vid] = row

    cards: list[RagCard] = []
    for vid in sorted(best_by_version):
        if max_versions is not None and len(cards) >= max_versions:
            break
        row = best_by_version[vid]
        pid = vid.split("-", 1)[0]
        pdir = problems_dir / pid
        stmt_path = pdir / "statement.md"
        if not stmt_path.is_file():
            continue
        statement = stmt_path.read_text(encoding="utf-8-sig")
        st_hash = statement_fingerprint(statement)
        if st_hash in excluded:
            continue

        try:
            ref_spec, var_specs = runner.discover_solutions(pid)
        except Exception:  # noqa: BLE001
            continue
        var_spec = next((v for v in var_specs if v.version_id == vid), None)
        if var_spec is None:
            continue

        ref_src = ref_spec.source_path.read_text(encoding="utf-8-sig")
        var_src = var_spec.source_path.read_text(encoding="utf-8-sig")
        cand_path = journal_db.parent / str(row["path"])
        data = cand_path.read_bytes()
        verdict = str(row["verdict"] or "WA").upper()
        if verdict not in {"WA", "RE", "TLE", "MLE"}:
            continue

        confirmed_data = data
        confirm_reason = str(row["reason"] or "verified")
        confirm_attempts = 0
        is_reverified = not reverify
        if reverify and verdict in {"WA", "RE", "TLE"}:
            decl = load_declarative_profile(pdir, pid)
            profile = decl[0] if decl is not None else TaskProfile(pid, lambda _b: None, check_default_tokens)
            conf = confirm_with_runner(
                runner, profile, data, vid, verdict,
                deadline=monotonic() + per_version_seconds, max_trials=6,
            )
            if conf.data is None:
                continue
            confirmed_data = conf.data
            confirm_reason = conf.reason
            confirm_attempts = conf.attempts
            is_reverified = True

        suspect = analyze_variant(ref_src, var_src, var_spec.language)
        shape, tags = infer_input_shape(statement, ref_src)
        diff_kws = extract_diff_keywords(ref_src, var_src)
        diff_signal = summarize_diff_signal(suspect, diff_kws)
        construction, params = _describe_input_construction(confirmed_data, shape, verdict)
        top_sig = suspect.signals[0].code.lower() if suspect.signals else "logic_diff"
        family = f"{shape}-{top_sig}-{verdict.lower()}"
        hypothesis = (
            suspect.signals[0].hint if suspect.signals
            else f"Variant diverges from reference on {shape} boundary ({confirm_reason[:80]})."
        )[:200]
        in_hash = sha256(confirmed_data).hexdigest()

        cards.append(
            RagCard(
                card_id=make_card_id(shape, verdict, family, hypothesis, in_hash),
                input_shape=shape,
                structure_tags=tags,
                signal_codes=tuple(s.code for s in suspect.signals),
                diff_signal=diff_signal,
                diff_keywords=diff_kws,
                hypothesis=hypothesis,
                family=family,
                construction=construction,
                verdict=verdict,
                language=var_spec.language,
                parameters=params,
                verification={
                    "source_dataset": source_dataset,
                    "problem_id": pid,
                    "version_id": vid,
                    "statement_sha256": st_hash,
                    "input_sha256": in_hash,
                    "input_bytes": len(confirmed_data),
                    "confirmed_verdict": verdict,
                    "confirm_reason": confirm_reason[:160],
                    "confirm_attempts": confirm_attempts,
                    "reverified": is_reverified,
                },
            )
        )
    return cards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a reproducible RAG card bank from verified training cases.")
    parser.add_argument("--problems", type=Path, required=True, help="Training problems directory (e.g. problems)")
    parser.add_argument("--journal", type=Path, required=True, help="SQLite journal with confirmed candidates")
    parser.add_argument("--work", type=Path, default=Path("work/rag-build"), help="Working directory for runner cache")
    parser.add_argument("--output", type=Path, required=True, help="Output RAG bank JSON path")
    parser.add_argument("--dataset-name", default="problems_dev", help="Logical dataset label")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional D evaluation manifest JSON")
    parser.add_argument("--exclude-dir", type=Path, action="append", default=[], help="Problem dirs to hard-exclude (e.g. problems_final)")
    parser.add_argument("--no-reverify", action="store_true", help="Skip runner re-verification (only for offline testing)")
    args = parser.parse_args(argv)

    allowed, excluded = load_excluded_hashes_from_manifest(args.manifest)
    excluded |= collect_statement_hashes(args.exclude_dir)

    raw_cards = extract_verified_cards_from_journal(
        args.problems,
        args.journal,
        args.work,
        source_dataset=args.dataset_name,
        excluded_statement_sha256=excluded,
        reverify=not args.no_reverify,
    )
    bank, stats = build_rag_bank(
        raw_cards,
        created_from=[args.dataset_name],
        excluded_statement_sha256=excluded,
        allowed_statement_sha256=allowed,
        require_reverified=not args.no_reverify,
    )
    bank.save(args.output)
    print(json.dumps({"bank_version": bank.bank_version, "output": str(args.output), **stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
