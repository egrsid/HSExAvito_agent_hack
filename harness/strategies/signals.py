"""Phase 1 static differential analysis (Suspect Card) and CPU slope detector (0 tokens)."""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

_CPP_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_PY_COMMENT_RE = re.compile(r"#[^\n]*")
_STR_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_INT_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_.])([0-9][0-9'_]*)(?![A-Za-z0-9_.])")
_COMPARISON_RE = re.compile(
    r"(?:(\b\w+)\s*(<=|>=|==|!=|<|>)\s*(-?[0-9][0-9'_]*)\b|"
    r"(?<![\w.])(-?[0-9][0-9'_]*)\s*(<=|>=|==|!=|<|>)\s*(\b[A-Za-z_]\w*))"
    r"(?![\w.])"
)
_SCI_LITERAL_RE = re.compile(r"\b1e([0-9]+)\b", re.IGNORECASE)
_CPP_ARRAY_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[([0-9'][0-9']*)\]")
_STMT_POW10_RE = re.compile(r"10\s*\^\s*\{?\s*(\d+)\s*\}?")
_STMT_INT_RE = re.compile(r"\b(\d[\d\\, ]*\d|\d+)\b")

_TRIVIAL_INTS = frozenset({0, 1, 2, 3, 4, 5, 10})


@dataclass(frozen=True)
class StaticSignal:
    code: str
    severity: str  # "high", "medium", "low"
    summary: str
    hint: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "summary": self.summary,
            "hint": self.hint,
        }


@dataclass(frozen=True)
class SuspectCard:
    language: str
    signals: tuple[StaticSignal, ...] = ()
    suspect_constants: tuple[int, ...] = ()
    max_loop_depth_ref: int = 0
    max_loop_depth_var: int = 0

    def to_prompt_lines(self) -> list[str]:
        lines = [
            f"Loop depth: reference={self.max_loop_depth_ref}, variant={self.max_loop_depth_var}",
        ]
        if self.suspect_constants:
            shown = ", ".join(str(c) for c in self.suspect_constants[:12])
            lines.append(f"Variant-only constants: {shown}")
        for sig in self.signals:
            lines.append(f"[{sig.severity.upper()}:{sig.code}] {sig.summary} -> {sig.hint}")
        return lines

    def to_prompt_summary(self) -> str:
        return "\n".join(self.to_prompt_lines()[:15])

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "max_loop_depth_ref": self.max_loop_depth_ref,
            "max_loop_depth_var": self.max_loop_depth_var,
            "suspect_constants": list(self.suspect_constants),
            "signals": [s.to_dict() for s in self.signals],
        }


@dataclass(frozen=True)
class CpuSlopeReport:
    max_ratio: float
    max_ref_cpu: float
    max_cand_cpu: float
    monotonic_growth: bool
    should_scale_to_max: bool
    samples: tuple[tuple[int, float, float], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_ratio": round(self.max_ratio, 3),
            "max_ref_cpu": round(self.max_ref_cpu, 6),
            "max_cand_cpu": round(self.max_cand_cpu, 6),
            "monotonic_growth": self.monotonic_growth,
            "should_scale_to_max": self.should_scale_to_max,
            "samples": [
                {"scale": s, "ref_cpu": round(r, 6), "cand_cpu": round(c, 6)}
                for s, r, c in self.samples
            ],
        }


def _strip_comments_and_strings(src: str, language: str) -> str:
    no_str = _STR_LITERAL_RE.sub('""', src)
    if language == "py":
        return _PY_COMMENT_RE.sub("", no_str)
    return _CPP_COMMENT_RE.sub("", no_str)


def _extract_constants(clean_src: str) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for match in _INT_LITERAL_RE.finditer(clean_src):
        raw = match.group(1).replace("'", "").replace("_", "")
        if not raw.isdigit():
            continue
        val = int(raw)
        if val not in seen and val <= 10**18:
            seen.add(val)
            found.append(val)
    for match in _SCI_LITERAL_RE.finditer(clean_src):
        exp = int(match.group(1))
        if exp <= 18:
            val = 10**exp
            if val not in seen:
                seen.add(val)
                found.append(val)
    return found


def _comparison_bounds(source: str) -> dict[tuple[str, str, int], str]:
    bounds = {}
    for match in _COMPARISON_RE.finditer(source):
        var, operator, literal, reverse_literal, reverse_operator, reverse_var = match.groups()
        if reverse_var is not None:
            var, literal = reverse_var, reverse_literal
            operator = reverse_operator.translate(str.maketrans("<>", "><"))
        digits = literal.replace("'", "").replace("_", "")
        if len(digits) <= 19:
            bounds[var, operator, int(digits)] = match[0]
    return bounds


def _statement_max_bound(statement: str) -> int:
    best = 0
    for match in _STMT_POW10_RE.finditer(statement):
        exp = int(match.group(1))
        if exp <= 18:
            best = max(best, 10**exp)
    for match in _STMT_INT_RE.finditer(statement):
        digits = re.sub(r"[^0-9]", "", match.group(1))
        if digits and len(digits) <= 12:
            best = max(best, int(digits))
    return best


def _cpp_max_loop_depth(clean_src: str) -> int:
    depth = 0
    max_depth = 0
    brace_stack: list[bool] = []
    pending_loop = False
    for line in clean_src.splitlines():
        stripped = line.strip()
        if re.search(r"\b(for|while)\s*\(", stripped):
            pending_loop = True
            if stripped.endswith(";") and "{" not in stripped:
                max_depth = max(max_depth, depth + 1)
                pending_loop = False
        for ch in stripped:
            if ch == "{":
                is_loop = pending_loop
                brace_stack.append(is_loop)
                if is_loop:
                    depth += 1
                    max_depth = max(max_depth, depth)
                pending_loop = False
            elif ch == "}":
                if brace_stack and brace_stack.pop():
                    depth -= 1
    return max_depth


def _py_max_loop_depth(src: str) -> int:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return 0

    def walk(node: ast.AST, depth: int) -> int:
        next_depth = depth + (1 if isinstance(node, (ast.For, ast.While, ast.AsyncFor)) else 0)
        best = next_depth
        for child in ast.iter_child_nodes(node):
            best = max(best, walk(child, next_depth))
        return best

    return walk(tree, 0)


def _max_loop_depth(src: str, clean_src: str, language: str) -> int:
    return _py_max_loop_depth(src) if language == "py" else _cpp_max_loop_depth(clean_src)


def analyze_variant(
    reference_src: str,
    variant_src: str,
    language: str,
    statement: str = "",
) -> SuspectCard:
    """Compare variant against reference statically to build a compact SuspectCard."""
    ref_lang = "cpp" if "#include" in reference_src else language
    ref_clean = _strip_comments_and_strings(reference_src, ref_lang)
    var_clean = _strip_comments_and_strings(variant_src, language)

    ref_consts = set(_extract_constants(ref_clean))
    var_consts = _extract_constants(var_clean)
    suspect_consts = tuple(
        c for c in var_consts if c not in ref_consts and c not in _TRIVIAL_INTS and c > 2
    )

    ref_bounds = _comparison_bounds(ref_clean)
    var_bounds = _comparison_bounds(var_clean)
    changed_bounds = [(key, text) for key, text in var_bounds.items() if key not in ref_bounds][:8]
    suspect_consts = tuple(dict.fromkeys([*(key[2] for key, _ in changed_bounds), *suspect_consts]))

    ref_depth = _max_loop_depth(reference_src, ref_clean, ref_lang)
    var_depth = _max_loop_depth(variant_src, var_clean, language)

    signals: list[StaticSignal] = []
    stmt_max = _statement_max_bound(statement)

    if changed_bounds:
        signals.append(StaticSignal(
            "COMPARISON_BOUNDARY",
            "medium",
            "Variant comparisons differ from the reference: " + ", ".join(text for _, text in changed_bounds[:4]),
            "Try equal to each threshold and one legal value on either side; preserve dependent counts",
        ))

    if language == "cpp":
        arrays = [
            (m.group(1), int(m.group(2).replace("'", "")))
            for m in _CPP_ARRAY_RE.finditer(var_clean)
        ]
        max_arr = max((sz for _, sz in arrays), default=0)
        for name, sz in arrays:
            if sz >= 100 and (
                (stmt_max >= 20_000 and sz < min(stmt_max, 200_000))
                or (max_arr >= 5 * sz)
            ):
                signals.append(
                    StaticSignal(
                        "BUFFER_BOUND",
                        "high",
                        f"Static buffer {name}[{sz}] is below sibling/statement scale ({max(stmt_max, max_arr)})",
                        f"Try input size/count > {sz} (up to statement maximum)",
                    )
                )
        if re.search(r"\b(long\s+long|int64_t|__int128|size_t)\b", ref_clean) and not re.search(
            r"\b(long\s+long|int64_t|__int128)\b", var_clean
        ):
            signals.append(
                StaticSignal(
                    "INT32_OVERFLOW",
                    "high",
                    "Variant uses 32-bit int while reference uses 64-bit integers",
                    "Test values around sqrt(2^31-1)=46341..50001 and 10^9 products/sums",
                )
            )
        elif re.search(r"\bint\b", var_clean) and re.search(r"\w+\s*\*\s*\w+", var_clean) and stmt_max >= 50_000:
            signals.append(
                StaticSignal(
                    "INT32_PRODUCT",
                    "medium",
                    "32-bit int multiplication in variant with large statement bounds",
                    "Probe pairs >= 46341 where a*b overflows signed 32-bit int",
                )
            )
        if re.search(r"\b(size_t|unsigned)\b", var_clean) and re.search(r"(--|-\s*[a-zA-Z0-9_]+)", var_clean):
            signals.append(
                StaticSignal(
                    "UNSIGNED_UNDERFLOW",
                    "medium",
                    "Unsigned/size_t subtraction or decrement may wrap around",
                    "Test minimum values (0, 1, empty/degenerate counts)",
                )
            )
        if re.search(r"\bwhile\s*\(\s*!\s*[A-Za-z_][A-Za-z0-9_]*\.empty\(\)", var_clean):
            has_visited = bool(re.search(r"\b(vis|visited|used|dist\w*\s*\[)", var_clean, re.IGNORECASE))
            has_early_return = bool(re.search(r"\bif\s*\([^)]*==[^)]*\)\s*return\b", var_clean))
            if has_early_return:
                signals.append(
                    StaticSignal(
                        "BFS_EARLY_RETURN",
                        "high",
                        "Early return inside BFS/queue loop can skip equal-length paths",
                        "Test diamond / multi-shortest-path graph where S reaches T via >=2 paths",
                    )
                )
            if not has_visited or var_clean.count("while") >= 2:
                if not re.search(r"\b(vis|visited|used)\b", var_clean, re.IGNORECASE) and re.search(
                    r"\.push\(", var_clean
                ):
                    signals.append(
                        StaticSignal(
                            "UNVISITED_GRAPH_TRAVERSAL",
                            "high",
                            "Queue/DFS graph traversal may push vertices multiple times without visited guard",
                            "Test layered diamond chain (25-30 diamonds) to trigger 2^k blowup",
                        )
                    )
        if re.search(r"\bmod\b|%\s*[0-9]{4,7}\b", var_clean):
            small_mods = [c for c in var_consts if 1000 <= c < 10_000_000 and c not in ref_consts]
            if small_mods:
                signals.append(
                    StaticSignal(
                        "HASH_MOD_COLLISION",
                        "high",
                        f"Small modulo constant {small_mods[:3]} differs from reference",
                        "Generate ~400-1000 items to hit birthday-paradox collision",
                    )
                )
        if re.search(r"\bsetprecision\s*\(\s*(\d+)\s*\)", var_clean) and not re.search(r"\bfixed\b", var_clean):
            signals.append(
                StaticSignal(
                    "FLOAT_PRECISION_NO_FIXED",
                    "high",
                    "Variant uses setprecision() without std::fixed",
                    "Test large-magnitude float answers (> 100 or > 10000) where significant-digit printing loses 1e-6 precision",
                )
            )
        if (
            re.search(r"\bwhile\s*\(\s*[tT]\s*--\s*\)|\bfor\s*\([^)]*[tT]\b", var_clean)
            and re.search(r"\b(?:vector|map|set|unordered_map)\s*<[^>]+>\s+[A-Za-z_]\w*\s*;|\[[0-9]{4,}\]", var_clean)
            and not re.search(r"\.clear\s*\(|\.assign\s*\(|\bmemset\s*\(", var_clean)
        ):
            signals.append(
                StaticSignal(
                    "MISSING_GLOBAL_RESET",
                    "high",
                    "Multi-test variant uses global containers/arrays without visible clear/assign/memset",
                    "Test multi-test input with t >= 2 where test 1 populates state and test 2 is smaller",
                )
            )

    if language == "py":
        if "set_int_max_str_digits" in ref_clean and "set_int_max_str_digits" not in var_clean:
            signals.append(
                StaticSignal(
                    "PYTHON_BIGINT_STR_DIGITS",
                    "high",
                    "Reference lifts Python int->str digit limit (4300), variant does not",
                    "Test integer with >= 4500 digits (up to 5000)",
                )
            )
        if "stdin" in ref_clean and "input(" in var_clean and var_depth >= 1:
            signals.append(
                StaticSignal(
                    "PYTHON_SLOW_IO",
                    "medium",
                    "Variant uses input() in loop while reference uses sys.stdin",
                    "Scale query/line count to maximum valid input size for TLE",
                )
            )
        if re.search(r"\bbisect\.insort\b|\binsort\s*\(|\.insert\s*\(\s*0\s*,", var_clean):
            signals.append(
                StaticSignal(
                    "QUADRATIC_INSORT_OR_INSERT",
                    "high",
                    "Variant uses bisect.insort or list.insert(0, ...) which is O(N^2) on Python lists",
                    "Generate descending/reverse-ordered events at N_max to force O(N^2) list shifts (TLE)",
                )
            )
        if re.search(r"\[\s*\[[^\]]*\]\s*\*\s*[A-Za-z_]\w*\s+for\b|\[\s*\[\s*0\s*\]\s*\*\s*[A-Za-z_]\w*\s+for\b", var_clean):
            if not re.search(r"\[\s*\[[^\]]*\]\s*\*\s*[A-Za-z_]\w*\s+for\b", ref_clean):
                signals.append(
                    StaticSignal(
                        "LARGE_2D_ALLOC_MLE",
                        "high",
                        "Variant allocates a dense 2D Python list grid (W x L)",
                        "Test maximal grid/coordinate dimensions (e.g. W=max, L=max) with minimal objects to trigger MLE/TLE",
                    )
                )
        rec_defs = re.findall(r"\bdef\s+([A-Za-z_]\w*)\s*\(", var_clean)
        if (
            "setrecursionlimit" not in var_clean
            and any(len(re.findall(rf"\b{re.escape(fn)}\s*\(", var_clean)) >= 2 for fn in rec_defs)
        ):
            signals.append(
                StaticSignal(
                    "RECURSION_DEPTH_RISK",
                    "high",
                    "Recursive Python function without sys.setrecursionlimit()",
                    "Construct a deep chain/bamboo tree or monotone sequence of length >= 1500 to hit RecursionError",
                )
            )

    ref_has_float = bool(re.search(r"\b(float|double|long\s+double|Decimal)\b|/", ref_clean))
    var_has_float = bool(
        re.search(r"\b(float|double|long\s+double|sqrt|pow|atan2|fabs|EPS)\b", var_clean)
        or (language == "py" and re.search(r"(?<![/])/(?![/])", var_clean) and "//" in ref_clean)
    )
    if var_has_float and not ref_has_float:
        signals.append(
            StaticSignal(
                "FLOAT_IN_INTEGER_TASK",
                "high",
                "Variant introduces floating-point arithmetic in an integer reference problem",
                "Probe IEEE-754 reciprocals (e.g. 49, 29, 7) and precision loss on large integers",
            )
        )

    if re.search(r"\bn\s*\*\s*n\b|\bresize\s*\(\s*n\s*\*\s*n\b|\bvector\s*<\s*vector\b[^>]*>\s*\(\s*n\s*,\s*vector", var_clean):
        if not re.search(r"\bn\s*\*\s*n\b|\bresize\s*\(\s*n\s*\*\s*n\b", ref_clean):
            signals.append(
                StaticSignal(
                    "QUADRATIC_ALLOCATION",
                    "high",
                    "Variant allocates O(N^2) memory",
                    "Test large N (e.g. N >= 20000) to trigger MLE/RE",
                )
            )

    if var_depth > ref_depth and var_depth >= 2:
        signals.append(
            StaticSignal(
                "HIGHER_LOOP_DEPTH",
                "high",
                f"Variant loop nesting depth ({var_depth}) exceeds reference ({ref_depth})",
                "Scale input N/length toward statement max to expose TLE",
            )
        )

    if suspect_consts:
        signals.append(
            StaticSignal(
                "SUSPECT_CONSTANTS",
                "medium",
                f"Variant contains constants absent in reference: {suspect_consts[:6]}",
                "Probe C-1, C, C+1 around each suspect threshold",
            )
        )

    return SuspectCard(
        language=language,
        signals=tuple(signals),
        suspect_constants=suspect_consts,
        max_loop_depth_ref=ref_depth,
        max_loop_depth_var=var_depth,
    )


def summarize_signals(
    reference_src: str,
    variant_src: str,
    language: str = "cpp",
    statement: str = "",
) -> tuple[str, ...]:
    """Return short human-readable suspect signals for a variant vs reference."""
    card = analyze_variant(reference_src, variant_src, language, statement)
    return tuple(f"{sig.code}: {sig.summary}" for sig in card.signals)


def cpu_growth(
    samples: Sequence[tuple[int, float, float]],
    cpu_limit: float = 2.0,
) -> CpuSlopeReport:
    """Analyze CPU ratio growth across (scale, ref_cpu, cand_cpu) runs."""
    clean = tuple((int(s), float(r), float(c)) for s, r, c in samples)
    if not clean:
        return CpuSlopeReport(0.0, 0.0, 0.0, False, False, ())
    ratios = [c / max(r, 0.001) for _, r, c in clean]
    max_ratio = max(ratios)
    max_ref = max(r for _, r, _ in clean)
    max_cand = max(c for _, _, c in clean)
    ordered = sorted(clean, key=lambda item: item[0])
    monotonic_growth = (
        len(ordered) >= 2
        and ordered[-1][0] > ordered[0][0]
        and ordered[-1][2] > ordered[0][2] * 2.0
        and (ordered[-1][2] / max(ordered[-1][1], 0.001)) >= (ordered[0][2] / max(ordered[0][1], 0.001))
    )
    should_scale = (max_ratio >= 5.0 or monotonic_growth) and max_ref <= 0.35 * cpu_limit
    return CpuSlopeReport(
        max_ratio=max_ratio,
        max_ref_cpu=max_ref,
        max_cand_cpu=max_cand,
        monotonic_growth=monotonic_growth,
        should_scale_to_max=should_scale,
        samples=clean,
    )
