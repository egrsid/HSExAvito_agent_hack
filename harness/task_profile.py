"""Task input/output profiles, declarative loaders, statement sample extraction, and self-check gate."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from harness.checkers import CheckResult, CheckerFn, check_default_tokens, get_checker
from harness.input_gate import CONTEST_PROBLEM_IDS, MAX_INPUT_BYTES, validate_candidate, validate_contest_candidate
from harness.runner.runner import CONTEST_PROBLEMS_DIR

AnswerKind = Literal["exact", "float", "multiple"]

_SAMPLE_BLOCK_RE = re.compile(
    r"^\s*(?:\*\*)?(ввод|вывод|input|output)(?:\*\*)?:?[^\S\n]*\n"
    r"\s*\x60{3}[^\n]*\n(.*?)^\x60{3}[^\S\n]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_MULTIPLE_HINT_RE = re.compile(
    r"выведите\s+люб(?:ой|ую|ое|ые)|в\s+любом\s+порядке|любой\s+из\s+возможных|"
    r"несколько\s+возможных\s+ответов|any\s+valid|any\s+of\s+them|in\s+any\s+order",
    re.IGNORECASE,
)
_FLOAT_HINT_RE = re.compile(
    r"погрешност[ьи]|с\s+точностью|абсолютная\s+или\s+относительная|"
    r"relative\s+or\s+absolute\s+error|absolute\s+error|within\s+10\^",
    re.IGNORECASE,
)
_EPS_RE = re.compile(r"(?:10\s*\^\s*\{?\s*(-\d+)\s*\}?|1e(-\d+))", re.IGNORECASE)


@dataclass(frozen=True)
class OutputControl:
    input_text: str
    reference: str
    candidate: str
    accepted: bool


@dataclass(frozen=True)
class ProfileControls:
    valid_inputs: tuple[bytes, ...]
    invalid_inputs: tuple[bytes, ...]
    output_cases: tuple[OutputControl, ...] = ()


@dataclass(frozen=True)
class TaskProfile:
    problem_id: str
    validate: Callable[[bytes], None]
    checker: CheckerFn
    answer_kind: AnswerKind = "exact"
    max_input_bytes: int = MAX_INPUT_BYTES
    source: str = "fallback"  # "contest", "profile_json", "synthesized", "fallback"
    requires_checker: bool = False
    eps: float | None = None


def extract_samples(statement_path_or_text: Path | str) -> list[tuple[bytes, str]]:
    """Extract paired (input_bytes, expected_output_str) blocks from statement.md."""
    if isinstance(statement_path_or_text, Path):
        if not statement_path_or_text.is_file():
            return []
        text = statement_path_or_text.read_text(encoding="utf-8-sig")
    else:
        text = statement_path_or_text
    pending: bytes | None = None
    pairs: list[tuple[bytes, str]] = []
    for label, data in _SAMPLE_BLOCK_RE.findall(text):
        if label.lower() in {"ввод", "input"}:
            pending = data.encode("utf-8")
        elif pending is not None:
            pairs.append((pending, data))
            pending = None
    return pairs


def make_float_checker(eps: float = 1e-6) -> CheckerFn:
    """Compare output tokens with relative/absolute tolerance `eps` for numeric values."""

    def _check(input_text: str, expected_output: str, candidate_output: str) -> CheckResult:
        del input_text
        exp_tokens = expected_output.split()
        cand_tokens = candidate_output.split()
        if len(exp_tokens) != len(cand_tokens):
            return CheckResult(
                False,
                "WA",
                f"Token count mismatch: expected {len(exp_tokens)}, got {len(cand_tokens)}",
            )
        for idx, (exp_tok, cand_tok) in enumerate(zip(exp_tokens, cand_tokens)):
            try:
                exp_val = float(exp_tok)
                cand_val = float(cand_tok)
            except ValueError:
                if exp_tok != cand_tok:
                    return CheckResult(
                        False,
                        "WA",
                        f"Token mismatch at index {idx}: expected {exp_tok!r}, got {cand_tok!r}",
                    )
                continue
            if not (math.isfinite(exp_val) and math.isfinite(cand_val)):
                if exp_tok.lower() != cand_tok.lower():
                    return CheckResult(False, "WA", f"Non-finite float mismatch at index {idx}")
                continue
            if abs(exp_val - cand_val) > eps * max(1.0, abs(exp_val)):
                return CheckResult(
                    False,
                    "WA",
                    f"Float mismatch at index {idx}: expected {exp_val}, got {cand_val} (eps={eps:g})",
                )
        return CheckResult(True, "OK", f"Float token match within eps={eps:g}")

    return _check


def self_check(profile: TaskProfile, controls: ProfileControls) -> list[str]:
    """Verify input validator and output checker against positive and negative controls."""
    errors: list[str] = []
    for idx, data in enumerate(controls.valid_inputs):
        try:
            validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"valid_input[{idx}] rejected: {exc}")

    for idx, data in enumerate(controls.invalid_inputs):
        try:
            validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
        except Exception:  # noqa: BLE001
            continue
        errors.append(f"invalid_input[{idx}] was unexpectedly accepted")

    for idx, case in enumerate(controls.output_cases):
        try:
            res = profile.checker(case.input_text, case.reference, case.candidate)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"output_case[{idx}] raised checker exception: {exc}")
            continue
        if case.accepted and not res.ok:
            errors.append(f"output_case[{idx}] expected OK, got {res.verdict}: {res.reason}")
        elif not case.accepted and res.ok:
            errors.append(f"output_case[{idx}] expected rejection, got OK")

    return errors


def _make_integer_ranges_validator(
    ranges: list[tuple[int, int]],
    *,
    exact_count: bool = True,
) -> Callable[[bytes], None]:
    def validate(data: bytes) -> None:
        tokens = data.split()
        if exact_count and len(tokens) != len(ranges):
            raise ValueError(f"Expected {len(ranges)} tokens, got {len(tokens)}")
        for tok, (lo, hi) in zip(tokens, ranges):
            if not re.fullmatch(rb"[+-]?[0-9]{1,25}", tok):
                raise ValueError(f"Expected integer token, got {tok!r}")
            val = int(tok)
            if not lo <= val <= hi:
                raise ValueError(f"Value {val} outside [{lo}, {hi}]")

    return validate


def load_declarative_profile(
    problem_dir: Path,
    problem_id: str,
) -> tuple[TaskProfile, ProfileControls] | None:
    """Load profile.json or rehearsal.json if present next to statement.md."""
    samples = extract_samples(problem_dir / "statement.md")
    sample_inputs = tuple(inp for inp, _ in samples)

    profile_path = problem_dir / "profile.json"
    if profile_path.is_file():
        cfg = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        inp_cfg = cfg.get("input") or {}
        out_cfg = cfg.get("output") or {}
        max_bytes = int(cfg.get("max_input_bytes") or MAX_INPUT_BYTES)

        kind = inp_cfg.get("kind")
        if kind == "integer_tokens":
            count = int(inp_cfg["count"])
            lo = int(inp_cfg["min"])
            hi = int(inp_cfg["max"])
            ranges = [(lo, hi)] * count
            validate = _make_integer_ranges_validator(ranges)
            invalids: list[bytes] = [b"", f"{lo - 1}\n".encode("ascii")]
            if count > 1:
                invalids.append(f"{lo}\n".encode("ascii"))
        elif kind == "integer_ranges":
            ranges = [(int(a), int(b)) for a, b in inp_cfg["ranges"]]
            validate = _make_integer_ranges_validator(ranges)
            invalids = [b"", b"not_an_int\n"]
        else:
            def validate(data: bytes) -> None:
                data.decode("utf-8")

            invalids = [b""]

        out_kind: AnswerKind = out_cfg.get("kind", "exact")
        eps = float(out_cfg["eps"]) if out_kind == "float" else None
        checker = make_float_checker(eps or 1e-6) if out_kind == "float" else check_default_tokens
        out_controls = tuple(
            OutputControl(inp.decode("utf-8", errors="replace"), out, out, True)
            for inp, out in samples
        )
        profile = TaskProfile(
            problem_id=problem_id,
            validate=validate,
            checker=checker,
            answer_kind=out_kind,
            max_input_bytes=max_bytes,
            source="profile_json",
            requires_checker=(out_kind == "multiple"),
            eps=eps,
        )
        return profile, ProfileControls(sample_inputs, tuple(invalids), out_controls)

    rehearsal_path = problem_dir / "rehearsal.json"
    if rehearsal_path.is_file():
        cfg = json.loads(rehearsal_path.read_text(encoding="utf-8-sig"))
        ranges = [(int(a), int(b)) for a, b in cfg["integer_ranges"]]
        validate = _make_integer_ranges_validator(ranges)
        lo = ranges[0][0]
        invalids = (b"", f"{lo - 1}\n".encode("ascii"))
        out_controls = tuple(
            OutputControl(inp.decode("utf-8", errors="replace"), out, out, True)
            for inp, out in samples
        )
        profile = TaskProfile(
            problem_id=problem_id,
            validate=validate,
            checker=check_default_tokens,
            answer_kind="exact",
            max_input_bytes=MAX_INPUT_BYTES,
            source="profile_json",
        )
        return profile, ProfileControls(sample_inputs, invalids, out_controls)

    return None


def build_fallback_profile(
    problem_dir: Path,
    problem_id: str,
    *,
    problems_root: Path | None = None,
) -> tuple[TaskProfile, ProfileControls]:
    """Construct a trusted profile for bundled tasks or safe fallback for unseen tasks."""
    statement_path = problem_dir / "statement.md"
    statement = statement_path.read_text(encoding="utf-8-sig") if statement_path.is_file() else ""
    samples = extract_samples(statement)
    sample_inputs = tuple(inp for inp, _ in samples)
    out_controls = tuple(
        OutputControl(inp.decode("utf-8", errors="replace"), out, out, True)
        for inp, out in samples
    )

    is_bundled = (
        problems_root is not None
        and problems_root.resolve() == CONTEST_PROBLEMS_DIR.resolve()
        and problem_id in CONTEST_PROBLEM_IDS
    )
    if is_bundled:
        answer_kind: AnswerKind = "multiple" if problem_id in {"3", "7"} else "exact"
        profile = TaskProfile(
            problem_id=problem_id,
            validate=lambda data: validate_contest_candidate(problem_id, data),
            checker=get_checker(problem_id),
            answer_kind=answer_kind,
            max_input_bytes=MAX_INPUT_BYTES,
            source="contest",
            requires_checker=False,
        )
        return profile, ProfileControls(sample_inputs, (b"", b"\n"), out_controls)

    eps: float | None = None
    if _FLOAT_HINT_RE.search(statement):
        answer_kind = "float"
        m = _EPS_RE.search(statement)
        exp = int(m.group(1) or m.group(2)) if m else -6
        eps = 10.0**exp
        checker: CheckerFn = make_float_checker(eps)
        requires_checker = False
    elif _MULTIPLE_HINT_RE.search(statement):
        answer_kind = "multiple"
        checker = check_default_tokens
        requires_checker = True
    else:
        answer_kind = "exact"
        checker = check_default_tokens
        requires_checker = False

    def validate_utf8(data: bytes) -> None:
        data.decode("utf-8")

    profile = TaskProfile(
        problem_id=problem_id,
        validate=validate_utf8,
        checker=checker,
        answer_kind=answer_kind,
        max_input_bytes=MAX_INPUT_BYTES,
        source="fallback",
        requires_checker=requires_checker,
        eps=eps,
    )
    return profile, ProfileControls(sample_inputs, (b"", b"   \n"), out_controls)
