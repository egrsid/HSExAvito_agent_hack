"""Task input/output profiles, declarative loaders, statement sample extraction, and self-check gate."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Literal

from harness.checkers import CheckResult, CheckerFn, check_default_tokens, get_checker
from harness.input_gate import (
    CONTEST_PROBLEM_IDS, MAX_INPUT_BYTES, InputBudgetExceeded, validate_candidate, validate_contest_candidate,
)
from harness.input_schema import InputSchema
from harness.runner.runner import CONTEST_PROBLEMS_DIR

AnswerKind = Literal["exact", "float", "multiple", "float_witness"]
FloatTolerance = Literal["absolute", "relative", "either"]
ANSWER_KINDS = {"exact", "float", "multiple", "float_witness"}
WITNESS_KINDS = {"multiple", "float_witness"}

_SAMPLE_BLOCK_RE = re.compile(
    r"^[^\S\n]*(?:#{1,6}\s+)?(?:\*\*)?(ввод|вывод|входные данные|выходные данные|input|output)"
    r"(?:\s+\d+)?(?:\*\*)?:?[^\S\n]*\n"
    r"\s*\x60{3}[^\n]*\n(.*?)^\x60{3}[^\S\n]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_MULTIPLE_HINT_RE = re.compile(
    r"выведите\s+люб(?:ой|ую|ое|ые)|в\s+любом\s+порядке|любой\s+из\s+возможных|"
    r"несколько\s+возможных\s+ответов|any\s+valid|any\s+of\s+them|in\s+any\s+order|"
    r"(?:print|output|return)\s+any\b",
    re.IGNORECASE,
)
_FLOAT_HINT_RE = re.compile(
    r"погрешност[ьи]|с\s+точностью|абсолютная\s+или\s+относительная|"
    r"relative\s+or\s+absolute\s+error|absolute\s+error|within\s+10\^",
    re.IGNORECASE,
)
_EPS_RE = re.compile(r"(?:10\s*\^\s*\{?\s*(-\d+)\s*\}?|1e(-\d+))", re.IGNORECASE)
_OUTPUT_HEADING = re.compile(r"^#{1,6}\s+(?:формат вывода|выходные данные|output(?: format)?)\s*$", re.I | re.M)
_EXAMPLES_HEADING = re.compile(r"^#{1,6}\s+(?:примеры?|examples?|samples?)\b", re.I | re.M)
_WITNESS_HINT = re.compile(r"раскраск|свидетельств|witness|coloring|assignment", re.I)
_ABSOLUTE_HINT = re.compile(r"абсолютн|absolute", re.I)
_RELATIVE_HINT = re.compile(r"относительн\w*\s+погрешност|relative\s+(?:error|or|and)", re.I)


class ProfileUncertain(InputBudgetExceeded):
    """No validation verdict was reached, for example because a worker timed out."""


class InconclusiveInput(str):
    """A batch entry whose input validity could not be determined."""


def validate_batch_locally(
    items: list[bytes], *, validate: Callable[[bytes], None], max_input_bytes: int = MAX_INPUT_BYTES,
) -> list[str | None]:
    results: list[str | None] = []
    for data in items:
        try:
            validate_candidate(data, validate=validate, max_input_bytes=max_input_bytes)
        except ProfileUncertain as exc:
            results.append(InconclusiveInput(str(exc) or type(exc).__name__))
        except ValueError as exc:
            results.append(str(exc) or type(exc).__name__)
        else:
            results.append(None)
    return results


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
    schema: InputSchema | None = None
    input_trust: Literal["trusted", "self_checked", "uncertain"] = "trusted"
    limitations: tuple[str, ...] = ()
    validate_batch: Callable[[list[bytes]], list[str | None]] | None = None
    unchecked_constraints: tuple[str, ...] = ()

    def confirmation_issue(self, verdict: str, *, objective_mismatch: bool = False) -> str | None:
        if self.input_trust == "uncertain":
            return "; ".join(self.limitations) or "Input constraints could not be validated"
        if self.unchecked_constraints:
            return "Unchecked input constraints: " + "; ".join(self.unchecked_constraints)
        if self.requires_checker and verdict == "WA" and not objective_mismatch:
            return "Output checker needs independent verification"
        return None


_SENTINEL_TOKENS = frozenset({"YES", "NO", "-1", "IMPOSSIBLE", "NONE"})
_STRICT_INT_RE = re.compile(r"^[+-]?\d{1,25}$")


def make_header_witness_checker(
    answer_kind: AnswerKind,
    eps: float | None = 1e-6,
    tolerance: FloatTolerance = "either",
    *,
    count_after_yes: bool = True,
    fixed_witness_length: bool = True,
) -> CheckerFn:
    """Tier-1 objective checker for multi-answer tasks when a full witness checker is unavailable.

    Catches objective / feasibility mismatches (YES vs NO, wrong float optimum R, wrong optimal
    count after YES) with zero false positives on valid alternative witnesses.
    """
    eff_eps = eps if eps is not None else 1e-6
    float_cmp = make_float_checker(eff_eps, tolerance) if answer_kind == "float_witness" else None

    def _check(input_text: str, expected_output: str, candidate_output: str) -> CheckResult:
        exp_toks = expected_output.split()
        cand_toks = candidate_output.split()
        if not exp_toks and not cand_toks:
            return CheckResult(True, "OK", "Both empty")
        if bool(exp_toks) != bool(cand_toks):
            return CheckResult(
                False,
                "WA",
                "Empty vs non-empty output mismatch",
                details={"tier1_objective": True},
            )
        exp0 = exp_toks[0].upper()
        cand0 = cand_toks[0].upper()
        if exp0 in _SENTINEL_TOKENS or cand0 in _SENTINEL_TOKENS:
            if exp0 != cand0:
                return CheckResult(
                    False,
                    "WA",
                    f"Feasibility header mismatch: expected {exp_toks[0]!r}, got {cand_toks[0]!r}",
                    details={"tier1_objective": True},
                )
            if (
                count_after_yes and exp0 == "YES"
                and len(exp_toks) >= 2
                and len(cand_toks) >= 2
                and _STRICT_INT_RE.match(exp_toks[1])
                and _STRICT_INT_RE.match(cand_toks[1])
            ):
                if int(exp_toks[1]) != int(cand_toks[1]):
                    return CheckResult(
                        False,
                        "WA",
                        f"Optimal count/value after YES mismatch: expected {exp_toks[1]!r}, got {cand_toks[1]!r}",
                        details={"tier1_objective": True},
                    )
                if fixed_witness_length and len(cand_toks) != len(exp_toks):
                    return CheckResult(
                        False,
                        "WA",
                        f"Output token count mismatch after YES {exp_toks[1]}: expected {len(exp_toks)}, got {len(cand_toks)}",
                        details={"tier1_objective": True},
                    )
            elif fixed_witness_length and len(exp_toks) == 1 and len(cand_toks) != 1:
                return CheckResult(
                    False,
                    "WA",
                    f"Unexpected trailing tokens after {exp_toks[0]!r}",
                    details={"tier1_objective": True},
                )
            return CheckResult(True, "OK", "Tier-1 feasibility/objective header matched")

        if float_cmp is not None:
            res = float_cmp(input_text, exp_toks[0], cand_toks[0])
            if not res.ok:
                return CheckResult(False, "WA", res.reason, details={"tier1_objective": True})
            if fixed_witness_length and len(cand_toks) != len(exp_toks):
                return CheckResult(
                    False,
                    "WA",
                    f"Witness token count mismatch: expected {len(exp_toks)}, got {len(cand_toks)}",
                    details={"tier1_objective": True},
                )
            return CheckResult(True, "OK", "Tier-1 float objective and token count matched")

        return CheckResult(True, "OK", "Tier-1 check passed; witness requires custom checker")

    return _check


def restrict_profile(profile: TaskProfile, reasons: list[str]) -> TaskProfile:
    needs_checker = profile.answer_kind in WITNESS_KINDS
    checker = (
        make_header_witness_checker(
            profile.answer_kind, profile.eps, count_after_yes=False, fixed_witness_length=False,
        )
        if needs_checker and profile.checker is check_default_tokens
        else profile.checker
    )
    return replace(
        profile,
        checker=checker,
        input_trust="uncertain",
        requires_checker=needs_checker,
        limitations=tuple(dict.fromkeys((*profile.limitations, *reasons))),
    )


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
        if label.lower() in {"ввод", "входные данные", "input"}:
            pending = data.encode("utf-8")
        elif pending is not None:
            pairs.append((pending, data))
            pending = None
    return pairs


def make_float_checker(eps: float = 1e-6, tolerance: FloatTolerance = "either") -> CheckerFn:
    """Compare output tokens with relative/absolute tolerance `eps` for numeric values."""
    if not math.isfinite(eps) or eps <= 0 or tolerance not in {"absolute", "relative", "either"}:
        raise ValueError("Invalid float tolerance")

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
            except ValueError:
                if exp_tok != cand_tok:
                    return CheckResult(
                        False,
                        "WA",
                        f"Token mismatch at index {idx}: expected {exp_tok!r}, got {cand_tok!r}",
                    )
                continue
            if not math.isfinite(exp_val):
                return CheckResult(False, "CHECKER_ERROR", f"Non-finite reference number at index {idx}")
            try:
                cand_val = float(cand_tok)
            except ValueError:
                return CheckResult(False, "WA", f"Expected a numeric token at index {idx}")
            scale = {"absolute": 1.0, "relative": abs(exp_val), "either": max(1.0, abs(exp_val))}[tolerance]
            if not math.isfinite(cand_val) or abs(exp_val - cand_val) > eps * scale:
                return CheckResult(
                    False,
                    "WA",
                    f"Float mismatch at index {idx}: expected {exp_val}, got {cand_val} (eps={eps:g})",
                )
        return CheckResult(True, "OK", f"Float token match within eps={eps:g}")

    return _check


def check_float_witness(checker: CheckerFn, eps: float, tolerance: FloatTolerance) -> CheckerFn:
    compare = make_float_checker(eps, tolerance)

    def check(input_text: str, reference: str, candidate: str) -> CheckResult:
        expected = reference.split(maxsplit=1)
        actual = candidate.split(maxsplit=1)
        try:
            reference_numeric = bool(expected) and math.isfinite(float(expected[0]))
        except ValueError:
            reference_numeric = False
        if not reference_numeric:
            return CheckResult(False, "CHECKER_ERROR", "Missing or invalid reference objective")
        if not actual:
            return CheckResult(False, "WA", "Missing objective")
        result = compare(input_text, expected[0], actual[0])
        return checker(input_text, reference, candidate) if result.ok else result

    return check


def _output_section(statement: str, *, default: str) -> str:
    heading = _OUTPUT_HEADING.search(statement)
    return _EXAMPLES_HEADING.split(statement[heading.end():] if heading else default, maxsplit=1)[0]


def answer_format(statement: str) -> tuple[AnswerKind, float | None, FloatTolerance]:
    text = _output_section(statement, default=statement)
    if _FLOAT_HINT_RE.search(text) or re.search(r"(?:within\s+1e-\d+|погрешност\w+)", text, re.I):
        witness = _MULTIPLE_HINT_RE.search(text) or _WITNESS_HINT.search(text)
        epsilon = _EPS_RE.search(text)
        eps = 10.0 ** max(-300, int(epsilon.group(1) or epsilon.group(2))) if epsilon else None
        absolute = bool(_ABSOLUTE_HINT.search(text))
        relative = bool(_RELATIVE_HINT.search(text))
        # In Russian, "относительно оптимальной" describes the baseline, not the tolerance metric.
        mode: FloatTolerance = "either" if absolute == relative else "absolute" if absolute else "relative"
        return ("float_witness" if witness else "float"), eps, mode
    return ("multiple" if _MULTIPLE_HINT_RE.search(text) else "exact"), None, "either"


def statement_header_checker(
    statement: str, kind: AnswerKind, eps: float | None, tolerance: FloatTolerance,
) -> CheckerFn:
    output = _output_section(statement, default="")
    count_after_yes = bool(re.search(
        r"(?:втор[а-я]+\s+строк[а-я]+[^.\n]*минимальн[а-я]+\s+(?:число|количество)"
        r"|(?:second line|line 2)[^.\n]*minimum (?:number|count))",
        output, re.I,
    ))
    return make_header_witness_checker(
        kind, eps, tolerance, count_after_yes=count_after_yes, fixed_witness_length=False,
    )


def self_check(profile: TaskProfile, controls: ProfileControls, *, deadline: float | None = None) -> list[str]:
    """Verify input validator and output checker against positive and negative controls."""
    errors: list[str] = []
    if profile.validate_batch is not None:
        all_inputs = [*controls.valid_inputs, *controls.invalid_inputs]
        n_valid = len(controls.valid_inputs)
        if all_inputs:
            if deadline is not None and monotonic() >= deadline:
                return ["Profile self-check exceeded deadline"]
            try:
                batch_errs = profile.validate_batch(all_inputs)
            except (ValueError, RuntimeError, OSError) as exc:
                return [f"Batch validation was inconclusive: {exc}"]
            if len(batch_errs) != len(all_inputs):
                return ["Batch validator returned the wrong number of results"]
            for idx, err in enumerate(batch_errs[:n_valid]):
                if isinstance(err, InconclusiveInput):
                    errors.append(f"valid_input[{idx}] validation was inconclusive: {err}")
                elif err is not None:
                    errors.append(f"valid_input[{idx}] rejected: {err}")
            for idx, err in enumerate(batch_errs[n_valid:]):
                if isinstance(err, InconclusiveInput):
                    errors.append(f"invalid_input[{idx}] validation was inconclusive: {err}")
                elif err is None:
                    errors.append(f"invalid_input[{idx}] was unexpectedly accepted")
    else:
        for idx, data in enumerate(controls.valid_inputs):
            if deadline is not None and monotonic() >= deadline:
                return [*errors, "Profile self-check exceeded deadline"]
            try:
                validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"valid_input[{idx}] rejected: {exc}")

        for idx, data in enumerate(controls.invalid_inputs):
            if deadline is not None and monotonic() >= deadline:
                return [*errors, "Profile self-check exceeded deadline"]
            try:
                validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            except ProfileUncertain as exc:
                errors.append(f"invalid_input[{idx}] validation was inconclusive: {exc}")
                continue
            except ValueError:
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"invalid_input[{idx}] validation was inconclusive: {exc}")
                continue
            errors.append(f"invalid_input[{idx}] was unexpectedly accepted")

    for idx, case in enumerate(controls.output_cases):
        if deadline is not None and monotonic() >= deadline:
            return [*errors, "Profile self-check exceeded deadline"]
        try:
            res = profile.checker(case.input_text, case.reference, case.candidate)
            verdict = res.verdict
            accepted = res.ok
        except Exception as exc:  # noqa: BLE001
            errors.append(f"output_case[{idx}] raised checker exception: {exc}")
            continue
        if verdict not in {"OK", "WA"} or accepted is not (verdict == "OK"):
            errors.append(f"output_case[{idx}] checker was inconclusive: {verdict}: {res.reason}")
        elif case.accepted and not accepted:
            errors.append(f"output_case[{idx}] expected OK, got {res.verdict}: {res.reason}")
        elif not case.accepted and res.ok:
            errors.append(f"output_case[{idx}] expected rejection, got OK")

    return errors


def sample_controls(samples: list[tuple[bytes, str]]) -> tuple[OutputControl, ...]:
    controls: list[OutputControl] = []
    for data, output in samples:
        text = data.decode("utf-8")
        controls.append(OutputControl(text, output, output, True))
        if output.split():
            controls.extend((
                OutputControl(text, output, "", False),
                OutputControl(text, output, output + "\n0\n", False),
            ))
    return tuple(controls)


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
    statement_path = problem_dir / "statement.md"
    statement = statement_path.read_text(encoding="utf-8-sig") if statement_path.is_file() else ""
    samples = extract_samples(statement)
    sample_inputs = tuple(inp for inp, _ in samples)

    profile_path = problem_dir / "profile.json"
    if profile_path.is_file():
        cfg = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        inp_cfg = cfg.get("input") or {}
        out_cfg = cfg.get("output") or {}
        max_bytes = int(cfg.get("max_input_bytes") or MAX_INPUT_BYTES)

        schema = None
        kind = inp_cfg.get("kind")
        if kind == "records":
            schema = InputSchema.from_config(inp_cfg)
            validate = schema.validate
            invalids = [b""]
        elif kind == "integer_tokens":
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
            raise ValueError(f"Unknown input schema: {kind!r}")

        if schema is None:
            schema = InputSchema.from_config({"fields": [
                {"name": f"token_{i}", "min": lo, "max": hi} for i, (lo, hi) in enumerate(ranges)
            ]})
        for data in sample_inputs[:2]:
            try:
                invalids.extend(schema.invalid_controls(data))
            except ValueError:
                pass  # The positive self-check reports a schema that rejects the example.

        out_kind: AnswerKind = out_cfg.get("kind", "exact")
        if out_kind not in ANSWER_KINDS:
            raise ValueError(f"Unknown output kind: {out_kind!r}")
        detected, inferred_eps, tolerance = answer_format(statement)
        if detected in WITNESS_KINDS:
            out_kind = detected
        eps = inferred_eps or float(out_cfg.get("eps", 1e-6)) if out_kind in {"float", "float_witness"} else None
        if out_kind == "float":
            checker = make_float_checker(eps, out_cfg.get("tolerance", tolerance))
        elif out_kind in WITNESS_KINDS:
            checker = statement_header_checker(statement, out_kind, eps, out_cfg.get("tolerance", tolerance))
        else:
            checker = check_default_tokens
        profile = TaskProfile(
            problem_id=problem_id,
            validate=validate,
            checker=checker,
            answer_kind=out_kind,
            max_input_bytes=max_bytes,
            source="profile_json",
            requires_checker=out_kind in WITNESS_KINDS,
            eps=eps,
            schema=schema,
        )
        controls = sample_controls(samples)
        if profile.requires_checker:
            controls = tuple(case for case in controls if case.accepted or not case.candidate)
        return profile, ProfileControls(sample_inputs, tuple(dict.fromkeys(invalids)), controls)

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

    from harness.final_profiles import load_final_profile

    return load_final_profile(problem_dir, problem_id, statement, samples)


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
    out_controls = sample_controls(samples)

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

    answer_kind, eps, tolerance = answer_format(statement)
    if answer_kind == "float":
        checker = make_float_checker(eps or 1e-6, tolerance)
    elif answer_kind in WITNESS_KINDS:
        checker = statement_header_checker(statement, answer_kind, eps, tolerance)
    else:
        checker = check_default_tokens

    def validate_utf8(data: bytes) -> None:
        data.decode("utf-8")

    profile = TaskProfile(
        problem_id=problem_id,
        validate=validate_utf8,
        checker=checker,
        answer_kind=answer_kind,
        max_input_bytes=MAX_INPUT_BYTES,
        source="fallback",
        requires_checker=answer_kind in WITNESS_KINDS,
        eps=eps,
        input_trust="uncertain",
        limitations=("No validator for the task's input constraints",),
    )
    return profile, ProfileControls(sample_inputs, (b"", b"   \n"), out_controls)
