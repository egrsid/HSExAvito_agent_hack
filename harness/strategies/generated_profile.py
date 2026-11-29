"""Build and verify task profiles using the existing Qwen client and isolated worker."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from time import monotonic
from typing import Any

from harness.checkers import CheckResult, CheckerFn, check_default_tokens
from harness.input_gate import MAX_INPUT_BYTES
from harness.input_schema import InputSchema
from harness.strategies.isolated_worker import GeneratedProgram, IsolatedWorker, checked_call
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content
from harness.strategies.token_budget import TokenBudget, estimate_tokens
from harness.task_profile import (
    ANSWER_KINDS,
    WITNESS_KINDS,
    FloatTolerance,
    InconclusiveInput,
    OutputControl,
    ProfileControls,
    ProfileUncertain,
    TaskProfile,
    answer_format,
    check_float_witness,
    extract_samples,
    make_float_checker,
    restrict_profile,
    sample_controls,
    self_check,
    statement_header_checker,
    validate_batch_locally,
)

BOOTSTRAP_SYSTEM_PROMPT = """Построй профиль олимпиадной задачи по условию и коду эталона. Ответ — ТОЛЬКО JSON:
{"answer_kind":"exact|float|multiple|float_witness","eps":1e-6,
 "tolerance":"absolute|relative|either","input_schema":null,"validate_py":"","check_py":"",
 "unchecked_constraints":[],"invalid_inputs":[],
 "output_controls":[{"input":"…","reference":"…","candidate":"…","accepted":true}]}

Правила для validate_py (ОБЯЗАТЕЛЬНО):
1) Напиши быструю чистую Python-функцию `def validate_input(text):` (бросай `ValueError` при нарушении, возвращай `None` при успехе). Поле `input_schema` оставь `null` — используй обычный Python, он надёжнее для условных форматов (например `N=0` без следующей строки, токен `null`, мульти-тесты `t`, деревья, геометрия).
2) Сверь точный порядок чтения ввода с `reference_code`! ВСЕГДА разбирай ввод по токенам (`tokens = text.split()`), как `cin >>` в C++ — не требуй жёстких переносов строк (например, `N` и `root` могут стоять в одной строке или на разных), кроме задач на строки с пробелами или пустую строку при `N=0`. Проверяй границы всех чисел, зависимые границы (`1 <= u, v <= n`, `u != v`, `1 <= k <= n`, `l <= r`), счётчики, сумму `sum(n)` по тестам, уникальность, отсутствие лишних/недостающих токенов и структурные гарантии условия (связность/дерево проверяй за O(N); O(N^2)-проверку вроде непересечения делай для N<=500 и быстрой сеткой/интервалами для больших N).
3) Если конкретный вход вне области, для которой ты умеешь полностью проверить условие, бросай RuntimeError с причиной. Если правило нигде не проверяется, перечисли его в unchecked_constraints.
4) Дай 2-4 коротких `invalid_inputs`, нарушающих по одному ограничению. Никакой сети, файлов, os/sys/open.

Правила для ответа (`answer_kind` и `check_py`):
- `exact`: ответ однозначен (числа, строки, YES/NO, отсортированный массив). `check_py` оставь `""`.
- `float`: вещественный ответ с заданной погрешностью `eps`. `check_py` оставь `""`.
- `multiple` / `float_witness`: допустимо несколько верных ответов или свидетельство (раскраска, набор номеров, порядок). Напиши `def check_output(inp, ref, cand) -> tuple[bool, str]` — проверь оптимум/заголовок против `ref` и все свойства свидетельства `cand`. Дай 1 альтернативный допустимый и 1 испорченный ответ в `output_controls` для реального примера из условия.
"""


def _worker_timeout(deadline: float | None, default_s: float = 2.5) -> float:
    remaining = default_s if deadline is None else min(default_s, deadline - monotonic())
    if remaining < 0.05:
        raise ProfileUncertain("Profile worker deadline exceeded")
    return remaining


def _worker_validator(
    worker: IsolatedWorker, program: GeneratedProgram, deadline: float | None,
) -> Callable[[bytes], None]:
    def validate(data: bytes) -> None:
        text = data.decode("utf-8")
        try:
            result = checked_call(worker, program, {"input": text}, timeout_s=_worker_timeout(deadline))
        except (OSError, ValueError) as exc:
            raise ProfileUncertain(str(exc)) from exc
        valid = result.get("valid")
        if valid is False:
            raise ValueError(str(result.get("reason") or "Validator rejected the input"))
        if valid is not True:
            raise ProfileUncertain("Invalid worker validator result")

    return validate


def _worker_batch_validator(
    worker: IsolatedWorker, source: str, deadline: float | None,
) -> Callable[[list[bytes]], list[str | None]]:
    batch_prog = GeneratedProgram(source, "validate_batch")

    def validate_batch(items: list[bytes]) -> list[str | None]:
        result: list[str | None] = [None] * len(items)
        pending: list[tuple[int, str]] = []
        for idx, data in enumerate(items):
            try:
                pending.append((idx, data.decode("utf-8")))
            except UnicodeDecodeError as exc:
                result[idx] = str(exc)
        if not pending:
            return result

        # Isolate a failed item without restarting the worker for every healthy input.
        batch_deadline = monotonic() + 5.0
        if deadline is not None:
            batch_deadline = min(batch_deadline, deadline)
        remaining_calls = 15

        def scan(chunk: list[tuple[int, str]], chunk_deadline: float) -> None:
            nonlocal remaining_calls
            try:
                if remaining_calls == 0:
                    raise ProfileUncertain("Batch validation retry limit exceeded")
                remaining_calls -= 1
                # Leave time to isolate a slow item before using the entire chunk's allowance.
                remaining = _worker_timeout(chunk_deadline, default_s=5.0)
                timeout = max(0.05, remaining / 2) if len(chunk) > 1 else remaining
                response = checked_call(
                    worker, batch_prog, {"inputs": [text for _, text in chunk]},
                    timeout_s=timeout, max_output_bytes=8_000_000,
                )
                entries = response.get("results")
                if not isinstance(entries, list) or len(entries) != len(chunk):
                    raise ProfileUncertain("Invalid batch validation response")
            except (OSError, ValueError) as exc:
                now = monotonic()
                if len(chunk) > 1 and remaining_calls >= 2 and now < chunk_deadline - 0.1:
                    mid = len(chunk) // 2
                    scan(chunk[:mid], (now + chunk_deadline) / 2)
                    scan(chunk[mid:], chunk_deadline)
                else:
                    for idx, _ in chunk:
                        result[idx] = InconclusiveInput(str(exc) or type(exc).__name__)
                return

            for (idx, _), entry in zip(chunk, entries):
                valid = entry.get("valid") if isinstance(entry, dict) else None
                if valid is False:
                    reason = str(entry.get("reason") or "Validator rejected input")
                    result[idx] = (
                        InconclusiveInput(reason) if reason == "validate_input must return None or bool" else reason
                    )
                elif valid is not True:
                    result[idx] = InconclusiveInput("Invalid item validation response")

        scan(pending, batch_deadline)
        return result

    return validate_batch


def _worker_checker(
    worker: IsolatedWorker, program: GeneratedProgram, deadline: float | None,
) -> CheckerFn:
    def check(input_text: str, expected_output: str, candidate_output: str) -> CheckResult:
        try:
            result = checked_call(
                worker, program,
                {"input": input_text, "expected": expected_output, "candidate": candidate_output},
                timeout_s=_worker_timeout(deadline),
            )
        except (OSError, ValueError, ProfileUncertain) as exc:
            return CheckResult(False, "CHECKER_ERROR", str(exc))
        ok = result.get("ok")
        if type(ok) is not bool:
            return CheckResult(False, "CHECKER_ERROR", "Checker must return a boolean verdict")
        reason = str(result.get("reason") or ("OK" if ok else "WA"))
        return CheckResult(ok, "OK" if ok else "WA", reason)

    return check


def _witness_controls(
    items: Any, samples: list[tuple[bytes, str]], *, float_witness: bool,
    eps: float | None, tolerance: FloatTolerance,
    validate: Callable[[bytes], None],
    reference_output: Callable[[bytes, float | None], str | None] | None,
    deadline: float | None,
) -> list[OutputControl]:
    anchors = {tuple(inp.decode().split()): (inp, out) for inp, out in samples}
    controls: list[OutputControl] = []
    accepted: set[tuple[str, ...]] = set()
    rejected: set[tuple[str, ...]] = set()
    compare = make_float_checker(eps, tolerance) if float_witness else None
    for item in items[:12]:
        if not isinstance(item, dict) or type(item.get("accepted")) is not bool:
            continue
        inp, cand = item.get("input"), item.get("candidate")
        if not isinstance(inp, str) or not isinstance(cand, str):
            continue
        key = tuple(inp.split())
        if key not in anchors and reference_output is not None and key:
            data = inp.encode()
            validate(data)
            if deadline is not None and monotonic() >= deadline:
                raise ProfileUncertain("Deadline reached before obtaining reference output for controls")
            output = reference_output(data, deadline)
            if output is not None:
                anchors[key] = (data, output)
        if key not in anchors:
            continue
        data, reference = anchors[key]
        if not cand.strip() or cand.split() == reference.split():
            continue
        if compare is not None:
            ref_tokens, cand_tokens = reference.split(), cand.split()
            if len(ref_tokens) < 2 or len(cand_tokens) < 2 or not compare(inp, ref_tokens[0], cand_tokens[0]).ok:
                continue
            if cand_tokens[1:] == ref_tokens[1:]:
                continue
        controls.append(OutputControl(data.decode(), reference, cand, item["accepted"]))
        (accepted if item["accepted"] else rejected).add(key)
    if not accepted.intersection(rejected):
        raise ValueError("Witness checker needs an alternative and a corrupt witness anchored to the same reference")
    return controls


def _parse_profile(
    problem_id: str, parsed: dict[str, Any], statement: str, worker: IsolatedWorker,
    deadline: float | None,
    reference_output: Callable[[bytes, float | None], str | None] | None,
) -> tuple[TaskProfile, ProfileControls]:
    raw_unchecked = parsed.get("unchecked_constraints") or []
    limitations: list[str] = [str(x) for x in raw_unchecked if x] if isinstance(raw_unchecked, list) else [str(raw_unchecked)]

    detected, inferred_eps, inferred_tolerance = answer_format(statement)
    answer_kind = parsed.get("answer_kind")
    if answer_kind not in ANSWER_KINDS:
        answer_kind = detected
    if detected in WITNESS_KINDS and answer_kind not in WITNESS_KINDS:
        answer_kind = detected
    eps = inferred_eps or float(parsed.get("eps", 1e-6)) if answer_kind in {"float", "float_witness"} else None
    tolerance = inferred_tolerance if detected in {"float", "float_witness"} else parsed.get("tolerance", "either")
    if tolerance not in {"absolute", "relative", "either"}:
        tolerance = "either"

    samples = extract_samples(statement)
    if not samples:
        raise ValueError("No official input/output examples for profile self-check")

    schema_cfg = parsed.get("input_schema")
    schema = None
    if isinstance(schema_cfg, dict) and schema_cfg.get("kind") == "records":
        try:
            schema = InputSchema.from_config(schema_cfg)
        except (ValueError, KeyError, TypeError):
            schema = None

    source = parsed.get("validate_py") or ""
    if not isinstance(source, str) or (not source.strip() and schema is None):
        raise ValueError("Missing input schema or validator")
    # IMPORTANT: Never bake Phase-0 bootstrap deadline into runtime profile.validate/checker!
    # Runtime calls use a fresh per-call timeout so the profile stays alive across Phases 2-4.
    extension = _worker_validator(worker, GeneratedProgram(source, "validate_input"), None) if source.strip() else None
    batch_ext = _worker_batch_validator(worker, source, None) if source.strip() else None

    def validate_schema(data: bytes) -> None:
        if schema is not None:
            schema.validate(data)

    def validate(data: bytes) -> None:
        validate_schema(data)
        if extension is not None:
            extension(data)

    def validate_batch(items: list[bytes]) -> list[str | None]:
        errs = validate_batch_locally(items, validate=validate_schema)
        if batch_ext is not None:
            pending_idx = [i for i, e in enumerate(errs) if e is None]
            if pending_idx:
                sub_res = batch_ext([items[i] for i in pending_idx])
                for i, r in zip(pending_idx, sub_res):
                    errs[i] = r
        return errs

    controls = list(sample_controls(samples))
    checker = check_default_tokens
    requires_checker = False
    if answer_kind == "float":
        checker = make_float_checker(eps, tolerance)
    elif answer_kind in WITNESS_KINDS:
        witness_source = parsed.get("check_py")
        if isinstance(witness_source, str) and witness_source.strip():
            cand_checker = _worker_checker(worker, GeneratedProgram(witness_source, "check_output"), None)
            if answer_kind == "float_witness":
                cand_checker = check_float_witness(cand_checker, eps, tolerance)
            try:
                w_controls = _witness_controls(
                    parsed.get("output_controls") or [], samples,
                    float_witness=answer_kind == "float_witness", eps=eps, tolerance=tolerance,
                    validate=validate, reference_output=reference_output, deadline=deadline,
                )
            except (ValueError, ProfileUncertain) as exc:
                # Keep the validator, degrade only witness checker to Tier-1 objective checker!
                limitations.append(f"Witness checker self-check incomplete ({exc}); using Tier-1 objective check")
                checker = statement_header_checker(statement, answer_kind, eps, tolerance)
                requires_checker = True
            else:
                checker = cand_checker
                controls.extend(w_controls)
        else:
            limitations.append("No custom witness checker synthesized; using Tier-1 objective check")
            checker = statement_header_checker(statement, answer_kind, eps, tolerance)
            requires_checker = True

    valid_inputs = tuple(inp for inp, _ in samples)
    invalids = [b"", b"   \n"]
    for data in valid_inputs[:2]:
        if schema is not None:
            try:
                invalids.extend(schema.invalid_controls(data))
            except ValueError:
                pass
        else:
            tokens = data.split()
            truncated = data.rsplit(maxsplit=1)[0] if len(tokens) > 1 else b""
            invalids.extend((data + b"\n0\n", truncated + b"\n"))
    for item in (parsed.get("invalid_inputs") or [])[:8]:
        if isinstance(item, str) and item.strip():
            invalids.append(item.encode("utf-8"))

    profile = TaskProfile(
        problem_id=problem_id,
        validate=validate,
        checker=checker,
        answer_kind=answer_kind,
        max_input_bytes=MAX_INPUT_BYTES,
        source="synthesized",
        requires_checker=requires_checker,
        eps=eps,
        schema=schema,
        input_trust="self_checked",
        limitations=tuple(dict.fromkeys(limitations)),
        validate_batch=validate_batch,
        unchecked_constraints=tuple(str(item) for item in raw_unchecked if item)
            if isinstance(raw_unchecked, list) else (str(raw_unchecked),),
    )
    if requires_checker:
        controls = [case for case in controls if case.accepted or not case.candidate]
    return profile, ProfileControls(valid_inputs, tuple(dict.fromkeys(invalids)), tuple(controls))


def bootstrap_profile_with_qwen(
    problem_id: str,
    statement: str,
    reference_src: str,
    *,
    budget: TokenBudget | None = None,
    worker: IsolatedWorker | None = None,
    raw_replies: list[dict[str, Any]] | None = None,
    fallback_profile: TaskProfile | None = None,
    deadline: float | None = None,
    request: Callable[[str, dict[str, Any], float | None], dict[str, Any]] | None = None,
    reference_output: Callable[[bytes, float | None], str | None] | None = None,
) -> tuple[TaskProfile | None, list[str], QwenUsage]:
    """Synthesize a profile, run independent controls, and give Qwen one repair attempt.

    A shared request gateway may be supplied by the caller along with the absolute
    monotonic deadline. The gateway owns token accounting when one is supplied.
    The optional reference callback executes the reference for additional controls.
    """
    iso = worker or IsolatedWorker()
    total_usage = QwenUsage()
    errors: list[str] = []
    last_validate_py = ""
    for attempt in range(3):
        if deadline is not None and deadline - monotonic() < 0.05:
            errors.append("Profile bootstrap deadline exceeded")
            break
        if raw_replies is not None and attempt >= len(raw_replies):
            break
        payload: dict[str, Any] = {"statement": statement, "reference_code": reference_src}
        if errors:
            payload["repair_errors"] = "; ".join(errors[:5])
            if last_validate_py:
                payload["previous_validate_py"] = last_validate_py[:2400]
            payload["repair_instruction"] = (
                "Fix ONLY the reported self-check / parsing errors while keeping all valid sample checks passing."
            )

        reservation = None
        if raw_replies is None and request is None and budget is not None:
            est_in = estimate_tokens(BOOTSTRAP_SYSTEM_PROMPT) + estimate_tokens(payload)
            reservation = budget.reserve(est_in, 1800)
            if reservation is None:
                errors.append("Token budget exhausted during profile bootstrap")
                break

        usage = None
        try:
            if raw_replies is not None:
                raw = raw_replies[attempt]
            elif request is not None:
                raw = request(BOOTSTRAP_SYSTEM_PROMPT, payload, deadline)
            else:
                remaining = 90.0 if deadline is None else max(0.05, deadline - monotonic() - 1.0)
                timeout = min(90.0, remaining)
                raw = call_qwen(BOOTSTRAP_SYSTEM_PROMPT, payload, max_tokens=1800, timeout=timeout)
            usage = QwenUsage.from_dict(raw.get("usage"))
            parsed, _ = extract_json_content(raw)
            if isinstance(parsed.get("validate_py"), str) and parsed["validate_py"].strip():
                last_validate_py = parsed["validate_py"].strip()
            profile, controls = _parse_profile(problem_id, parsed, statement, iso, deadline, reference_output)
            errors = self_check(profile, replace(controls, output_cases=()), deadline=deadline)
            if not errors:
                errors = self_check(profile, ProfileControls((), (), controls.output_cases), deadline=deadline)
                if errors and profile.answer_kind in WITNESS_KINDS and not profile.requires_checker:
                    _, _, tolerance = answer_format(statement)
                    profile = replace(
                        profile,
                        checker=statement_header_checker(statement, profile.answer_kind, profile.eps, tolerance),
                        requires_checker=True,
                        limitations=(*profile.limitations, "Witness checker failed controls: " + "; ".join(errors)),
                    )
                    partial_controls = tuple(case for case in sample_controls(extract_samples(statement))
                                             if case.accepted or not case.candidate)
                    errors = self_check(profile, ProfileControls((), (), partial_controls), deadline=deadline)
        except (ValueError, TypeError, LookupError, AttributeError, OSError, ProfileUncertain) as exc:
            errors = [f"Profile bootstrap failed: {exc}"]
        finally:
            if reservation is not None:
                budget.reconcile(reservation, usage)
            if usage is not None:
                total_usage = QwenUsage(
                    total_usage.prompt_tokens + usage.prompt_tokens,
                    total_usage.completion_tokens + usage.completion_tokens,
                    total_usage.total_tokens + usage.total_tokens,
                )
        if not errors:
            return profile, [], total_usage

    errors = errors or ["No verified profile was produced"]
    return (restrict_profile(fallback_profile, errors) if fallback_profile else None), errors, total_usage
