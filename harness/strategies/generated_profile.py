"""Phase 0 LLM Auto-Bootstrapper: synthesize and self-check validator/checker in isolation."""

from __future__ import annotations

import json
from typing import Any

from harness.checkers import CheckResult, CheckerFn, check_default_tokens
from harness.input_gate import MAX_INPUT_BYTES
from harness.strategies.isolated_worker import GeneratedProgram, IsolatedWorker, checked_call
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content
from harness.strategies.token_budget import TokenBudget, estimate_tokens
from harness.task_profile import (
    AnswerKind,
    OutputControl,
    ProfileControls,
    TaskProfile,
    extract_samples,
    make_float_checker,
    self_check,
)

BOOTSTRAP_SYSTEM_PROMPT = (
    "Ты эксперт по олимпиадным задачам. По условию задачи и эталону построй строгий Python-профиль.\n"
    "Верни ТОЛЬКО JSON вида:\n"
    '{"answer_kind":"exact|float|multiple",'
    '"eps":1e-6,'
    '"validate_py":"def validate_input(text: str):\\n    ...",'
    '"check_py":"def check_output(input_text: str, expected_output: str, candidate_output: str) -> tuple[bool, str]:\\n    ...",'
    '"invalid_inputs":["пример неверного входа 1","пример неверного входа 2"],'
    '"output_controls":[{"input":"...","reference":"...","candidate":"...","accepted":true}]}\n'
    "Правила:\n"
    "1) validate_input(text) должен выбрасывать ValueError на любом нарушении формата/диапазона/связности и принимать все допустимые входы.\n"
    "2) check_py нужен только для answer_kind=='multiple'; для exact/float оставь check_py пустой строкой.\n"
    "3) Запрещены импорты os, subprocess, socket, pathlib, urllib, open/eval/exec.\n"
    "4) Для answer_kind=='multiple' дай в output_controls минимум 2 допустимых ответа (желательно альтернативных) и 1 неверный с нарушенным свойством."
)


def _worker_validator(worker: IsolatedWorker, program: GeneratedProgram):
    def validate(data: bytes) -> None:
        text = data.decode("utf-8")
        checked_call(worker, program, {"input": text}, timeout_s=2.0)

    return validate


def _worker_checker(worker: IsolatedWorker, program: GeneratedProgram) -> CheckerFn:
    def check(input_text: str, expected_output: str, candidate_output: str) -> CheckResult:
        try:
            val = checked_call(
                worker,
                program,
                {
                    "input": input_text,
                    "expected": expected_output,
                    "candidate": candidate_output,
                },
                timeout_s=2.0,
            )
        except ValueError as exc:
            return CheckResult(False, "CHECKER_ERROR", str(exc))
        ok = bool(val.get("ok"))
        reason = str(val.get("reason") or ("OK" if ok else "WA"))
        return CheckResult(ok, "OK" if ok else "WA", reason)

    return check


def _parse_synthesized_reply(
    problem_id: str,
    raw_reply: dict[str, Any],
    statement: str,
    worker: IsolatedWorker,
) -> tuple[TaskProfile, ProfileControls, QwenUsage]:
    parsed, usage = extract_json_content(raw_reply)
    raw_kind = str(parsed.get("answer_kind", "exact")).strip().lower()
    answer_kind: AnswerKind = raw_kind if raw_kind in {"exact", "float", "multiple"} else "exact"

    validate_py = str(parsed.get("validate_py") or "").strip()
    if not validate_py:
        raise ValueError("Missing validate_py in bootstrap reply")
    val_prog = GeneratedProgram(validate_py, "validate_input")
    validate = _worker_validator(worker, val_prog)

    eps: float | None = None
    if answer_kind == "float":
        eps = float(parsed.get("eps") or 1e-6)
        checker: CheckerFn = make_float_checker(eps)
    elif answer_kind == "multiple":
        check_py = str(parsed.get("check_py") or "").strip()
        if not check_py:
            raise ValueError("answer_kind='multiple' requires non-empty check_py")
        checker = _worker_checker(worker, GeneratedProgram(check_py, "check_output"))
    else:
        checker = check_default_tokens

    samples = extract_samples(statement)
    valid_inputs = tuple(inp for inp, _ in samples)
    raw_invalids = parsed.get("invalid_inputs") or []
    invalid_list = [b"", b"   \n"]
    for item in raw_invalids:
        if isinstance(item, str):
            invalid_list.append(item.encode("utf-8"))

    out_cases: list[OutputControl] = [
        OutputControl(inp.decode("utf-8", errors="replace"), out, out, True)
        for inp, out in samples
    ]
    for item in parsed.get("output_controls") or []:
        if not isinstance(item, dict):
            continue
        if all(isinstance(item.get(k), str) for k in ("input", "reference", "candidate")):
            out_cases.append(
                OutputControl(
                    item["input"],
                    item["reference"],
                    item["candidate"],
                    bool(item.get("accepted", True)),
                )
            )

    profile = TaskProfile(
        problem_id=problem_id,
        validate=validate,
        checker=checker,
        answer_kind=answer_kind,
        max_input_bytes=MAX_INPUT_BYTES,
        source="synthesized",
        requires_checker=False,
        eps=eps,
    )
    controls = ProfileControls(valid_inputs, tuple(invalid_list), tuple(out_cases))
    return profile, controls, usage


def bootstrap_profile_with_qwen(
    problem_id: str,
    statement: str,
    reference_src: str,
    *,
    budget: TokenBudget | None = None,
    worker: IsolatedWorker | None = None,
    raw_replies: list[dict[str, Any]] | None = None,
    fallback_profile: TaskProfile | None = None,
) -> tuple[TaskProfile | None, list[str], QwenUsage]:
    """Synthesize and self-check TaskProfile via Qwen with up to 1 repair attempt."""
    iso = worker or IsolatedWorker()
    total_usage = QwenUsage()
    errors: list[str] = []
    previous_feedback: str | None = None

    for attempt in range(2):
        user_payload: dict[str, Any] = {
            "problem_id": problem_id,
            "statement": statement,
            "reference_code": reference_src,
        }
        if previous_feedback:
            user_payload["repair_errors"] = previous_feedback

        if raw_replies is not None:
            if attempt >= len(raw_replies):
                break
            raw = raw_replies[attempt]
            reservation = None
        else:
            est_in = estimate_tokens(BOOTSTRAP_SYSTEM_PROMPT) + estimate_tokens(user_payload)
            if budget is not None:
                reservation = budget.reserve(est_in, 2048)
                if reservation is None:
                    errors.append("token budget exhausted during profile bootstrap")
                    break
            else:
                reservation = None
            raw = call_qwen(BOOTSTRAP_SYSTEM_PROMPT, user_payload, max_tokens=2048)

        try:
            profile, controls, usage = _parse_synthesized_reply(problem_id, raw, statement, iso)
        except Exception as exc:  # noqa: BLE001
            if raw_replies is None and budget is not None and reservation is not None:
                budget.reconcile(reservation, QwenUsage.from_dict(raw.get("usage") if isinstance(raw, dict) else None))
            errors = [f"bootstrap parse/compile failed: {exc}"]
            previous_feedback = errors[0]
            continue

        if budget is not None and reservation is not None:
            budget.reconcile(reservation, usage)
        total_usage = QwenUsage(
            total_usage.prompt_tokens + usage.prompt_tokens,
            total_usage.completion_tokens + usage.completion_tokens,
            total_usage.total_tokens + usage.total_tokens,
        )

        errors = self_check(profile, controls)
        if not errors:
            return profile, [], total_usage
        previous_feedback = "; ".join(errors[:5])

    if fallback_profile is not None:
        return (
            TaskProfile(
                problem_id=fallback_profile.problem_id,
                validate=fallback_profile.validate,
                checker=fallback_profile.checker,
                answer_kind=fallback_profile.answer_kind,
                max_input_bytes=fallback_profile.max_input_bytes,
                source=fallback_profile.source,
                requires_checker=True,
                eps=fallback_profile.eps,
            ),
            errors,
            total_usage,
        )
    return None, errors, total_usage
