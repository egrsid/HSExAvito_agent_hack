"""Phase 3 Qwen Python generator synthesis + CPU slope feedback loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic
from typing import Any

from harness.input_gate import InputBudgetExceeded, validate_candidate
from harness.runner import BatchEvaluation, ProblemRunner
from harness.strategies.isolated_worker import GeneratedProgram, IsolatedWorker, checked_call
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content
from harness.strategies.rag_bank import RagBank, statement_fingerprint
from harness.strategies.rag_retriever import format_retrieved_cards, retrieve_cards
from harness.strategies.signals import CpuSlopeReport, SuspectCard, cpu_growth
from harness.strategies.token_budget import TokenBudget, estimate_tokens
from harness.task_profile import TaskProfile

GENERATOR_SYSTEM_PROMPT = (
    "Ты эксперт-взломщик олимпиадных задач. Тебе даны условие задачи, эталонное решение (reference_code), "
    "неправильная версия (variant_code) и статическая сводка.\n"
    "Сначала мысленно и кратко в JSON сравни reference_code и variant_code по 3 осям:\n"
    "A) Крайние/вырожденные входы (минимальный N=0/1/2, пустой/NO/YES ответ, отрицательные, 0, дубликаты, мульти-тест t>=2 с незачищенными глобальными массивами).\n"
    "B) Логический дифф (ослабленное условие, сравнение только с сыном вместо поддерева, выбор первого подходящего ответа вместо минимума/максимума, < вместо <=, переполнение int32, потеря точности float, граничный индекс).\n"
    "C) Асимптотика и стек (какой валидный вход переводит variant_code в O(N^2)/O(N*M)/экспоненту/RecursionError, пока reference_code быстрый: убывающий/возрастающий/равный массив на N_max, бамбук в дереве, плотный граф, максимум запросов).\n"
    "Проверь одну конкретную гипотезу на пороге и по обе стороны. Для маленьких тестов верни JSON "
    "с полными входами в cases. Если нужно масштабируемое семейство, верни краткий JSON и блок Python "
    "с функцией generate(rng), где размеры меняются вместе с данными. Не повторяй уже проверенные точки.\n"
    '{"family":"семейство входов","diff_analysis":"где расходятся reference и variant",'
    '"hypothesis":"проверяемое допущение","parameters":{"n":8},"expected_verdict":"WA|RE|TLE","cases":["полный вход"]}\n'
    "```python\n"
    "def generate(rng):\n"
    "    return ['...']\n"
    "```\n"
    "Жёсткие правила:\n"
    "1) СТРОЙ ВХОД КОНСТРУКТИВНО по гарантиям условия! Если гарантируется дерево — строй дерево из корня; если непересекающиеся объекты — строй разбиением сетки/слоёв; если уникальные точки — используй set; соблюдай sum(n) и точный формат чтения из reference_code.\n"
    "2) generate(rng) получает stdlib random.Random (НЕ numpy) и возвращает list[str], где КАЖДЫЙ элемент — ОДИН полный тест (строки разделены '\\n').\n"
    "3) Запрещены os, subprocess, socket, pathlib, urllib, open/eval/exec."
)

EDGE_CASE_SYSTEM_PROMPT = (
    "По условию задачи и коду чтения ввода в reference_code напиши короткий Python-генератор "
    "`def generate(rng):`, возвращающий 10-16 крошечных, на 100% валидных крайних тестов "
    "(минимальный допустимый размер N=0/1/2, все элементы равны, нули, минимумы/максимумы границ, "
    "случай с ответом YES и случай с NO/-1, мульти-тест t=2, вырожденное дерево/геометрия/строка). "
    "Соблюдай все гарантии условия конструктивно! Верни ТОЛЬКО блок ```python с `def generate(rng):` "
    "(stdlib random.Random, без os/open/subprocess)."
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _parse_generator_reply(raw: dict[str, Any]) -> tuple[dict[str, Any], QwenUsage]:
    try:
        parsed, usage = extract_json_content(raw)
        if parsed.get("generator_py") or parsed.get("cases"):
            return parsed, usage
    except Exception:
        parsed = {}
        usage = QwenUsage.from_dict(raw.get("usage") if isinstance(raw, dict) else None)

    content = ""
    if isinstance(raw, dict) and "choices" in raw:
        msg = raw["choices"][0]["message"]["content"]
        if isinstance(msg, str):
            content = msg
    for match in _PY_FENCE_RE.finditer(content):
        code = match.group(1).strip()
        if "def generate" in code:
            prefix = content[: match.start()].strip()
            meta = dict(parsed)
            if not meta and prefix:
                for jm in _JSON_FENCE_RE.finditer(prefix):
                    try:
                        obj = json.loads(jm.group(1).strip())
                        if isinstance(obj, dict):
                            meta = obj
                            break
                    except Exception:
                        pass
                if not meta and "{" in prefix and "}" in prefix:
                    try:
                        obj = json.loads(prefix[prefix.find("{") : prefix.rfind("}") + 1])
                        if isinstance(obj, dict):
                            meta = obj
                    except Exception:
                        pass
            meta["generator_py"] = code
            return meta, usage
    if parsed:
        return parsed, usage
    return extract_json_content(raw)


@dataclass
class SynthesisIteration:
    iteration: int
    hypothesis: str
    expected_verdict: str
    generated_count: int
    valid_count: int
    hacked: list[str] = field(default_factory=list)
    cpu_slope: CpuSlopeReport | None = None
    error: str | None = None
    executed: dict[str, int] = field(default_factory=dict)
    family: str = ""
    seed: int | None = None
    checked_count: int = 0
    validation_errors: list[str] = field(default_factory=list)
    target_observations: list[dict[str, Any]] = field(default_factory=list)
    feedback: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    duplicate_count: int = 0
    rag_card_ids: list[str] = field(default_factory=list)
    retrieval_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "hypothesis": self.hypothesis,
            "expected_verdict": self.expected_verdict,
            "generated_count": self.generated_count,
            "valid_count": self.valid_count,
            "hacked": self.hacked,
            "cpu_slope": self.cpu_slope.to_dict() if self.cpu_slope else None,
            "error": self.error,
            "executed": self.executed,
            "family": self.family,
            "seed": self.seed,
            "checked_count": self.checked_count,
            "validation_errors": self.validation_errors,
            "target_observations": self.target_observations,
            "feedback": self.feedback,
            "parameters": self.parameters,
            "duplicate_count": self.duplicate_count,
            "rag_card_ids": self.rag_card_ids,
            "retrieval_seconds": self.retrieval_seconds,
        }


@dataclass
class SynthesisResult:
    problem_id: str
    target_version: str
    hacked_inputs: dict[str, tuple[bytes, str, str]] = field(default_factory=dict)  # vid -> (data, verdict, reason)
    iterations: list[SynthesisIteration] = field(default_factory=list)
    usage: QwenUsage = field(default_factory=QwenUsage)
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)


def _extract_cases(
    parsed: dict[str, Any],
    worker: IsolatedWorker,
    *,
    seed: int,
    timeout_s: float = 5.0,
) -> list[str]:
    gen_py = parsed.get("generator_py")
    if isinstance(gen_py, str) and gen_py.strip():
        prog = GeneratedProgram(gen_py.strip(), "generate")
        val = checked_call(
            worker,
            prog,
            {"seed": seed},
            timeout_s=timeout_s,
            max_output_bytes=25_000_000,
        )
        cases = val.get("cases")
        if isinstance(cases, list):
            return [str(c) for c in cases if isinstance(c, str) and c.strip()]
    raw_cases = parsed.get("cases")
    if isinstance(raw_cases, list):
        out: list[str] = []
        for item in raw_cases:
            if isinstance(item, dict) and isinstance(item.get("input"), str) and item["input"].strip():
                out.append(item["input"])
            elif isinstance(item, str) and item.strip():
                out.append(item)
        return out
    raise ValueError("Reply contained neither valid 'generator_py' nor 'cases'")


def _validate_case_list(
    raw_cases: list[str],
    profile: TaskProfile,
) -> tuple[list[bytes], list[str]]:
    candidates: list[bytes] = []
    seen = set()
    validation_errors: list[str] = []
    for raw_case in raw_cases[:40]:
        text = raw_case if raw_case.endswith("\n") else raw_case + "\n"
        data = text.encode("utf-8")
        if data in seen:
            continue
        seen.add(data)
        if len(data) > profile.max_input_bytes:
            if len(validation_errors) < 3:
                validation_errors.append(f"input byte limit exceeded ({len(data)} bytes)")
            continue
        candidates.append(data)

    valid_inputs: list[bytes] = []

    if profile.validate_batch is not None and candidates:
        errs = profile.validate_batch(candidates)
        for data, err in zip(candidates, errs):
            if err is None:
                valid_inputs.append(data)
            elif len(validation_errors) < 3:
                preview = data[:80].decode("utf-8", errors="replace").replace("\n", "\\n")
                validation_errors.append(f"{err} (sample: {preview!r})")
    else:
        for data in candidates:
            try:
                validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            except (InputBudgetExceeded, ValueError) as exc:
                if len(validation_errors) < 3:
                    preview = data[:80].decode("utf-8", errors="replace").replace("\n", "\\n")
                    validation_errors.append(f"{type(exc).__name__}: {exc} (sample: {preview!r})")
                continue
            valid_inputs.append(data)

    return valid_inputs, validation_errors


def _bounded_source_diff(reference: str, variant: str) -> dict[str, str]:
    if len(reference) + len(variant) <= 12_000:
        return {"reference_code": reference, "variant_code": variant}
    delta = "\n".join(unified_diff(reference.splitlines(), variant.splitlines(), n=2, lineterm=""))
    return {
        "reference_code": reference[:2600] + "\n...\n" + reference[-1800:],
        "variant_code": variant[:2600] + "\n...\n" + variant[-1800:],
        "source_diff": delta[:2600] if len(delta) <= 2600 else delta[:1300] + "\n...\n" + delta[-1300:],
    }


def synthesize_edge_cases_with_qwen(
    problem_id: str,
    statement: str,
    reference_src: str,
    profile: TaskProfile,
    *,
    budget: TokenBudget | None = None,
    worker: IsolatedWorker | None = None,
    seed: int = 27,
    deadline: float | None = None,
    raw_reply: dict[str, Any] | None = None,
) -> tuple[list[bytes], QwenUsage]:
    """Ask Qwen once per task for 10-16 tiny valid edge-case inputs grounded in reference parsing."""
    iso = worker or IsolatedWorker()
    if deadline is not None and monotonic() >= deadline - 1.0:
        return [], QwenUsage()

    user_payload = {
        "problem_id": problem_id,
        "statement": statement,
        "reference_code": reference_src,
    }
    reservation = None
    if raw_reply is None:
        if budget is not None:
            est_in = estimate_tokens(EDGE_CASE_SYSTEM_PROMPT) + estimate_tokens(user_payload)
            reservation = budget.reserve(est_in, 1536)
            if reservation is None:
                return [], QwenUsage()
        try:
            timeout = 60.0 if deadline is None else max(5.0, min(60.0, deadline - monotonic() - 1.0))
            raw = call_qwen(EDGE_CASE_SYSTEM_PROMPT, user_payload, max_tokens=1536, timeout=timeout)
        except Exception:  # noqa: BLE001
            if reservation is not None and budget is not None:
                budget.reconcile(reservation, None)
            return [], QwenUsage()
    else:
        raw = raw_reply

    try:
        parsed, usage = _parse_generator_reply(raw)
    except Exception:  # noqa: BLE001
        if reservation is not None and budget is not None:
            budget.reconcile(reservation, None)
        return [], QwenUsage()

    if reservation is not None and budget is not None:
        budget.reconcile(reservation, usage)

    try:
        raw_cases = _extract_cases(parsed, iso, seed=seed, timeout_s=3.0)
    except Exception:  # noqa: BLE001
        return [], usage

    valid_inputs, _ = _validate_case_list(raw_cases, profile)
    return valid_inputs, usage


def _record_smaller_hack(
    hacked_inputs: dict[str, tuple[bytes, str, str]],
    version_id: str,
    data: bytes,
    verdict: str,
    reason: str,
) -> bool:
    prev = hacked_inputs.get(version_id)
    if prev is None or len(data) < len(prev[0]):
        hacked_inputs[version_id] = (data, verdict, reason)
        return True
    return False


def run_generator_synthesis(
    problem_id: str,
    target_version: str,
    statement: str,
    reference_src: str,
    variant_src: str,
    card: SuspectCard,
    profile: TaskProfile,
    runner: ProblemRunner,
    *,
    open_versions: list[str],
    budget: TokenBudget | None = None,
    worker: IsolatedWorker | None = None,
    max_iterations: int = 3,
    seed: int = 27,
    deadline: float | None = None,
    raw_replies: list[dict[str, Any]] | None = None,
    previous_iterations: list[SynthesisIteration] | None = None,
    seen_inputs: set[str] | None = None,
    max_cases_per_round: int = 24,
    rag_index_path: Path | str | None = None,
    rag_bank: RagBank | None = None,
    rag_max_cards: int = 2,
    rag_max_tokens: int = 300,
    rag_min_score: float = 0.50,
) -> SynthesisResult:
    """Iteratively synthesize Python test generators via Qwen with CPU slope feedback."""
    iso = worker or IsolatedWorker()
    cpu_limit = runner.get_limits(problem_id).cpu_seconds
    result = SynthesisResult(problem_id=problem_id, target_version=target_version)
    previous = previous_iterations or []
    checked_inputs = seen_inputs if seen_inputs is not None else set()
    source_context = _bounded_source_diff(reference_src, variant_src)
    loaded_bank = rag_bank
    if loaded_bank is None and rag_index_path is not None:
        loaded_bank = RagBank.load(Path(rag_index_path))
    stmt_hash = statement_fingerprint(statement) if loaded_bank is not None else ""
    tot_in = 0
    tot_out = 0

    for idx in range(max_iterations):
        round_no = len(previous) + idx + 1
        round_seed = seed + round_no - 1
        if target_version in result.hacked_inputs:
            break
        if deadline is not None and monotonic() >= deadline:
            break
        history = (*previous, *result.iterations)
        tried_families = list(dict.fromkeys(r.family for r in history if r.family))
        user_payload: dict[str, Any] = {
            "problem_id": problem_id,
            "target_version": target_version,
            "statement": statement,
            **source_context,
            "suspect_card": card.to_prompt_lines(),
            "tried_families": tried_families,
            "previous_attempts": [round_.to_dict() for round_ in history[-3:]],
        }
        round_rag_ids: list[str] = []
        retrieval_seconds = 0.0
        if loaded_bank is not None:
            retrieval_started = monotonic()
            retrieved = retrieve_cards(
                loaded_bank,
                statement=statement,
                reference_src=reference_src,
                variant_src=variant_src,
                suspect_card=card,
                schema=profile.schema,
                exclude_problem_id=problem_id,
                exclude_statement_sha256=stmt_hash,
                tried_families=tried_families,
                max_cards=rag_max_cards,
                max_tokens=rag_max_tokens,
                min_score=rag_min_score,
            )
            if retrieved:
                formatted_cards = format_retrieved_cards(retrieved, max_tokens=rag_max_tokens)
                if formatted_cards:
                    user_payload["rag_cards"] = formatted_cards
                    round_rag_ids = [c["id"] for c in formatted_cards]
            retrieval_seconds = round(monotonic() - retrieval_started, 6)

        if raw_replies is not None:
            if idx >= len(raw_replies):
                break
            raw = raw_replies[idx]
            reservation = None
        else:
            est_in = estimate_tokens(GENERATOR_SYSTEM_PROMPT) + estimate_tokens(user_payload)
            if budget is not None:
                reservation = budget.reserve(est_in, 2048)
                if reservation is None:
                    result.iterations.append(
                        SynthesisIteration(round_no, "", "", 0, 0, error="token budget exhausted")
                    )
                    break
            else:
                reservation = None
            try:
                api_timeout = 90.0 if deadline is None else min(90.0, deadline - monotonic())
                if api_timeout <= 0:
                    if reservation is not None:
                        budget.reconcile(reservation, None)
                    break
                raw = call_qwen(GENERATOR_SYSTEM_PROMPT, user_payload, max_tokens=2048, timeout=api_timeout)
            except Exception as exc:  # noqa: BLE001
                if reservation is not None:
                    budget.reconcile(reservation, None)
                result.iterations.append(SynthesisIteration(round_no, "", "", 0, 0, error=f"API error: {exc}"))
                continue

        try:
            parsed, usage = _parse_generator_reply(raw)
        except Exception as exc:  # noqa: BLE001
            if raw_replies is None and budget is not None and reservation is not None:
                budget.reconcile(reservation, None)
            result.iterations.append(SynthesisIteration(round_no, "", "", 0, 0, error=f"JSON parse error: {exc}"))
            continue

        if budget is not None and reservation is not None:
            budget.reconcile(reservation, usage)
        tot_in += usage.prompt_tokens
        tot_out += usage.completion_tokens

        hypothesis = str(parsed.get("hypothesis") or parsed.get("diff_analysis") or "")[:500]
        family = str(parsed.get("family") or hypothesis)[:160]
        parameters = parsed.get("parameters")
        parameters = {
            key[:80]: value[:120] if isinstance(value, str) else value
            for key, value in list(parameters.items())[:8]
            if isinstance(key, str) and type(value) in {str, int, bool}
        } if isinstance(parameters, dict) else {}
        expected_verdict = str(parsed.get("expected_verdict") or "WA")
        try:
            gen_timeout = 5.0 if deadline is None else min(5.0, deadline - monotonic())
            if gen_timeout <= 0:
                raise ValueError("round deadline exhausted before generation")
            raw_cases = _extract_cases(parsed, iso, seed=round_seed, timeout_s=gen_timeout)
        except Exception as exc:  # noqa: BLE001
            result.iterations.append(
                SynthesisIteration(round_no, hypothesis, expected_verdict, 0, 0,
                                   error=str(exc), family=family, seed=round_seed)
            )
            continue

        valid_inputs, validation_errors = _validate_case_list(raw_cases, profile)

        slope_samples: list[tuple[int, float, float]] = []
        executed: dict[str, int] = {}
        round_hacked: list[str] = []
        observations: list[dict[str, Any]] = []
        checked_count = 0
        duplicate_count = 0

        for data in valid_inputs:
            if checked_count >= max_cases_per_round or (deadline is not None and monotonic() >= deadline):
                break
            digest = sha256(data).hexdigest()
            if digest in checked_inputs:
                duplicate_count += 1
                continue
            ev: BatchEvaluation = runner.evaluate_input(
                problem_id,
                data,
                input_name=f"synth:{target_version}:iter{round_no}",
                versions=open_versions,
                checker=profile.checker,
                validate=None,  # Already validated via batch/candidate gate above
                deadline=deadline,
            )
            checked_count += 1
            if (ev.reference.verdict == "OK" and {v.version_id for v in ev.versions} == set(open_versions)
                    and all(v.verdict == "OK" or v.is_hack for v in ev.versions)):
                checked_inputs.add(digest)
            target = next((v for v in ev.versions if v.version_id == target_version), None)
            observation = target if ev.reference.verdict == "OK" else ev.reference
            if observation is not None:
                observations.append({
                    "bytes": len(data), "input_prefix": data[:120].decode("utf-8", errors="replace"),
                    "version": observation.version_id, "verdict": observation.verdict,
                    "reason": observation.reason[:200],
                })
            if ev.reference.verdict != "OK":
                continue
            for v in ev.versions:
                if v.verdict not in {"SKIPPED_BUDGET", "COMPILE_ERROR", "LAUNCH_ERROR"}:
                    executed[v.version_id] = executed.get(v.version_id, 0) + 1
                if v.version_id == target_version:
                    slope_samples.append((len(data), ev.reference.cpu_time_s, v.cpu_time_s))
                if v.is_hack and not (v.verdict == "WA" and profile.requires_checker and not v.is_tier1_objective):
                    round_hacked.append(v.version_id)
                    if _record_smaller_hack(result.hacked_inputs, v.version_id, data, v.verdict, v.reason):
                        result.provenance[v.version_id] = {
                            "family": family, "seed": round_seed, "hypothesis": hypothesis, "parameters": parameters,
                            "card_ids": round_rag_ids,
                        }

        slope = cpu_growth(slope_samples, cpu_limit=cpu_limit)
        if not valid_inputs:
            err_hint = "; ".join(validation_errors) if validation_errors else "no non-empty test strings"
            feedback = (
                f"0 of {len(raw_cases)} generated cases passed input validation ({err_hint}). "
                "Remember: each returned list item must be one complete multiline test input string."
            )
        elif slope.should_scale_to_max:
            feedback = (
                f"CPU slope positive: variant reached {slope.max_ratio:.1f}x slower than reference "
                f"(cand={slope.max_cand_cpu:.4f}s vs ref={slope.max_ref_cpu:.4f}s). "
                "Keep this input family and scale sizes/counts to the statement maximum for TLE!"
            )
        elif target_version in round_hacked:
            feedback = "The target gave a candidate counterexample in this family."
        elif checked_count == 0 and duplicate_count:
            feedback = "The generated bytes were already checked. Change the scale, values, or mechanism."
        elif family and any(
            family.casefold() == attempt.family.casefold() and (not parameters or parameters == attempt.parameters)
            for attempt in history
        ):
            feedback = (
                f"Family {family!r} was already tested and produced no counterexample "
                f"({checked_count}/{len(valid_inputs)} valid cases executed). "
                "Switch to a different untested input family or suspect-diff hypothesis."
            )
        else:
            feedback = (
                f"Executed {checked_count} of {len(valid_inputs)} valid cases. Use the observed verdicts and "
                "input boundaries to refine or replace the hypothesis."
            )
        observations.sort(key=lambda item: (item["verdict"] == "OK", -item["bytes"]))
        result.iterations.append(SynthesisIteration(
            round_no, hypothesis, expected_verdict, len(raw_cases), len(valid_inputs),
            hacked=sorted(set(round_hacked)), cpu_slope=slope, family=family, seed=round_seed, executed=executed,
            checked_count=checked_count, validation_errors=validation_errors,
            target_observations=observations[:4], feedback=feedback,
            parameters=parameters, duplicate_count=duplicate_count,
            rag_card_ids=round_rag_ids, retrieval_seconds=retrieval_seconds,
        ))

    result.usage = QwenUsage(tot_in, tot_out, tot_in + tot_out)
    return result
