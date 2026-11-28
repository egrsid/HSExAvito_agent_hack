"""Phase 3 Qwen Python generator synthesis + CPU slope feedback loop."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from time import monotonic
from typing import Any

from harness.input_gate import InputBudgetExceeded, validate_candidate
from harness.runner import BatchEvaluation, ProblemRunner
from harness.strategies.isolated_worker import GeneratedProgram, IsolatedWorker, checked_call
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content
from harness.strategies.signals import CpuSlopeReport, SuspectCard, cpu_growth
from harness.strategies.token_budget import TokenBudget, estimate_tokens
from harness.task_profile import TaskProfile

GENERATOR_SYSTEM_PROMPT = (
    "Ты эксперт по поиску ошибок в олимпиадных решениях. По условию, эталону, исходнику версии "
    "и статической карточке улик напиши короткий Python-генератор тестов (15-40 строк), "
    "который построит допустимые входы для поломки версии (WA, RE или TLE).\n"
    "Верни ТОЛЬКО краткий JSON с гипотезой и блок ```python с функцией generate(rng):\n"
    '{"hypothesis":"что и почему сломается","expected_verdict":"WA|RE|TLE"}\n'
    "```python\n"
    "def generate(rng):\n"
    "    return ['...']\n"
    "```\n"
    "Правила:\n"
    "1) generate(rng) получает stdlib random.Random (НЕ numpy: используй randint/choice/shuffle) "
    "и возвращает список 5-25 строк, где КАЖДЫЙ элемент — это ОДИН ПОЛНЫЙ допустимый вход (строки теста разделены '\\n').\n"
    "2) Для TLE/RE генерируй нарастающие размеры до максимума из условия.\n"
    "3) Для HASH_MOD_COLLISION подбери в Python циклом (по случайным строкам длины 6-8 за ~1500 попыток) пару разных строк с одинаковым хэшем и вставь их в небольшой валидный тест с запросом, зависящим от сравнения/префикса.\n"
    "4) Запрещены os, subprocess, socket, pathlib, urllib, open/eval/exec."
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
        }


@dataclass
class SynthesisResult:
    problem_id: str
    target_version: str
    hacked_inputs: dict[str, tuple[bytes, str, str]] = field(default_factory=dict)  # vid -> (data, verdict, reason)
    iterations: list[SynthesisIteration] = field(default_factory=list)
    usage: QwenUsage = field(default_factory=QwenUsage)


def _extract_cases(
    parsed: dict[str, Any],
    worker: IsolatedWorker,
    *,
    seed: int,
) -> list[str]:
    gen_py = parsed.get("generator_py")
    if isinstance(gen_py, str) and gen_py.strip():
        prog = GeneratedProgram(gen_py.strip(), "generate")
        val = checked_call(worker, prog, {"seed": seed}, timeout_s=2.0)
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


def _record_smaller_hack(
    hacked_inputs: dict[str, tuple[bytes, str, str]],
    version_id: str,
    data: bytes,
    verdict: str,
    reason: str,
) -> None:
    prev = hacked_inputs.get(version_id)
    if prev is None or len(data) < len(prev[0]):
        hacked_inputs[version_id] = (data, verdict, reason)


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
) -> SynthesisResult:
    """Iteratively synthesize Python test generators via Qwen with CPU slope feedback."""
    iso = worker or IsolatedWorker()
    cpu_limit = runner.get_limits(problem_id).cpu_seconds
    result = SynthesisResult(problem_id=problem_id, target_version=target_version)
    history_notes: list[dict[str, Any]] = []
    tot_in = 0
    tot_out = 0

    for idx in range(max_iterations):
        if target_version in result.hacked_inputs:
            break
        if deadline is not None and monotonic() >= deadline:
            break
        user_payload: dict[str, Any] = {
            "problem_id": problem_id,
            "target_version": target_version,
            "statement": statement,
            "reference_code": reference_src,
            "variant_code": variant_src,
            "suspect_card": card.to_prompt_lines(),
            "previous_attempts": history_notes[-3:],
        }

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
                        SynthesisIteration(idx + 1, "", "", 0, 0, error="token budget exhausted")
                    )
                    break
            else:
                reservation = None
            try:
                raw = call_qwen(GENERATOR_SYSTEM_PROMPT, user_payload, max_tokens=2048)
            except Exception as exc:  # noqa: BLE001
                if reservation is not None:
                    budget.reconcile(reservation, None)
                result.iterations.append(SynthesisIteration(idx + 1, "", "", 0, 0, error=f"API error: {exc}"))
                history_notes.append({"iteration": idx + 1, "error": str(exc)})
                continue

        try:
            parsed, usage = _parse_generator_reply(raw)
        except Exception as exc:  # noqa: BLE001
            if raw_replies is None and budget is not None and reservation is not None:
                budget.reconcile(reservation, None)
            result.iterations.append(SynthesisIteration(idx + 1, "", "", 0, 0, error=f"JSON parse error: {exc}"))
            history_notes.append({"iteration": idx + 1, "error": str(exc)})
            continue

        if budget is not None and reservation is not None:
            budget.reconcile(reservation, usage)
        tot_in += usage.prompt_tokens
        tot_out += usage.completion_tokens

        hypothesis = str(parsed.get("hypothesis") or "")
        expected_verdict = str(parsed.get("expected_verdict") or "WA")
        try:
            raw_cases = _extract_cases(parsed, iso, seed=seed + idx)
        except Exception as exc:  # noqa: BLE001
            result.iterations.append(
                SynthesisIteration(idx + 1, hypothesis, expected_verdict, 0, 0, error=str(exc))
            )
            history_notes.append({"iteration": idx + 1, "hypothesis": hypothesis, "error": str(exc)})
            continue

        valid_inputs: list[bytes] = []
        validation_errors: list[str] = []
        for raw_case in raw_cases[:40]:
            text = raw_case.strip() + "\n"
            data = text.encode("utf-8")
            try:
                validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
            except (InputBudgetExceeded, ValueError) as exc:
                if len(validation_errors) < 2:
                    validation_errors.append(f"{type(exc).__name__}: {exc}")
                continue
            valid_inputs.append(data)

        if not valid_inputs and len(raw_cases) >= 2 and all("\n" not in c for c in raw_cases):
            joined_data = ("\n".join(c.strip() for c in raw_cases if c.strip()) + "\n").encode("utf-8")
            try:
                validate_candidate(joined_data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
                valid_inputs.append(joined_data)
            except (InputBudgetExceeded, ValueError):
                pass

        slope_samples: list[tuple[int, float, float]] = []
        round_hacked: list[str] = []

        for data in valid_inputs:
            ev: BatchEvaluation = runner.evaluate_input(
                problem_id,
                data,
                input_name=f"synth:{target_version}:iter{idx+1}",
                versions=open_versions,
                checker=profile.checker,
                validate=profile.validate,
                deadline=deadline,
            )
            if ev.reference.verdict != "OK":
                continue
            for v in ev.versions:
                if v.version_id == target_version:
                    slope_samples.append((len(data), ev.reference.cpu_time_s, v.cpu_time_s))
                if v.is_hack and not (v.verdict == "WA" and profile.requires_checker):
                    round_hacked.append(v.version_id)
                    _record_smaller_hack(result.hacked_inputs, v.version_id, data, v.verdict, v.reason)

        slope = cpu_growth(slope_samples, cpu_limit=cpu_limit)
        result.iterations.append(
            SynthesisIteration(
                iteration=idx + 1,
                hypothesis=hypothesis,
                expected_verdict=expected_verdict,
                generated_count=len(raw_cases),
                valid_count=len(valid_inputs),
                hacked=sorted(set(round_hacked)),
                cpu_slope=slope,
            )
        )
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
        else:
            feedback = (
                f"Tested {len(valid_inputs)} valid cases, target matched reference "
                f"(max_cand_cpu={slope.max_cand_cpu:.4f}s). Choose a different suspect signal or tighten construction."
            )
        history_notes.append(
            {
                "iteration": idx + 1,
                "hypothesis": hypothesis,
                "valid_cases": len(valid_inputs),
                "feedback": feedback,
            }
        )

    result.usage = QwenUsage(tot_in, tot_out, tot_in + tot_out)
    return result
