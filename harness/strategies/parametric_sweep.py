"""Strategy 4: Turn a source-code bug hypothesis into a parametric sweep around a threshold."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from harness.input_gate import InputBudgetExceeded, validate_contest_candidate
from harness.runner import BatchEvaluation, ProblemRunner
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content

PARAMETRIC_SYSTEM_PROMPT = (
    "Ты эксперт по поиску багов в олимпиадных решениях. По условию, эталону и исходнику "
    "неправильной версии найди конкретное неверное допущение, константу или порог в коде. "
    "Преврати его в параметрический шаблон входа с плейсхолдером {param} и списком значений "
    "вокруг порога (например, порог-1, порог, порог+1). "
    "Верни ТОЛЬКО JSON вида: "
    '{"assumption":"конкретное допущение в коде","parameter":"имя параметра",'
    '"template":"текст входа с {param}","values":[1,2,3],"explanation":"почему сломает"}. '
    "Значения в values могут быть числами или строками; не повторяй уже проверенные семейства."
)


@dataclass
class ParametricSweepReport:
    problem_id: str
    target_version: str
    assumption: str
    parameter: str
    usage: QwenUsage
    values_tested: list[str] = field(default_factory=list)
    hacked_versions: list[str] = field(default_factory=list)
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": "parametric_sweep",
            "problem_id": self.problem_id,
            "target_version": self.target_version,
            "assumption": self.assumption,
            "parameter": self.parameter,
            "usage": self.usage.to_dict(),
            "values_tested": self.values_tested,
            "hacked_versions": self.hacked_versions,
            "details": self.details,
        }


def expand_parametric_values(values: list[Any], *, add_neighbors: bool = True, max_values: int = 24) -> list[str]:
    """Expand raw parameter values, adding v-1 and v+1 around integer thresholds."""
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        s = str(val)
        if s not in seen and len(expanded) < max_values:
            seen.add(s)
            expanded.append(s)

    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, int) and add_neighbors:
            if v - 1 >= 1:
                _add(v - 1)
            _add(v)
            _add(v + 1)
        else:
            _add(v)
    return expanded


def parse_parametric_reply(raw_reply: dict[str, Any]) -> tuple[dict[str, Any], QwenUsage]:
    parsed, usage = extract_json_content(raw_reply)
    assumption = str(parsed.get("assumption") or "code hypothesis")
    param_name = str(parsed.get("parameter") or "param").strip()

    # Fallback: if model returned concrete 'cases' list instead of template/values
    if "template" not in parsed and isinstance(parsed.get("cases"), list) and parsed["cases"]:
        concrete_inputs = [
            c["input"] for c in parsed["cases"] if isinstance(c, dict) and isinstance(c.get("input"), str) and c["input"].strip()
        ]
        if concrete_inputs:
            return {
                "assumption": assumption,
                "parameter": param_name,
                "template": "{param}",
                "values": concrete_inputs,
                "_concrete": True,
            }, usage

    template = parsed.get("template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("Field 'template' must be a non-empty string")

    # Normalize custom placeholder like {n}, {k}, {threshold} -> {param}
    if "{param}" not in template and param_name and f"{{{param_name}}}" in template:
        template = template.replace(f"{{{param_name}}}", "{param}")

    values = parsed.get("values")
    if "{param}" not in template:
        # Model emitted a single concrete input in template without a placeholder — still evaluate it!
        return {
            "assumption": assumption,
            "parameter": param_name,
            "template": "{param}",
            "values": [template],
            "_concrete": True,
        }, usage

    if not isinstance(values, list) or not values:
        raise ValueError("Field 'values' must be a non-empty list")

    return {
        "assumption": assumption,
        "parameter": param_name,
        "template": template,
        "values": values,
        "_concrete": False,
    }, usage


def run_parametric_sweep(
    problem_id: str | int,
    target_version: str,
    runner: ProblemRunner,
    *,
    raw_reply: dict[str, Any] | None = None,
    tried_families: list[str] | None = None,
    add_neighbors: bool = True,
    save_fn=None,
) -> ParametricSweepReport:
    """Ask Qwen for a code-based parametric hypothesis and sweep values around the threshold."""
    pid = str(problem_id).strip()
    ref_spec, versions = runner.discover_solutions(pid)
    target_spec = next(
        (v for v in versions if v.version_id == target_version or v.label == target_version),
        None,
    )
    if target_spec is None:
        raise ValueError(f"Target version {target_version!r} not found in problem {pid}")

    if raw_reply is None:
        statement = (runner.problem_dir(pid) / "statement.md").read_text(encoding="utf-8-sig")
        user_payload = {
            "problem_id": pid,
            "target_version": target_spec.version_id,
            "statement": statement,
            "reference_code": ref_spec.source_path.read_text(encoding="utf-8-sig"),
            "variant_code": target_spec.source_path.read_text(encoding="utf-8-sig"),
            "already_tried_families": (tried_families or [])[-12:],
        }
        raw_reply = call_qwen(PARAMETRIC_SYSTEM_PROMPT, user_payload)

    parsed, usage = parse_parametric_reply(raw_reply)
    template: str = parsed["template"]
    is_concrete = bool(parsed.get("_concrete", False))
    values = expand_parametric_values(
        parsed["values"],
        add_neighbors=(add_neighbors and not is_concrete),
    )

    hacked: set[str] = set()
    details: list[dict[str, Any]] = []

    for val in values:
        input_text = template.replace("{param}", val).strip() + "\n"
        if "{" in input_text or "}" in input_text:
            details.append({"value": val, "skipped": "unreplaced placeholder in template"})
            continue
        # Validate input constraints before running/saving (prevents invalid-input submissions!)
        data = input_text.encode("utf-8")
        try:
            validate_contest_candidate(pid, data)
        except InputBudgetExceeded as exc:
            details.append({"value": val, "skipped": "skipped_budget", "reason": str(exc)})
            continue
        except ValueError as exc:
            details.append({"value": val, "skipped": f"invalid input: {exc}"})
            continue
        ev: BatchEvaluation = runner.evaluate_input(
            pid,
            input_text,
            input_name=f"param:{parsed.get('parameter', 'param')}={val}",
        )
        for v in ev.versions:
            if ev.reference.verdict == "OK" and v.is_hack:
                hacked.add(v.version_id)
                if save_fn is not None:
                    save_fn(v.version_id, data, v.verdict, v.reason)
        details.append(
            {
                "value": val,
                "reference_verdict": ev.reference.verdict,
                "hacked": ev.hacked_versions,
            }
        )

    return ParametricSweepReport(
        problem_id=pid,
        target_version=target_spec.version_id,
        assumption=str(parsed["assumption"]),
        parameter=str(parsed.get("parameter", "param")),
        usage=usage,
        values_tested=values,
        hacked_versions=sorted(hacked),
        details=details,
    )
