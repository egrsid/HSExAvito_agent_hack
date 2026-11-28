"""Strategy 3: Ask Qwen for semantic boundary conditions of a problem statement and test them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.input_gate import InputBudgetExceeded, validate_contest_candidate
from harness.runner import BatchEvaluation, ProblemRunner
from harness.strategies.qwen_client import QwenUsage, call_qwen, extract_json_content

BOUNDARY_SYSTEM_PROMPT = (
    "Ты эксперт по олимпиадным задачам. По условию задачи перечисли смысловые граничные "
    "случаи (не только min/max, но и структурные границы: равенство, вырожденные случаи, "
    "циклы, совпадения префиксов, переходы через границу и т.д.). "
    "Верни ТОЛЬКО JSON вида: "
    '{"boundaries":[{"name":"название границы","input":"полный допустимый вход","why":"что проверяет"}]}. '
    "Дай от 3 до 8 разнообразных допустимых входов. Учитывай ранее проверенные семейства и не повторяй их."
)


@dataclass
class BoundaryRunReport:
    problem_id: str
    usage: QwenUsage
    boundaries_received: int
    evaluated: list[dict[str, Any]] = field(default_factory=list)
    hacked_versions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": "semantic_boundaries",
            "problem_id": self.problem_id,
            "usage": self.usage.to_dict(),
            "boundaries_received": self.boundaries_received,
            "hacked_versions": self.hacked_versions,
            "evaluated": self.evaluated,
        }


def parse_boundaries_reply(raw_reply: dict[str, Any]) -> tuple[list[dict[str, str]], QwenUsage]:
    parsed, usage = extract_json_content(raw_reply)
    items = parsed.get("boundaries")
    if not isinstance(items, list) or not items:
        raise ValueError("Expected non-empty 'boundaries' list in Qwen reply")

    clean: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        inp = item.get("input")
        name = item.get("name", "boundary")
        why = item.get("why", "")
        if isinstance(inp, str) and inp.strip():
            clean.append({"name": str(name), "input": inp.strip() + "\n", "why": str(why)})
    if not clean:
        raise ValueError("No valid boundary inputs found in Qwen reply")
    return clean, usage


def run_semantic_boundaries(
    problem_id: str | int,
    runner: ProblemRunner,
    *,
    raw_reply: dict[str, Any] | None = None,
    tried_families: list[str] | None = None,
    save_fn=None,
) -> BoundaryRunReport:
    """Request semantic boundary inputs from Qwen (or use raw_reply) and test across all 5 versions."""
    pid = str(problem_id).strip()
    pdir = runner.problem_dir(pid)

    if raw_reply is None:
        statement = (pdir / "statement.md").read_text(encoding="utf-8-sig")
        user_payload = {
            "problem_id": pid,
            "statement": statement,
            "already_tried_families": (tried_families or [])[-12:],
        }
        raw_reply = call_qwen(BOUNDARY_SYSTEM_PROMPT, user_payload)

    boundaries, usage = parse_boundaries_reply(raw_reply)
    hacked: set[str] = set()
    evaluated: list[dict[str, Any]] = []

    for item in boundaries:
        if "{" in item["input"] or "}" in item["input"]:
            evaluated.append({"name": item["name"], "skipped": "unreplaced placeholder"})
            continue
        data = item["input"].encode("utf-8")
        try:
            validate_contest_candidate(pid, data)
        except InputBudgetExceeded as exc:
            evaluated.append({"name": item["name"], "skipped": "skipped_budget", "reason": str(exc)})
            continue
        except ValueError as exc:
            evaluated.append({"name": item["name"], "skipped": f"invalid input: {exc}"})
            continue
        ev: BatchEvaluation = runner.evaluate_input(
            pid,
            item["input"],
            input_name=f"boundary:{item['name']}",
        )
        for v in ev.versions:
            if ev.reference.verdict == "OK" and v.is_hack:
                hacked.add(v.version_id)
                if save_fn is not None:
                    save_fn(v.version_id, data, v.verdict, v.reason)
        evaluated.append(
            {
                "name": item["name"],
                "why": item["why"],
                "reference_verdict": ev.reference.verdict,
                "hacked": ev.hacked_versions,
            }
        )

    return BoundaryRunReport(
        problem_id=pid,
        usage=usage,
        boundaries_received=len(boundaries),
        evaluated=evaluated,
        hacked_versions=sorted(hacked),
    )
