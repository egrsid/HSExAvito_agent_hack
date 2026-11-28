"""Strategy 10: Adaptive attempt scheduler with family history & token-budget metrics."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.judge_state import load_known_versions
from harness.runner import ProblemRunner
from harness.strategies.parametric_sweep import run_parametric_sweep
from harness.strategies.qwen_client import QwenUsage
from harness.strategies.semantic_boundaries import run_semantic_boundaries

ALL_PROBLEMS = tuple(str(i) for i in range(1, 11))


@dataclass
class ProblemBudgetState:
    problem_id: str
    open_versions: list[str]
    attempts: int = 0
    recent_hits: int = 0
    tried_families: list[str] = field(default_factory=list)


class StrategyHistory:
    """Persists tried families, attempts per problem, token usage, and strategy metrics."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {
            "attempts_by_problem": {},
            "hits_by_problem": {},
            "tried_families": {},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "new_hacks_by_strategy": {},
            "runs": [],
        }
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_tried_families(self, key: str) -> list[str]:
        return list(self.data["tried_families"].get(key, []))

    def record_run(
        self,
        *,
        problem_id: str,
        strategy: str,
        family_note: str,
        usage: QwenUsage,
        new_hacks: list[str],
    ) -> None:
        abp = self.data["attempts_by_problem"]
        abp[problem_id] = int(abp.get(problem_id, 0)) + 1

        hbp = self.data["hits_by_problem"]
        hbp[problem_id] = int(hbp.get(problem_id, 0)) + len(new_hacks)

        tf = self.data["tried_families"].setdefault(problem_id, [])
        if family_note and family_note not in tf:
            tf.append(family_note)

        u = self.data["usage"]
        u["prompt_tokens"] = int(u.get("prompt_tokens", 0)) + usage.prompt_tokens
        u["completion_tokens"] = int(u.get("completion_tokens", 0)) + usage.completion_tokens
        u["total_tokens"] = int(u.get("total_tokens", 0)) + usage.total_tokens

        hbs = self.data["new_hacks_by_strategy"]
        hbs[strategy] = int(hbs.get(strategy, 0)) + len(new_hacks)

        self.data["runs"].append(
            {
                "problem_id": problem_id,
                "strategy": strategy,
                "family": family_note,
                "new_hacks": new_hacks,
                "usage": usage.to_dict(),
            }
        )
        self.save()

    def metrics(self) -> dict[str, Any]:
        prompt_tokens = int(self.data["usage"].get("prompt_tokens", 0))
        total_new = sum(int(v) for v in self.data["new_hacks_by_strategy"].values())
        per_10k = round(total_new / (prompt_tokens / 10_000), 4) if prompt_tokens > 0 else 0.0
        return {
            "total_new_hacks": total_new,
            "usage": dict(self.data["usage"]),
            "new_hacks_per_10k_input_tokens": per_10k,
            "new_hacks_by_strategy": dict(self.data["new_hacks_by_strategy"]),
            "attempts_by_problem": dict(self.data["attempts_by_problem"]),
        }


def _problem_tie_key(pid: str) -> tuple[int, int, str]:
    if pid.isdigit():
        return (0, -int(pid), pid)
    return (-1, 0, pid)


def plan_next_allocations(
    solved_versions: set[str],
    history: StrategyHistory,
    *,
    budget: int = 5,
    problems: tuple[str, ...] = ALL_PROBLEMS,
    catalog: Mapping[str, Sequence[str]] | None = None,
) -> list[tuple[str, str]]:
    """Allocate `budget` attempts across unsolved problems with exploration + exploitation.

    Skips fully solved problems. Accepts an arbitrary `catalog` mapping problem ID -> versions.
    Returns list of (problem_id, target_version).
    """
    states: list[ProblemBudgetState] = []
    entries = (
        [(pid, list(versions)) for pid, versions in catalog.items()]
        if catalog is not None
        else [(pid, [f"{pid}-{k}" for k in range(1, 6)]) for pid in problems]
    )
    for pid, all_versions in entries:
        open_v = [v for v in all_versions if v not in solved_versions]
        if not open_v:
            continue
        states.append(
            ProblemBudgetState(
                problem_id=pid,
                open_versions=open_v,
                attempts=int(history.data["attempts_by_problem"].get(pid, 0)),
                recent_hits=int(history.data["hits_by_problem"].get(pid, 0)),
                tried_families=history.get_tried_families(pid),
            )
        )

    if not states or budget <= 0:
        return []

    allocations: list[tuple[str, str]] = []
    virtual_attempts = {s.problem_id: s.attempts for s in states}
    version_cursor = {s.problem_id: 0 for s in states}

    for _ in range(budget):
        # Score balances:
        # 1) Untouched / low-attempt exploration bonus: 3.0 / (1 + attempts)
        # 2) More open versions remaining: 0.4 * len(open_versions)
        # 3) Slight boost for problems that have shown positive yield: 0.25 * (hits / (1 + attempts))
        def _score(s: ProblemBudgetState) -> tuple[float, int, tuple[int, int, str]]:
            att = virtual_attempts[s.problem_id]
            explore = 3.0 / (1 + att)
            remaining_bonus = 0.4 * len(s.open_versions)
            yield_bonus = 0.25 * (s.recent_hits / (1 + att))
            return (explore + remaining_bonus + yield_bonus, len(s.open_versions), _problem_tie_key(s.problem_id))

        chosen = max(states, key=_score)
        idx = version_cursor[chosen.problem_id] % len(chosen.open_versions)
        target_v = chosen.open_versions[idx]
        allocations.append((chosen.problem_id, target_v))
        virtual_attempts[chosen.problem_id] += 1
        version_cursor[chosen.problem_id] += 1

    return allocations


def run_adaptive_round(
    runner: ProblemRunner,
    work_dir: Path,
    *,
    budget: int = 3,
    mode: str = "sweep",
    save_fn=None,
    solved_override: set[str] | None = None,
) -> dict[str, Any]:
    """Execute one adaptive round of Strategy 10 using `boundaries` or `sweep`."""
    history = StrategyHistory(work_dir / "strategy_history.json")
    credited = set(solved_override) if solved_override is not None else load_known_versions(work_dir)
    plan = plan_next_allocations(credited, history, budget=budget)
    found_this_round: set[str] = set()

    round_results: list[dict[str, Any]] = []
    for pid, target_v in plan:
        tried = history.get_tried_families(pid)
        try:
            if mode == "boundaries":
                rep = run_semantic_boundaries(
                    pid,
                    runner,
                    tried_families=tried,
                    save_fn=save_fn,
                )
                new_hacks = [v for v in rep.hacked_versions if v not in credited and v not in found_this_round]
                found_this_round.update(new_hacks)
                note = f"boundaries:{len(rep.evaluated)}_cases"
                history.record_run(
                    problem_id=pid,
                    strategy="semantic_boundaries",
                    family_note=note,
                    usage=rep.usage,
                    new_hacks=new_hacks,
                )
                round_results.append(rep.to_dict())
            else:
                rep = run_parametric_sweep(
                    pid,
                    target_v,
                    runner,
                    tried_families=tried,
                    save_fn=save_fn,
                )
                new_hacks = [v for v in rep.hacked_versions if v not in credited and v not in found_this_round]
                found_this_round.update(new_hacks)
                note = f"{target_v}:{rep.parameter}:{rep.assumption[:80]}"
                history.record_run(
                    problem_id=pid,
                    strategy="parametric_sweep",
                    family_note=note,
                    usage=rep.usage,
                    new_hacks=new_hacks,
                )
                round_results.append(rep.to_dict())
        except Exception as exc:  # noqa: BLE001 — keep round resilient to single malformed LLM reply
            round_results.append(
                {
                    "problem_id": pid,
                    "target_version": target_v,
                    "strategy": mode,
                    "error": str(exc),
                }
            )

    return {
        "planned": plan,
        "results": round_results,
        "metrics": history.metrics(),
    }
