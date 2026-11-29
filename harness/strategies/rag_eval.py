"""Reproducible A/B evaluation harness for RAG vs no-RAG synthesis (Participant A, v6)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import monotonic
from typing import Any

from harness.checkers.base import check_default_tokens
from harness.confirmation import confirm_with_runner
from harness.runner import ProblemRunner
from harness.strategies.generator_synthesis import run_generator_synthesis
from harness.strategies.rag_bank import RagBank
from harness.strategies.signals import analyze_variant
from harness.strategies.token_budget import TokenBudget
from harness.task_profile import TaskProfile, load_declarative_profile


@dataclass
class ArmMetrics:
    arm: str
    versions_checked: int = 0
    raw_candidates: int = 0
    confirmed_hacks: int = 0
    false_positives: int = 0
    rounds_total: int = 0
    rounds_with_rag: int = 0
    rag_card_ids: list[str] = field(default_factory=list)
    wall_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    confirmed_versions: list[str] = field(default_factory=list)
    false_positive_versions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "versions_checked": self.versions_checked,
            "raw_candidates": self.raw_candidates,
            "confirmed_hacks": self.confirmed_hacks,
            "false_positives": self.false_positives,
            "rounds_total": self.rounds_total,
            "rounds_with_rag": self.rounds_with_rag,
            "rag_hit_rate": round(self.rounds_with_rag / self.rounds_total, 3) if self.rounds_total else 0.0,
            "unique_rag_card_ids": sorted(set(self.rag_card_ids)),
            "rag_injections": len(self.rag_card_ids),
            "wall_seconds": round(self.wall_seconds, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "confirmed_versions": sorted(set(self.confirmed_versions)),
            "false_positive_versions": sorted(set(self.false_positive_versions)),
        }


def decide_rag_adoption(baseline: ArmMetrics, with_rag: ArmMetrics) -> dict[str, Any]:
    """Apply v6 Plan Section A.3 adoption gate.

    Enable by default ONLY when confirmed hacks strictly increase with no rise
    in false positives and no drop in coverage (versions_checked).
    """
    delta_confirmed = with_rag.confirmed_hacks - baseline.confirmed_hacks
    delta_fp = with_rag.false_positives - baseline.false_positives
    delta_coverage = with_rag.versions_checked - baseline.versions_checked
    delta_tokens = with_rag.total_tokens - baseline.total_tokens

    enable = delta_confirmed > 0 and delta_fp <= 0 and delta_coverage >= 0
    if enable:
        decision = "enable_by_default"
        reason = (
            f"RAG increased confirmed hacks by +{delta_confirmed} "
            f"with no extra false positives (delta_fp={delta_fp}) and intact coverage."
        )
    elif delta_fp > 0:
        decision = "keep_optional"
        reason = f"RAG introduced +{delta_fp} false positives; keep opt-in only."
    elif delta_coverage < 0:
        decision = "keep_optional"
        reason = f"RAG reduced checked version coverage ({delta_coverage}); keep opt-in only."
    else:
        decision = "keep_optional"
        reason = (
            f"No net gain in confirmed hacks (delta={delta_confirmed}); "
            "keep RAG optional via --rag-index / rag_index_path."
        )

    hit_rate = (with_rag.rounds_with_rag / with_rag.rounds_total) if with_rag.rounds_total else 0.0
    vector_note = (
        "Tag-based retrieval had low hit rate (<30%); consider semantic vectors only if relevant bank cards were missed."
        if with_rag.rounds_total > 0 and hit_rate < 0.30
        else "Tag-based retrieval hit rate is healthy; no vector index required."
    )
    return {
        "enable_by_default": enable,
        "decision": decision,
        "reason": reason,
        "delta_confirmed": delta_confirmed,
        "delta_false_positives": delta_fp,
        "delta_versions_checked": delta_coverage,
        "delta_tokens": delta_tokens,
        "vector_retrieval_note": vector_note,
    }


def run_ab_evaluation(
    problems_dir: Path,
    problem_ids: Sequence[str],
    work_dir: Path,
    *,
    rag_index_path: Path,
    seed: int = 27,
    token_budget: int = 40_000,
    max_iterations: int = 2,
    seconds_per_arm: float = 120.0,
    raw_replies_provider: Callable[[str, str, bool], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Compare identical synthesis runs with and without RAG on a fixed holdout set."""
    bank = RagBank.load(rag_index_path)

    def _run_arm(arm_name: str, use_rag: bool) -> ArmMetrics:
        metrics = ArmMetrics(arm=arm_name)
        arm_start = monotonic()
        arm_deadline = arm_start + seconds_per_arm
        runner = ProblemRunner(problems_dir=problems_dir, cache_dir=work_dir / f"cache-{arm_name}")
        budget = TokenBudget(total_limit=token_budget)

        for pid in problem_ids:
            if monotonic() >= arm_deadline:
                break
            pdir = problems_dir / pid
            stmt_path = pdir / "statement.md"
            if not stmt_path.is_file():
                continue
            statement = stmt_path.read_text(encoding="utf-8-sig")
            ref_spec, var_specs = runner.discover_solutions(pid)
            ref_src = ref_spec.source_path.read_text(encoding="utf-8-sig")
            decl = load_declarative_profile(pdir, pid)
            profile = decl[0] if decl is not None else TaskProfile(pid, lambda _b: None, check_default_tokens)
            open_versions = [v.version_id for v in var_specs]

            for vspec in var_specs:
                if monotonic() >= arm_deadline:
                    break
                var_src = vspec.source_path.read_text(encoding="utf-8-sig")
                card = analyze_variant(ref_src, var_src, vspec.language)
                replies = raw_replies_provider(pid, vspec.version_id, use_rag) if raw_replies_provider else None
                res = run_generator_synthesis(
                    pid,
                    vspec.version_id,
                    statement,
                    ref_src,
                    var_src,
                    card,
                    profile,
                    runner,
                    open_versions=open_versions,
                    budget=budget,
                    max_iterations=max_iterations,
                    seed=seed,
                    deadline=arm_deadline,
                    raw_replies=replies,
                    rag_bank=bank if use_rag else None,
                )
                metrics.versions_checked += 1
                metrics.prompt_tokens += res.usage.prompt_tokens
                metrics.completion_tokens += res.usage.completion_tokens
                metrics.total_tokens += res.usage.total_tokens
                for it in res.iterations:
                    metrics.rounds_total += 1
                    if it.rag_card_ids:
                        metrics.rounds_with_rag += 1
                        metrics.rag_card_ids.extend(it.rag_card_ids)

                if vspec.version_id in res.hacked_inputs:
                    metrics.raw_candidates += 1
                    data, verdict, _reason = res.hacked_inputs[vspec.version_id]
                    conf = confirm_with_runner(
                        runner, profile, data, vspec.version_id, verdict,
                        deadline=arm_deadline, max_trials=6,
                    )
                    if conf.data is not None:
                        metrics.confirmed_hacks += 1
                        metrics.confirmed_versions.append(vspec.version_id)
                    else:
                        metrics.false_positives += 1
                        metrics.false_positive_versions.append(vspec.version_id)

        metrics.wall_seconds = monotonic() - arm_start
        return metrics

    baseline = _run_arm("baseline_v5", use_rag=False)
    with_rag = _run_arm("rag_v6", use_rag=True)
    decision = decide_rag_adoption(baseline, with_rag)
    report = {
        "bank_version": bank.bank_version,
        "bank_cards": len(bank.cards),
        "holdout_problem_ids": list(problem_ids),
        "seed": seed,
        "token_budget": token_budget,
        "max_iterations": max_iterations,
        "baseline": baseline.to_dict(),
        "with_rag": with_rag.to_dict(),
        "decision": decision,
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "rag-ab-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run A/B evaluation comparing RAG vs no-RAG synthesis.")
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--problem-id", action="append", required=True, dest="problem_ids")
    parser.add_argument("--rag-index", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("work/rag-ab-eval"))
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--token-budget", type=int, default=40_000)
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--seconds-per-arm", type=float, default=120.0)
    args = parser.parse_args(argv)

    report = run_ab_evaluation(
        args.problems,
        args.problem_ids,
        args.work,
        rag_index_path=args.rag_index,
        seed=args.seed,
        token_budget=args.token_budget,
        max_iterations=args.max_iterations,
        seconds_per_arm=args.seconds_per_arm,
    )
    print(json.dumps(report["decision"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
