"""Reproducible A/B evaluation harness for RAG vs no-RAG synthesis (Participant A, v6)."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import monotonic
from typing import Any

from harness.checkers.base import CheckResult, check_default_tokens
from harness.confirmation import confirm_with_runner
from harness.runner import ProblemRunner
from harness.strategies.generator_synthesis import run_generator_synthesis
from harness.strategies.rag_bank import RagBank, statement_fingerprint
from harness.strategies.signals import analyze_variant
from harness.strategies.token_budget import TokenBudget
from harness.task_profile import TaskProfile, extract_samples, load_declarative_profile, self_check


# These profiles are evaluation-only. The statement pins prevent using an oracle
# after replacing a holdout task with a different task of the same ID.
_V8_HOLDOUT = {
    "11": "7d9b97f2fe29c6a444e9a7006b1e54f294e68fa9d6783c73ac938b0c7120763f",
    "12": "78601a05ceebd0b3f4e726495fa87b4c447831d6805db0ec424a9e7eb1985409",
    "13": "9e58b5450992eb0a2de8e915be52356172d616a7cfb32dd680dc2594599e4949",
}


def _integer_row(lines: Iterator[bytes], length: int) -> list[int]:
    values = next(lines, b"").split()
    if len(values) != length or any(not word.isdigit() for word in values):
        raise ValueError(f"Expected a row of {length} unsigned integers")
    return list(map(int, values))


def _holdout_graph(data: bytes) -> None:
    lines = iter(data.splitlines())
    n, m = _integer_row(lines, 2)
    if not (1 <= n <= 200_000 and 0 <= m <= 200_000):
        raise ValueError("Vertex or edge count out of range")
    edges: set[tuple[int, int]] = set()

    def edge(u: int, v: int) -> tuple[int, int]:
        a, b = sorted((u, v))
        if not 1 <= a < b <= n:
            raise ValueError("Invalid edge endpoints")
        return a, b

    for _ in range(m):
        uv = edge(*_integer_row(lines, 2))
        if uv in edges:
            raise ValueError("Duplicate starting edge")
        edges.add(uv)
    q, = _integer_row(lines, 1)
    if not 1 <= q <= 200_000:
        raise ValueError("Query count out of range")
    has_answer = False
    for _ in range(q):
        row = next(lines, b"").split()
        if row == [b"3"]:
            has_answer = True
        elif len(row) == 3 and row[0] in {b"1", b"2"} and all(word.isdigit() for word in row[1:]):
            uv = edge(int(row[1]), int(row[2]))
            if row[0] == b"1" and uv not in edges:
                edges.add(uv)
            elif row[0] == b"2" and uv in edges:
                edges.remove(uv)
            else:
                raise ValueError("Edge update contradicts graph state")
        else:
            raise ValueError("Malformed query")
    if not has_answer or any(line.strip() for line in lines):
        raise ValueError("Missing output query or extra input")


def _holdout_arrays(data: bytes, *, coloring: bool) -> Iterator[tuple[int, list[int]]]:
    lines = iter(data.splitlines())
    tests, = _integer_row(lines, 1)
    if not 1 <= tests <= (10_000 if coloring else 20_000):
        raise ValueError("Test count out of range")
    total = 0
    for _ in range(tests):
        header = _integer_row(lines, 2 if coloring else 1)
        n, k = header if coloring else (header[0], 1)
        total += n
        if not 1 <= k <= n or total > (200_000 if coloring else 199_999):
            raise ValueError("Invalid size or total size")
        values = _integer_row(lines, n)
        if min(values) < 1 or max(values) > (n if coloring else 10**18):
            raise ValueError("Array value out of range")
        if not coloring and len(set(values)) != n:
            raise ValueError("Expected distinct array elements")
        yield k, values
    if any(line.strip() for line in lines):
        raise ValueError("Extra input")


def _validate_arrays(data: bytes, *, coloring: bool) -> None:
    for _ in _holdout_arrays(data, coloring=coloring):
        pass


def _check_coloring(input_text: str, reference: str, candidate: str) -> CheckResult:
    del reference  # The optimum follows independently from the value frequencies.
    lines = iter(candidate.encode().splitlines())
    try:
        for k, values in _holdout_arrays(input_text.encode(), coloring=True):
            colors = _integer_row(lines, len(values))
            painted = [(value, color) for value, color in zip(values, colors) if color]
            counts = Counter(color for _, color in painted)
            optimum = sum(min(k, count) for count in Counter(values).values()) // k * k
            if (max(colors) > k or len(set(painted)) != len(painted) or len(painted) != optimum
                    or any(count != optimum // k for count in counts.values())):
                return CheckResult(False, "WA", "Invalid or suboptimal coloring")
        if any(line.strip() for line in lines):
            raise ValueError("Extra output")
    except ValueError as exc:
        return CheckResult(False, "WA", str(exc))
    return CheckResult(True, "OK", "Valid optimal coloring")


def _holdout_profile(pid: str, statement: str) -> TaskProfile:
    if _V8_HOLDOUT.get(pid) != statement_fingerprint(statement):
        raise ValueError(f"Task {pid} does not match the v8 holdout fingerprint")
    validate = _holdout_graph if pid == "11" else lambda data: _validate_arrays(data, coloring=pid == "13")
    checker = _check_coloring if pid == "13" else check_default_tokens
    for data, output in extract_samples(statement):
        validate(data)
        if not checker(data.decode(), output, output).ok:
            raise ValueError(f"Holdout checker for {pid} rejects an official example")
    return TaskProfile(pid, validate, checker, answer_kind="multiple" if pid == "13" else "exact", source="holdout")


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
    inconclusive: list[dict[str, str]] = field(default_factory=list)
    target_versions: list[str] = field(default_factory=list)
    failed_rounds: Counter = field(default_factory=Counter)
    per_target: list[dict[str, Any]] = field(default_factory=list)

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
            "inconclusive": self.inconclusive,
            "target_versions": self.target_versions,
            "failed_rounds": dict(self.failed_rounds),
            "per_target": self.per_target,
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

    incomplete = bool(baseline.inconclusive or with_rag.inconclusive)
    enable = delta_confirmed > 0 and delta_fp <= 0 and delta_coverage >= 0 and not incomplete
    if enable:
        decision = "enable_by_default"
        reason = (
            f"RAG increased confirmed hacks by +{delta_confirmed} "
            f"with no extra false positives (delta_fp={delta_fp}) and intact coverage."
        )
    elif incomplete:
        decision = "keep_optional"
        reason = "Some candidates could not be independently replayed; keep RAG opt-in."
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
    seconds_per_target: float = 60.0,
    v8_holdout: bool = False,
    rag_first: bool = False,
    raw_replies_provider: Callable[[str, str, bool], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run both arms in the same target order with independently verified profiles."""
    bank = RagBank.load(rag_index_path)
    if min(seconds_per_arm, seconds_per_target, max_iterations, token_budget) <= 0:
        raise ValueError("Evaluation time, iteration count, and token budget must be positive")
    if len(set(problem_ids)) != len(problem_ids):
        raise ValueError("Holdout problem IDs must be unique")
    runner = ProblemRunner(problems_dir=problems_dir, cache_dir=work_dir / "cache")
    tasks = {}
    for pid in problem_ids:
        pdir = problems_dir / pid
        statement = (pdir / "statement.md").read_text(encoding="utf-8-sig")
        digest = statement_fingerprint(statement)
        if any(str(card.verification.get("problem_id", "")) == pid
               or card.verification.get("statement_sha256") == digest for card in bank.cards):
            raise ValueError(f"RAG bank contains training evidence from holdout problem {pid}")
        ref, variants = runner.discover_solutions(pid)
        if v8_holdout:
            profile = _holdout_profile(pid, statement)
        else:
            declared = load_declarative_profile(pdir, pid)
            if declared is None and raw_replies_provider is not None:
                profile = TaskProfile(pid, lambda _: None, check_default_tokens, source="evaluation_fixture")
            elif declared is None:
                raise ValueError(f"Holdout {pid} requires a verified profile or --v8-holdout")
            else:
                profile, controls = declared
                errors = self_check(profile, controls)
                if errors or profile.confirmation_issue("WA"):
                    raise ValueError(f"Holdout {pid} has an unverified profile: {errors or profile.limitations}")
        tasks[pid] = statement, ref.source_path.read_text(encoding="utf-8-sig"), variants, profile

    # Interleave tasks so a slow early task cannot consume the entire holdout budget.
    targets = [(pid, variants[index]) for index in range(max(len(t[2]) for t in tasks.values()))
               for pid, (_, _, variants, _) in tasks.items() if index < len(variants)]

    def _run_arm(arm_name: str, use_rag: bool) -> ArmMetrics:
        metrics = ArmMetrics(arm=arm_name)
        arm_start = monotonic()
        arm_deadline = arm_start + seconds_per_arm
        budget = TokenBudget(total_limit=token_budget)
        executed: set[str] = set()
        confirmed: set[str] = set()
        for pid, vspec in targets:
            if monotonic() >= arm_deadline:
                break
            started = monotonic()
            until = min(arm_deadline, started + seconds_per_target)
            statement, ref_src, var_specs, profile = tasks[pid]
            open_versions = [v.version_id for v in var_specs]
            var_src = vspec.source_path.read_text(encoding="utf-8-sig")
            card = analyze_variant(ref_src, var_src, vspec.language)
            replies = raw_replies_provider(pid, vspec.version_id, use_rag) if raw_replies_provider else None
            res = run_generator_synthesis(
                pid, vspec.version_id, statement, ref_src, var_src, card, profile, runner,
                open_versions=open_versions, budget=budget, max_iterations=max_iterations,
                seed=seed, deadline=until, raw_replies=replies, rag_bank=bank if use_rag else None,
            )
            metrics.target_versions.append(vspec.version_id)
            metrics.prompt_tokens += res.usage.prompt_tokens
            metrics.completion_tokens += res.usage.completion_tokens
            metrics.total_tokens += res.usage.total_tokens
            for it in res.iterations:
                executed.update(it.executed)
                if it.error:
                    metrics.failed_rounds[it.error.split(":", 1)[0]] += 1
                if it.rag_card_ids:
                    metrics.rounds_with_rag += 1
                    metrics.rag_card_ids.extend(it.rag_card_ids)
            metrics.rounds_total += len(res.iterations)
            for version, (data, verdict, _) in res.hacked_inputs.items():
                if version in confirmed:
                    continue
                metrics.raw_candidates += 1
                conf = confirm_with_runner(
                    runner, profile, data, version, verdict, deadline=arm_deadline, max_trials=0,
                )
                if conf.data is not None:
                    confirmed.add(version)
                elif any(f"got {outcome}:" in conf.reason for outcome in ("OK", "WA", "RE", "TLE_UNCONFIRMED")):
                    metrics.false_positives += 1
                    metrics.false_positive_versions.append(version)
                else:
                    metrics.inconclusive.append({"version": version, "reason": conf.reason})
            metrics.per_target.append({"version": vspec.version_id, "seconds": round(monotonic() - started, 3),
                                       "rounds": [it.to_dict() for it in res.iterations]})
        metrics.confirmed_versions = sorted(confirmed)
        metrics.confirmed_hacks = len(confirmed)
        metrics.versions_checked = len(executed)
        metrics.wall_seconds = monotonic() - arm_start
        return metrics

    order = ("with_rag", "baseline") if rag_first else ("baseline", "with_rag")
    arms = {name: _run_arm(name, use_rag=name == "with_rag") for name in order}
    baseline, with_rag = arms["baseline"], arms["with_rag"]
    decision = decide_rag_adoption(baseline, with_rag)
    report = {
        "bank_version": bank.bank_version,
        "bank_cards": len(bank.cards),
        "holdout_problem_ids": list(problem_ids),
        "holdout_statement_sha256": {pid: statement_fingerprint(task[0]) for pid, task in tasks.items()},
        "target_count": len(targets),
        "arm_order": list(order),
        "live": raw_replies_provider is None,
        "seed": seed,
        "token_budget": token_budget,
        "max_iterations": max_iterations,
        "seconds_per_arm": seconds_per_arm,
        "seconds_per_target": seconds_per_target,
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
    parser.add_argument("--seconds-per-target", type=float, default=60.0)
    parser.add_argument("--v8-holdout", action="store_true", help="Use pinned evaluation profiles for problems 11–13")
    parser.add_argument("--rag-first", action="store_true", help="Run the RAG arm before baseline")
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
        seconds_per_target=args.seconds_per_target,
        v8_holdout=args.v8_holdout,
        rag_first=args.rag_first,
    )
    print(json.dumps(report["decision"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
