"""Autonomous multi-phase pipeline (Phases 0-4) with two-pass scheduling & atomic reports."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any, Literal

from countertests import save_candidate
from harness.catalog import discover_catalog
from harness.confirmation import confirm_with_runner
from harness.input_gate import InputBudgetExceeded, validate_candidate
from harness.runner import BatchEvaluation, ProblemRunner
from harness.strategies.generated_profile import bootstrap_profile_with_qwen
from harness.strategies.generator_synthesis import (
    SynthesisIteration,
    run_generator_synthesis,
    synthesize_edge_cases_with_qwen,
)
from harness.strategies.isolated_worker import IsolatedWorker
from harness.strategies.mutations import apply_mutations
from harness.strategies.qwen_client import QWEN_MODEL, call_qwen, extract_json_content
from harness.strategies.rag import RagIndex, RagMode, recipe_inputs
from harness.strategies.signals import SuspectCard, analyze_variant, cpu_growth
from harness.strategies.token_budget import TokenBudget, estimate_tokens
from harness.strategies.universal_fuzzer import generate_universal_cases
from harness.task_profile import (
    WITNESS_KINDS,
    TaskProfile,
    build_fallback_profile,
    extract_samples,
    load_declarative_profile,
    self_check,
)

RunMode = Literal["full", "zero-llm", "baseline-raw"]


@dataclass
class VersionOutcome:
    version_id: str
    status: str = "open"  # "hacked", "matched", "requires_checker", "tle_unconfirmed", "error"
    verdict: str = "OK"
    phase: str | None = None
    strategy: str | None = None
    input_path: str | None = None
    input_bytes: int | None = None
    evidence: str = ""
    repro_command: str | None = None
    suspect_signals: list[str] = field(default_factory=list)
    max_cpu_ratio: float = 0.0
    max_cand_cpu: float = 0.0
    _best_data: bytes | None = field(default=None, repr=False)
    _candidate_at: float | None = field(default=None, repr=False)

    def maybe_record_hack(
        self,
        *,
        data: bytes,
        verdict: str,
        reason: str,
        phase: str,
        strategy: str,
    ) -> bool:
        """Store or minimize hack candidate (smaller byte size wins for WA/RE; keep TLE)."""
        if self._best_data is not None:
            if self.verdict in {"WA", "RE"} and verdict == "TLE":
                return False
            if self.verdict == verdict and len(data) >= len(self._best_data):
                return False
        self._best_data = data
        self._candidate_at = monotonic()
        self.status = "hacked"
        self.verdict = verdict
        self.phase = phase
        self.strategy = strategy
        self.input_bytes = len(data)
        self.evidence = reason
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "status": self.status,
            "verdict": self.verdict,
            "phase": self.phase,
            "strategy": self.strategy,
            "input_path": self.input_path,
            "input_bytes": self.input_bytes,
            "evidence": self.evidence,
            "repro_command": self.repro_command,
            "suspect_signals": self.suspect_signals,
            "max_cpu_ratio": round(self.max_cpu_ratio, 3),
            "max_cand_cpu": round(self.max_cand_cpu, 6),
        }


@dataclass
class _TaskContext:
    pid: str
    task_dir: Path
    version_ids: tuple[str, ...]
    ref_src: str
    statement: str
    var_sources: dict[str, str]
    cards: dict[str, SuspectCard]
    profile: TaskProfile
    self_check_errors: list[str]
    outcomes: dict[str, VersionOutcome]
    cpu_samples: dict[str, list[tuple[int, float, float]]]
    observations: list[dict[str, Any]]
    task_status: str = "completed"
    recipe_families: dict[str, list[str]] = field(default_factory=dict)
    recipe_trace: list[dict[str, Any]] = field(default_factory=list)
    synth_iters_done: dict[str, int] = field(default_factory=dict)
    synthesis_history: dict[str, list[SynthesisIteration]] = field(default_factory=dict)


def _git_head(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _resolve_profile(
    pid: str,
    task_dir: Path,
    problems_dir: Path,
    ref_src: str,
    statement: str,
    runner: ProblemRunner,
    *,
    mode: RunMode,
    budget: TokenBudget,
    worker: IsolatedWorker,
    deadline: float | None,
    bootstrap_replies: dict[str, list[dict[str, Any]]] | None,
) -> tuple[TaskProfile, list[str]]:
    declarative = load_declarative_profile(task_dir, pid)
    if declarative is not None:
        profile, controls = declarative
        errs = self_check(profile, controls, deadline=deadline)
        if not errs:
            return profile, []
        fallback, _ = build_fallback_profile(task_dir, pid, problems_root=problems_dir)
        return (
            TaskProfile(
                problem_id=fallback.problem_id,
                validate=fallback.validate,
                checker=fallback.checker,
                answer_kind=fallback.answer_kind,
                max_input_bytes=fallback.max_input_bytes,
                source="fallback",
                requires_checker=fallback.answer_kind in WITNESS_KINDS,
                eps=fallback.eps,
                input_trust="uncertain",
                limitations=tuple(errs),
            ),
            errs,
        )

    fallback, _ = build_fallback_profile(task_dir, pid, problems_root=problems_dir)
    if fallback.source == "contest" or mode != "full":
        return fallback, []
    if budget.total_limit == 0 and not (bootstrap_replies and pid in bootstrap_replies):
        return fallback, []

    ref_spec, _ = runner.discover_solutions(pid)
    limits = runner.get_limits(pid)

    def _ref_output_cb(data: bytes, cb_deadline: float | None) -> str | None:
        res = runner._run_spec(ref_spec, data, limits.cpu_seconds, limits.memory_mib, cb_deadline)
        return res.stdout if res.status == "OK" else None

    synthesized, errs, _ = bootstrap_profile_with_qwen(
        pid,
        statement,
        ref_src,
        budget=budget if not (bootstrap_replies and pid in bootstrap_replies) else None,
        worker=worker,
        raw_replies=(bootstrap_replies or {}).get(pid),
        fallback_profile=fallback,
        deadline=deadline,
        reference_output=_ref_output_cb,
    )
    return (synthesized or fallback), errs


def _run_raw_baseline(
    pid: str,
    target_version: str,
    statement: str,
    ref_src: str,
    var_src: str,
    profile: TaskProfile,
    runner: ProblemRunner,
    open_versions: list[str],
    budget: TokenBudget,
    *,
    deadline: float | None,
    raw_reply: dict[str, Any] | None = None,
) -> dict[str, tuple[bytes, str, str]]:
    sys_prompt = (
        "Подбери допустимые входы для поиска ошибки в олимпиадной задаче. "
        'Верни ТОЛЬКО JSON: {"cases":[{"input":"полный текст входа","explanation":"почему"}]}.'
    )
    user_payload = {
        "problem_id": pid,
        "target_version": target_version,
        "statement": statement,
        "reference": ref_src,
        "variant": var_src,
    }
    if raw_reply is None:
        res = budget.reserve(estimate_tokens(sys_prompt) + estimate_tokens(user_payload), 2048)
        if res is None:
            return {}
        try:
            timeout = 90.0 if deadline is None else max(5.0, min(90.0, deadline - monotonic() - 1.0))
            raw = call_qwen(sys_prompt, user_payload, max_tokens=2048, timeout=timeout)
        except ValueError:
            budget.reconcile(res, None)
            return {}
        try:
            parsed, usage = extract_json_content(raw)
        except Exception:  # noqa: BLE001
            budget.reconcile(res, None)
            return {}
        budget.reconcile(res, usage)
    else:
        parsed, _ = extract_json_content(raw_reply)

    found: dict[str, tuple[bytes, str, str]] = {}
    for item in parsed.get("cases") or []:
        if not isinstance(item, dict) or not isinstance(item.get("input"), str):
            continue
        data = (item["input"].strip() + "\n").encode("utf-8")
        try:
            validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
        except (InputBudgetExceeded, ValueError):
            continue
        ev = runner.evaluate_input(
            pid,
            data,
            input_name=f"raw:{target_version}",
            versions=open_versions,
            checker=profile.checker,
            validate=None,
            deadline=deadline,
        )
        if ev.reference.verdict != "OK":
            continue
        for v in ev.versions:
            if v.is_hack and not (v.verdict == "WA" and profile.requires_checker and not v.is_tier1_objective):
                prev = found.get(v.version_id)
                if prev is None or len(data) < len(prev[0]):
                    found[v.version_id] = (data, v.verdict, v.reason)
    return found


def run_autonomous_pipeline(
    problems_path: Path,
    work_dir: Path,
    *,
    seconds: float = 180.0,
    token_budget: int | None = 100_000,
    mode: RunMode = "full",
    seed: int = 27,
    max_fuzzer_cases: int = 260,
    max_synth_iters: int = 3,
    bootstrap_replies: dict[str, list[dict[str, Any]]] | None = None,
    synth_replies: dict[str, list[dict[str, Any]]] | None = None,
    raw_replies: dict[str, dict[str, Any]] | None = None,
    edge_case_replies: dict[str, dict[str, Any]] | None = None,
    rag_mode: RagMode = "off",
    rag_index: RagIndex | None = None,
    verify_candidates: bool = False,
) -> dict[str, Any]:
    """Run Phases 0-4 with two-pass fair scheduling and atomic reporting on any task directory."""
    if rag_mode not in {"off", "cards", "recipes"}:
        raise ValueError(f"Unknown RAG mode: {rag_mode}")
    if rag_mode != "off" and (rag_index is None or mode != "full"):
        raise ValueError("RAG requires the full pipeline and a card bank")
    active_rag = rag_index if rag_mode != "off" else None
    started = monotonic()
    deadline = started + seconds
    problems_path = Path(problems_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    catalog = discover_catalog(problems_path)
    single_task = (problems_path / "statement.md").is_file() or any(
        (problems_path / f"{problems_path.name}-correct{sfx}").is_file() for sfx in (".py", ".cpp")
    )
    problems_dir = problems_path.parent if single_task else problems_path
    runner = ProblemRunner(problems_dir=problems_dir, cache_dir=work_dir / "cache")
    worker = IsolatedWorker()
    effective_budget = 0 if mode == "zero-llm" else token_budget
    budget = TokenBudget(total_limit=effective_budget)
    all_allowed = {vid for vids in catalog.values() for vid in vids}
    catalog_items = list(catalog.items())
    contexts: dict[str, _TaskContext] = {}

    def apply_evaluation(
        ctx: _TaskContext, ev: BatchEvaluation, data: bytes, *, phase: str, strategy: str
    ) -> None:
        if ev.reference.verdict != "OK":
            ctx.observations.append(
                {"input": ev.input_name, "reference": ev.reference.verdict, "reason": ev.reference.reason}
            )
            return
        for v in ev.versions:
            out = ctx.outcomes[v.version_id]
            ctx.cpu_samples[v.version_id].append((len(data), ev.reference.cpu_time_s, v.cpu_time_s))
            if v.verdict == "TLE_UNCONFIRMED" or (v.verdict == "TLE" and not v.is_hack):
                if out.status in {"open", "matched"}:
                    out.status = "tle_unconfirmed"
                    out.verdict = v.verdict
                    out.evidence = v.reason
                    out.input_bytes = len(data)
            elif v.is_hack:
                if v.verdict == "WA" and ctx.profile.requires_checker and not v.is_tier1_objective:
                    if out.status == "open":
                        out.status = "requires_checker"
                        out.verdict = "NEEDS_REVIEW"
                        out.evidence = "Multiple valid answers possible without verified witness checker"
                    continue
                out.maybe_record_hack(
                    data=data,
                    verdict=v.verdict,
                    reason=v.reason,
                    phase=phase,
                    strategy=strategy,
                )
            elif v.verdict == "OK" and out.status == "open":
                out.status = "matched"

    def persist_and_build_report(*, benchmark: dict[str, Any] | None = None) -> dict[str, Any]:
        task_reports: dict[str, Any] = {}
        phase_counts: dict[str, int] = {}
        verdict_counts: dict[str, int] = {}

        for pid, ctx in contexts.items():
            cpu_limit = runner.get_limits(pid).cpu_seconds
            for vid, out in ctx.outcomes.items():
                slope = cpu_growth(ctx.cpu_samples[vid], cpu_limit=cpu_limit)
                out.max_cpu_ratio = slope.max_ratio
                out.max_cand_cpu = slope.max_cand_cpu
                if out.status == "hacked" and out._best_data is not None:
                    saved = save_candidate(
                        work_dir,
                        vid,
                        out._best_data,
                        out.verdict,
                        out.evidence,
                        allowed_versions=all_allowed,
                    )
                    out.input_path = str(saved)
                    out.repro_command = f"python3 -B -m harness --problems-dir {problems_dir} run {pid} {saved}"
                    if out.phase:
                        phase_counts[out.phase] = phase_counts.get(out.phase, 0) + 1
                    verdict_counts[out.verdict] = verdict_counts.get(out.verdict, 0) + 1

            status = ctx.task_status
            if ctx.profile.requires_checker and any(
                o.status == "requires_checker" for o in ctx.outcomes.values()
            ):
                status = "requires_checker"
            elif any(o.status != "hacked" for o in ctx.outcomes.values()) and status == "completed":
                status = "partial"

            task_reports[pid] = {
                "status": status,
                "profile_source": ctx.profile.source,
                "answer_kind": ctx.profile.answer_kind,
                "input_trust": ctx.profile.input_trust,
                "requires_checker": ctx.profile.requires_checker,
                "limitations": list(ctx.profile.limitations),
                "self_check_errors": ctx.self_check_errors,
                "observations": ctx.observations[-25:],
                "synthesis_rounds": {
                    version: [round_.to_dict() for round_ in rounds]
                    for version, rounds in ctx.synthesis_history.items()
                },
                "versions": {vid: out.to_dict() for vid, out in ctx.outcomes.items()},
                **({"rag_recipes": ctx.recipe_trace} if rag_mode == "recipes" else {}),
            }

        total_versions = sum(len(v) for v in catalog.values())
        hacked_total = sum(
            1
            for trep in task_reports.values()
            for vrep in trep["versions"].values()
            if vrep["status"] == "hacked"
        )
        used_tokens = budget.committed_input + budget.committed_output
        report = {
            "metadata": {
                "commit": _git_head(Path(__file__).resolve().parents[1]),
                "model": QWEN_MODEL,
                "mode": mode,
                "seed": seed,
                "problems_path": str(problems_path),
                "elapsed_seconds": round(monotonic() - started, 3),
            },
            "summary": {
                "total_tasks": len(catalog),
                "total_versions": total_versions,
                "hacked_total": hacked_total,
                "hacked_by_phase": phase_counts,
                "hacked_by_verdict": verdict_counts,
                "tokens_per_hack": round(used_tokens / hacked_total, 1) if hacked_total else None,
            },
            "token_budget": budget.to_dict(),
            "tasks": task_reports,
        }
        if active_rag is not None:
            report["metadata"]["rag"] = {"mode": rag_mode, "bank_version": active_rag.version}
        if benchmark is not None:
            report["benchmark"] = benchmark
        _atomic_write_json(work_dir / "report.json", report)
        return report

    # =========================================================================
    # PASS 1 (Fair fast sweep across ALL tasks: first 75% of budget when >1 task)
    # =========================================================================
    pass1_end = deadline if len(catalog_items) == 1 else started + seconds * 0.75

    for task_idx, (pid, version_ids) in enumerate(catalog_items):
        remaining_p1 = max(0.0, pass1_end - monotonic())
        remaining_tasks = max(1, len(catalog_items) - task_idx)
        task_deadline = min(deadline, monotonic() + remaining_p1 / remaining_tasks)

        task_dir = problems_dir / pid
        ref_spec, var_specs = runner.discover_solutions(pid)
        ref_src = ref_spec.source_path.read_text(encoding="utf-8-sig")
        stmt_path = task_dir / "statement.md"
        statement = stmt_path.read_text(encoding="utf-8-sig") if stmt_path.is_file() else ""

        outcomes: dict[str, VersionOutcome] = {vid: VersionOutcome(vid) for vid in version_ids}
        cards: dict[str, SuspectCard] = {}
        var_sources: dict[str, str] = {}
        for spec in var_specs:
            src = spec.source_path.read_text(encoding="utf-8-sig")
            var_sources[spec.version_id] = src
            card = analyze_variant(ref_src, src, spec.language, statement)
            cards[spec.version_id] = card
            outcomes[spec.version_id].suspect_signals = [s.code for s in card.signals]

        # Phase 0: Profile + self-check (allow up to 45s for loaded Qwen server)
        boot_window = min(max(30.0, (task_deadline - monotonic()) * 0.65), max(5.0, deadline - monotonic() - 5.0))
        profile, self_check_errors = _resolve_profile(
            pid,
            task_dir,
            problems_dir,
            ref_src,
            statement,
            runner,
            mode=mode,
            budget=budget,
            worker=worker,
            deadline=min(deadline, monotonic() + boot_window),
            bootstrap_replies=bootstrap_replies,
        )

        ctx = _TaskContext(
            pid=pid,
            task_dir=task_dir,
            version_ids=tuple(version_ids),
            ref_src=ref_src,
            statement=statement,
            var_sources=var_sources,
            cards=cards,
            profile=profile,
            self_check_errors=self_check_errors,
            outcomes=outcomes,
            cpu_samples={vid: [] for vid in version_ids},
            observations=[],
        )
        contexts[pid] = ctx

        # Phase 2A: Statement samples + mutations
        samples = extract_samples(statement)
        if mode != "baseline-raw":
            for idx, (s_bytes, _) in enumerate(samples):
                if monotonic() >= task_deadline:
                    ctx.task_status = "budget_exhausted"
                    break
                open_v = [vid for vid, o in ctx.outcomes.items() if o.status != "hacked"]
                if not open_v:
                    break
                ev = runner.evaluate_input(
                    pid,
                    s_bytes,
                    input_name=f"sample:{idx+1}",
                    versions=open_v,
                    checker=profile.checker,
                    validate=profile.validate,
                    deadline=task_deadline,
                )
                apply_evaluation(ctx, ev, s_bytes, phase="phase2_samples", strategy="statement_sample")
                if profile.source == "contest" and profile.input_trust != "uncertain":
                    for mut in apply_mutations(pid, s_bytes.decode("utf-8", errors="replace")):
                        if monotonic() >= task_deadline:
                            break
                        m_bytes = mut.input_text.encode("utf-8")
                        try:
                            validate_candidate(m_bytes, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
                        except (InputBudgetExceeded, ValueError):
                            continue
                        open_v = [vid for vid, o in ctx.outcomes.items() if o.status != "hacked"]
                        if not open_v:
                            break
                        mev = runner.evaluate_input(
                            pid,
                            m_bytes,
                            input_name=f"mut:{mut.name}",
                            versions=open_v,
                            checker=profile.checker,
                            validate=None,
                            deadline=task_deadline,
                        )
                        apply_evaluation(ctx, mev, m_bytes, phase="phase2_mutations", strategy=mut.name)

            # Never trust mutated/fuzzed/synthesized inputs if no input validator succeeded!
            has_validator = profile.input_trust != "uncertain"

            # Phase 2B: Universal 0-token fuzzer FIRST (fast, 0 tokens, batch validated!)
            if has_validator and monotonic() < task_deadline and any(o.status != "hacked" for o in ctx.outcomes.values()):
                for f_idx, cand_bytes in enumerate(
                    generate_universal_cases(
                        statement,
                        list(cards.values()),
                        profile.validate,
                        max_input_bytes=profile.max_input_bytes,
                        max_cases=max_fuzzer_cases,
                        validate_batch_fn=profile.validate_batch,
                        schema=profile.schema,
                        seed=seed,
                        deadline=task_deadline,
                    )
                ):
                    if monotonic() >= task_deadline:
                        ctx.task_status = "budget_exhausted"
                        break
                    open_v = [vid for vid, o in ctx.outcomes.items() if o.status != "hacked"]
                    if not open_v:
                        break
                    ev = runner.evaluate_input(
                        pid,
                        cand_bytes,
                        input_name=f"fuzzer:{f_idx+1}",
                        versions=open_v,
                        checker=profile.checker,
                        validate=None,
                        deadline=task_deadline,
                    )
                    apply_evaluation(ctx, ev, cand_bytes, phase="phase2_fuzzer", strategy="universal_fuzzer")

            if (
                rag_mode == "recipes" and active_rag is not None and has_validator
                and not profile.unchecked_constraints and monotonic() < task_deadline
            ):
                # Keep the local probes small and leave most of the task budget to the pipeline.
                recipe_deadline = min(task_deadline, monotonic() + (task_deadline - monotonic()) * 0.20)
                seen_recipes: set[bytes] = set()
                for vid in version_ids:
                    if monotonic() >= recipe_deadline:
                        break
                    if ctx.outcomes[vid].status == "hacked":
                        continue
                    lookup_started = perf_counter()
                    matches = active_rag.retrieve(
                        statement, ref_src, profile.schema, cards[vid], [], recipes_only=True,
                    )
                    lookup_seconds = perf_counter() - lookup_started
                    if not matches:
                        ctx.recipe_trace.append({
                            "version_id": vid, "card_ids": [], "matched_signals": [],
                            "lookup_seconds": lookup_seconds, "valid": 0, "checked": 0, "candidates": [],
                        })
                    for match, signals in matches:
                        trace: dict[str, Any] = {
                            "version_id": vid, "card_ids": [match.id], "matched_signals": signals,
                            "lookup_seconds": lookup_seconds, "valid": 0, "checked": 0, "candidates": [],
                        }
                        ctx.recipe_trace.append(trace)
                        lookup_seconds = 0.0
                        for data in recipe_inputs(match.recipe, profile.schema):
                            open_v = [version for version, out in ctx.outcomes.items() if out.status != "hacked"]
                            if vid not in open_v or monotonic() >= recipe_deadline:
                                break
                            if data in seen_recipes:
                                continue
                            seen_recipes.add(data)
                            try:
                                validate_candidate(data, validate=profile.validate, max_input_bytes=profile.max_input_bytes)
                            except (InputBudgetExceeded, ValueError):
                                continue
                            if monotonic() >= recipe_deadline:
                                break
                            trace["valid"] += 1
                            ev = runner.evaluate_input(
                                pid, data, input_name=f"rag:{match.id}", versions=open_v,
                                checker=profile.checker, validate=None, deadline=recipe_deadline,
                            )
                            trace["checked"] += 1
                            apply_evaluation(ctx, ev, data, phase="phase2_rag_recipe", strategy=match.id)
                            trace["candidates"].extend(
                                version for version in open_v
                                if ctx.outcomes[version].status == "hacked"
                            )
                        if trace["checked"]:
                            ctx.recipe_families.setdefault(vid, []).append(match.family)

            # Phase 2A+: Qwen Edge-Case Sniper (only when task still has >= 18s left and open versions)
            if (
                has_validator
                and mode == "full"
                and profile.source != "contest"
                and (budget.total_limit != 0 or (edge_case_replies and pid in edge_case_replies))
                and (task_deadline - monotonic() >= 18.0 or (edge_case_replies and pid in edge_case_replies))
                and any(o.status != "hacked" for o in ctx.outcomes.values())
                and not (bootstrap_replies and pid in bootstrap_replies and synth_replies)
            ):
                edge_inputs, _ = synthesize_edge_cases_with_qwen(
                    pid,
                    statement,
                    ref_src,
                    profile,
                    budget=budget if not (edge_case_replies and pid in edge_case_replies) else None,
                    worker=worker,
                    seed=seed,
                    deadline=min(task_deadline, monotonic() + max(15.0, (task_deadline - monotonic()) * 0.45)),
                    raw_reply=(edge_case_replies or {}).get(pid),
                )
                for e_idx, e_bytes in enumerate(edge_inputs):
                    if monotonic() >= task_deadline:
                        break
                    open_v = [vid for vid, o in ctx.outcomes.items() if o.status != "hacked"]
                    if not open_v:
                        break
                    ev = runner.evaluate_input(
                        pid,
                        e_bytes,
                        input_name=f"edge:{e_idx+1}",
                        versions=open_v,
                        checker=profile.checker,
                        validate=None,
                        deadline=task_deadline,
                    )
                    apply_evaluation(ctx, ev, e_bytes, phase="phase2_edge_cases", strategy="qwen_edge_sniper")

        # Phase 3 (Pass 1): First synthesis round (requires validated input profile!)
        if mode in {"full", "baseline-raw"} and profile.input_trust != "uncertain" and monotonic() < task_deadline:
            pass1_iters = max_synth_iters if len(catalog_items) == 1 else min(1, max_synth_iters)
            pending_vids = [vid for vid in version_ids if ctx.outcomes[vid].status != "hacked"]
            for idx_v, vid in enumerate(pending_vids):
                now = monotonic()
                if ctx.outcomes[vid].status == "hacked" or now >= task_deadline:
                    continue
                rem_versions = max(1, len(pending_vids) - idx_v)
                version_deadline = now + (task_deadline - now) / rem_versions
                open_v = [v for v, o in ctx.outcomes.items() if o.status != "hacked"]
                if mode == "baseline-raw":
                    found = _run_raw_baseline(
                        pid,
                        vid,
                        statement,
                        ref_src,
                        var_sources[vid],
                        profile,
                        runner,
                        open_v,
                        budget,
                        deadline=version_deadline,
                        raw_reply=(raw_replies or {}).get(vid),
                    )
                    for hv, (hdata, hverdict, hreason) in found.items():
                        ctx.outcomes[hv].maybe_record_hack(
                            data=hdata,
                            verdict=hverdict,
                            reason=hreason,
                            phase="phase3_raw_baseline",
                            strategy="raw_json",
                        )
                    ctx.synth_iters_done[vid] = 1
                else:
                    rep = run_generator_synthesis(
                        pid,
                        vid,
                        statement,
                        ref_src,
                        var_sources[vid],
                        cards[vid],
                        profile,
                        runner,
                        open_versions=open_v,
                        budget=budget if not (synth_replies and vid in synth_replies) else None,
                        worker=worker,
                        max_iterations=pass1_iters,
                        seed=seed,
                        deadline=version_deadline,
                        raw_replies=(synth_replies or {}).get(vid),
                        rag_index=active_rag,
                        recipe_families=tuple(ctx.recipe_families.get(vid, ())),
                    )
                    ctx.synthesis_history[vid] = rep.iterations
                    ctx.synth_iters_done[vid] = len(rep.iterations)
                    for hv, (hdata, hverdict, hreason) in rep.hacked_inputs.items():
                        ctx.outcomes[hv].maybe_record_hack(
                            data=hdata,
                            verdict=hverdict,
                            reason=hreason,
                            phase="phase3_synthesis",
                            strategy="generator_synthesis",
                        )

        # Atomic checkpoint after EVERY task so progress is never lost
        persist_and_build_report()

    # =========================================================================
    # PASS 2 (Deep refinement across tasks that STILL have open versions)
    # =========================================================================
    if mode == "full" and len(catalog_items) > 1 and max_synth_iters > 1 and monotonic() < deadline:
        open_tasks = [
            ctx
            for ctx in contexts.values()
            if ctx.profile.input_trust != "uncertain"
            and any(o.status != "hacked" for o in ctx.outcomes.values())
        ]
        for t_idx, ctx in enumerate(open_tasks):
            now = monotonic()
            if now >= deadline:
                break
            rem_tasks = max(1, len(open_tasks) - t_idx)
            task_deadline = min(deadline, now + (deadline - now) / rem_tasks)
            pending_vids = [vid for vid in ctx.version_ids if ctx.outcomes[vid].status != "hacked"]
            for idx_v, vid in enumerate(pending_vids):
                now_v = monotonic()
                if ctx.outcomes[vid].status == "hacked" or now_v >= task_deadline:
                    continue
                done_so_far = ctx.synth_iters_done.get(vid, 0)
                left_iters = max(0, max_synth_iters - done_so_far)
                if left_iters <= 0:
                    continue
                rem_v = max(1, len(pending_vids) - idx_v)
                version_deadline = now_v + (task_deadline - now_v) / rem_v
                open_v = [v for v, o in ctx.outcomes.items() if o.status != "hacked"]
                saved_replies = (synth_replies or {}).get(vid)
                rep = run_generator_synthesis(
                    ctx.pid,
                    vid,
                    ctx.statement,
                    ctx.ref_src,
                    ctx.var_sources[vid],
                    ctx.cards[vid],
                    ctx.profile,
                    runner,
                    open_versions=open_v,
                    budget=budget if not (synth_replies and vid in synth_replies) else None,
                    worker=worker,
                    max_iterations=left_iters,
                    seed=seed,
                    deadline=version_deadline,
                    raw_replies=saved_replies[done_so_far:] if saved_replies is not None else None,
                    previous_iterations=ctx.synthesis_history.get(vid),
                    rag_index=active_rag,
                    recipe_families=tuple(ctx.recipe_families.get(vid, ())),
                )
                ctx.synthesis_history.setdefault(vid, []).extend(rep.iterations)
                ctx.synth_iters_done[vid] = done_so_far + len(rep.iterations)
                for hv, (hdata, hverdict, hreason) in rep.hacked_inputs.items():
                    ctx.outcomes[hv].maybe_record_hack(
                        data=hdata,
                        verdict=hverdict,
                        reason=hreason,
                        phase="phase3_synthesis_pass2",
                        strategy="generator_synthesis",
                    )
            persist_and_build_report()

    if not verify_candidates:
        return persist_and_build_report()

    elapsed = monotonic() - started
    repeats = {}
    for pid, ctx in contexts.items():
        for vid, out in ctx.outcomes.items():
            if out._best_data is None:
                continue
            repeated = confirm_with_runner(
                runner, ctx.profile, out._best_data, vid, out.verdict,
                deadline=monotonic() + 10, max_trials=0,
            )
            repeats[f"{pid}/{vid}"] = {
                "confirmed": repeated.data is not None,
                "reason": repeated.reason,
                "candidate_seconds": out._candidate_at - started,
                "attempts": repeated.attempts,
            }
    return persist_and_build_report(benchmark={
        "search_seconds": elapsed, "limit_seconds": seconds, "repeats": repeats,
    })
