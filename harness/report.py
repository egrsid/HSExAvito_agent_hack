"""Autonomous search rounds with independent confirmation and atomic checkpoints."""

from __future__ import annotations

import json
from io import BytesIO
from hashlib import sha256
from math import isfinite
import os
from shlex import quote
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from signal import SIGINT
from typing import Any, Literal
from zipfile import ZIP_DEFLATED, ZipFile

from countertests import save_candidate
from harness.catalog import discover_catalog
from harness.confirmation import confirm_with_runner
from harness.input_gate import InputBudgetExceeded, eligible_result, validate_candidate
from harness.replay import REPLAY_FORMAT, fingerprint
from harness.run_budget import within
from harness.runner import BatchEvaluation, ProblemRunner
from harness.runner.executor import CHILD_ENV_KEYS
from harness.runner.limits import ProblemLimits
from harness.strategies.generated_profile import bootstrap_profile_with_qwen
from harness.strategies.generator_synthesis import (
    SynthesisIteration,
    run_generator_synthesis,
    synthesize_edge_cases_with_qwen,
)
from harness.strategies.isolated_worker import IsolatedWorker
from harness.strategies.mutations import apply_mutations
from harness.strategies.rag_bank import RagBank
from harness.strategies.qwen_client import QWEN_MODEL, QwenUsage, call_qwen, extract_json_content, prompt_only_usage
from harness.strategies.search_artifacts import candidate_record, task_fingerprint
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
    validate_batch_locally,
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
    replay_manifest: str | None = None
    confirmation_attempts: int = 0
    resumed: bool = False
    stop_reason: str = "No confirmed counterexample in the allotted rounds"
    counters: dict[str, int] = field(default_factory=lambda: dict(generated=0, valid=0, executed=0))
    rejected: list[dict[str, str]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    tokens: int = 0
    _best_data: bytes | None = field(default=None, repr=False)
    provenance: dict[str, Any] = field(default_factory=dict)
    search_candidate: dict[str, Any] | None = None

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
            "replay_manifest": self.replay_manifest,
            "confirmation_attempts": self.confirmation_attempts,
            "resumed": self.resumed,
            "stop_reason": self.stop_reason,
            "counters": self.counters,
            "rejected": self.rejected[-10:],
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "tokens": self.tokens,
            "search_candidate": self.search_candidate,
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
    fingerprint: str
    limits: ProblemLimits
    profile_replies: list[dict[str, Any]] = field(default_factory=list)
    seen: set[bytes] = field(default_factory=set)
    restored_profile: dict[str, Any] | None = None
    synthesis_rounds: dict[str, list[SynthesisIteration]] = field(default_factory=dict)
    task_status: str = "completed"
    seen_inputs: set[str] = field(default_factory=set)


def _git_head(repo_root: Path, timeout: float) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _export_submission_zip(
    contexts: dict[str, _TaskContext], zip_path: Path, max_bytes: int = 15 * 1024 * 1024,
) -> dict[str, Any]:
    """Publish a complete ZIP that fits the submission cap, keeping the prior file on failure."""
    entries = {
        out.version_id: Path(out.input_path)
        for ctx in contexts.values()
        for out in ctx.outcomes.values()
        if out.status == "hacked" and out.input_path and Path(out.input_path).is_file()
    }
    empty_size = 22  # EOCD record of a ZIP with no entries and no archive comment.
    if max_bytes < empty_size:
        raise ValueError("Submission ZIP cap is smaller than an empty ZIP")
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    def write_archive(destination: Path | BytesIO, versions: list[str]) -> None:
        with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=9, allowZip64=False) as archive:
            for vid in versions:
                archive.write(entries[vid], f"{vid}.in")

    with NamedTemporaryFile(dir=zip_path.parent, prefix=f".{zip_path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        selected = sorted(entries)
        write_archive(temporary, selected)
        size = temporary.stat().st_size
        if size > max_bytes:
            # Without ZIP64, archived members add independently to the empty archive size.
            selected = []
            size = empty_size
            for vid in sorted(entries):
                with BytesIO() as standalone:
                    write_archive(standalone, [vid])
                    contribution = standalone.tell() - empty_size
                if size + contribution <= max_bytes:
                    selected.append(vid)
                    size += contribution
            write_archive(temporary, selected)
            size = temporary.stat().st_size
            if size > max_bytes:
                raise ValueError("Submission ZIP exceeds the configured size cap")
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(zip_path),
        "bytes": size,
        "max_bytes": max_bytes,
        "versions": selected,
        "omitted_versions": sorted(entries.keys() - set(selected)),
    }


def _explicit_empty_array(profile: TaskProfile) -> TaskProfile:
    if profile.source != "open_final" or profile.problem_id != "1":
        return profile

    def validate(data: bytes) -> None:
        if len(data.splitlines()) != 2:
            raise ValueError("Final merge sort input requires a size line and an explicit array line")
        profile.validate(data)

    return replace(profile, validate=validate, validate_batch=lambda cases: validate_batch_locally(cases, validate=validate))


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
    profile_replies: list[dict[str, Any]] | None = None,
) -> tuple[TaskProfile, list[str]]:
    declarative = load_declarative_profile(task_dir, pid)
    if declarative is not None:
        profile, controls = declarative
        errs = self_check(profile, controls, deadline=deadline)
        if not errs:
            return _explicit_empty_array(profile), []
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

    recorded = iter((bootstrap_replies or {}).get(pid, ())) if bootstrap_replies and pid in bootstrap_replies else None
    replies: list[dict[str, Any]] = []

    def request(prompt: str, payload: dict[str, Any], until: float | None) -> dict[str, Any]:
        if recorded is not None:
            try:
                raw = next(recorded)
            except StopIteration as exc:
                raise ValueError("No more recorded bootstrap replies") from exc
        else:
            reservation = budget.reserve(estimate_tokens(prompt) + estimate_tokens(payload), 1800)
            if reservation is None:
                raise ValueError("Token budget exhausted during profile bootstrap")
            try:
                with within(until):
                    raw = call_qwen(prompt, payload, max_tokens=1800, timeout=90.0)
            except Exception:
                budget.reconcile(reservation, prompt_only_usage(reservation.estimated_input))
                raise
            budget.reconcile(reservation, QwenUsage.from_dict(raw.get("usage")))
        replies.append(raw)
        return raw

    synthesized, errs, _ = bootstrap_profile_with_qwen(
        pid,
        statement,
        ref_src,
        worker=worker,
        fallback_profile=fallback,
        deadline=deadline,
        request=request,
        reference_output=_ref_output_cb,
    )
    if profile_replies is not None and not errs:
        profile_replies[:] = replies[-1:]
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
            timeout = 90.0 if deadline is None else min(90.0, deadline - monotonic())
            raw = call_qwen(sys_prompt, user_payload, max_tokens=2048, timeout=timeout)
        except ValueError:
            budget.reconcile(res, prompt_only_usage(res.estimated_input))
            return {}
        try:
            parsed, usage = extract_json_content(raw)
        except Exception:  # noqa: BLE001
            budget.reconcile(res, QwenUsage.from_dict(raw.get("usage")))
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
    compiler: str | None = None,
    versions: list[str] | None = None,
    candidate: tuple[bytes, str] | None = None,
    allow_mle: bool = False,
    export_zip: Path | None = None,
    rag_index: Path | None = None,
) -> dict[str, Any]:
    """Run a quick local sweep, refinement, and calibrated resource checks."""
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Time budget must be finite and positive")
    started = monotonic()
    deadline = started + seconds
    problems_path = Path(problems_path).resolve()
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    catalog = discover_catalog(problems_path)
    if versions is not None:
        requested = set(versions)
        available = {vid for items in catalog.values() for vid in items}
        if not requested or requested - available:
            raise ValueError("Unknown version IDs: " + ", ".join(sorted(requested - available)))
        catalog = {pid: tuple(vid for vid in items if vid in requested) for pid, items in catalog.items()
                   if requested.intersection(items)}
    if candidate is not None and sum(map(len, catalog.values())) != 1:
        raise ValueError("Standalone confirmation requires one version")
    if candidate is not None and candidate[1] == "MLE" and not allow_mle:
        raise ValueError("MLE confirmation requires an explicit allow_mle setting")
    single_task = (problems_path / "statement.md").is_file() or any(
        (problems_path / f"{problems_path.name}-correct{sfx}").is_file() for sfx in (".py", ".cpp")
    )
    problems_dir = problems_path.parent if single_task else problems_path
    runner = ProblemRunner(problems_dir=problems_dir, cache_dir=work_dir / "cache", compiler=compiler, allow_mle=allow_mle)
    worker = IsolatedWorker()
    effective_budget = 0 if mode == "zero-llm" else token_budget
    budget = TokenBudget(total_limit=effective_budget)
    all_allowed = {vid for vids in catalog.values() for vid in vids}
    catalog_items = list(catalog.items())
    contexts: dict[str, _TaskContext] = {}
    report_path = work_dir / "report.json"
    zip_path = Path(export_zip).resolve() if export_zip is not None else work_dir / "submission_latest.zip"
    if zip_path == report_path or zip_path.is_relative_to(work_dir / "candidates"):
        raise ValueError("Submission ZIP must have a separate output path")
    rag_index = Path(rag_index).resolve() if rag_index is not None else None
    rag_bank = RagBank.load(rag_index) if rag_index is not None else None
    zip_state: tuple[str, ...] | None = None
    zip_metadata: dict[str, Any] = {}
    interrupted_by: int | None = None
    previous = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    old_root = previous.get("metadata", {}).get("problems_path")
    if previous and (not old_root or Path(old_root).resolve() != problems_path):
        raise ValueError("Work directory belongs to another problem set")
    compiler_path = shutil.which(runner.compiler.compiler) or runner.compiler.compiler
    compiler_version = "unavailable"
    if shutil.which(compiler_path):
        try:
            proc = subprocess.run([compiler_path, "--version"], capture_output=True, text=True,
                                  env={key: value for key, value in os.environ.items() if key in CHILD_ENV_KEYS},
                                  timeout=min(1.0, seconds * 0.05), check=False)
            compiler_version = next(iter(proc.stdout.splitlines()), "unavailable")
        except (OSError, subprocess.TimeoutExpired):
            pass
    environment = {"platform": sys.platform, "python": sys.version.split()[0],
                   "compiler": compiler_path, "compiler_version": compiler_version, "allow_mle": allow_mle}
    if "environment" in previous.get("metadata", {}) and previous["metadata"]["environment"] != environment:
        raise ValueError("Work directory belongs to another runner environment")
    commit = _git_head(Path(__file__).resolve().parents[1], min(1, seconds * 0.05))

    def replay_command(manifest: Path) -> str:
        if os.name == "nt":
            path = manifest.as_posix().replace("'", "''")
            return f"python -B run_agent.py --replay '{path}'"
        return f"python3 -B run_agent.py --replay {quote(str(manifest))}"

    def reject(out: VersionOutcome, phase: str, reason: str) -> None:
        out.rejected[:] = [*out.rejected[-9:], {"phase": phase, "reason": reason}]
        out.stop_reason = reason

    def confirm_and_store(ctx: _TaskContext, vid: str, data: bytes, verdict: str, reason: str,
                          phase: str, strategy: str, until: float) -> None:
        out = ctx.outcomes[vid]
        if out.status == "hacked":
            return
        began = monotonic()
        last: BatchEvaluation | None = None

        def observe(result: BatchEvaluation) -> None:
            nonlocal last
            last = result
            ctx.observations.append({"phase": "confirmation", "expected": verdict, **result.to_dict()})

        with within(until):
            confirmed = confirm_with_runner(runner, ctx.profile, data, vid, verdict, deadline=until,
                                            max_trials=4, observe=observe)
        out.confirmation_attempts += confirmed.attempts
        out.elapsed_seconds += monotonic() - began
        if confirmed.data is None:
            reject(out, phase, confirmed.reason)
            if last is not None:
                failed = last.reference if last.reference.verdict != "OK" else next(iter(last.versions), None)
                if failed and failed.verdict in {"COMPILE_ERROR", "LAUNCH_ERROR", "ENVIRONMENT_ERROR", "SKIPPED_BUDGET"}:
                    out.verdict = failed.verdict
                    out.status = "budget_exhausted" if failed.verdict == "SKIPPED_BUDGET" else "environment_error"
            return
        evidence = f"{reason}. {confirmed.reason}"
        saved = save_candidate(work_dir, vid, confirmed.data, verdict, evidence, allowed_versions=all_allowed)
        manifest = saved.with_suffix(".json")
        _atomic_write_json(manifest, {
            "format": REPLAY_FORMAT, "problem": ctx.pid, "version": vid, "verdict": verdict,
            "sha256": sha256(confirmed.data).hexdigest(),
            "fingerprint": ctx.fingerprint, "problems_dir": str(problems_dir), "cache": str(runner.cache_dir),
            "compiler": compiler_path, "profile_source": ctx.profile.source, "answer_kind": ctx.profile.answer_kind,
            "allow_mle": allow_mle,
            "input_trust": ctx.profile.input_trust, "requires_checker": ctx.profile.requires_checker,
            "limitations": list(ctx.profile.limitations),
            "profile_replies": ctx.profile_replies, "phase": phase, "strategy": strategy, "evidence": evidence,
            "confirmation_attempts": confirmed.attempts, "environment": environment,
        })
        out.maybe_record_hack(data=confirmed.data, verdict=verdict, reason=evidence, phase=phase, strategy=strategy)
        out.input_path = str(saved)
        out.replay_manifest = str(manifest)
        out.repro_command = replay_command(manifest)
        provenance = out.provenance
        out.search_candidate = candidate_record(
            ctx.fingerprint, vid, confirmed.data, saved,
            family=provenance.get("family", strategy or "local"), seed=provenance.get("seed", seed),
            hypothesis=provenance.get("hypothesis") or evidence, verdict=verdict,
        )
        if provenance.get("parameters"):
            out.search_candidate["parameters"] = provenance["parameters"]
        out.stop_reason = "Repeated locally with the recorded profile"
        persist_and_build_report()

    def apply_evaluation(
        ctx: _TaskContext, ev: BatchEvaluation, data: bytes, *, phase: str, strategy: str, until: float,
    ) -> None:
        if ev.reference.verdict != "OK":
            ctx.observations.append(
                {"input": ev.input_name, "reference": ev.reference.verdict, "reason": ev.reference.reason}
            )
            return
        checked = {v.version_id for v in ev.versions}
        open_ids = {vid for vid, outcome in ctx.outcomes.items() if outcome.status != "hacked"}
        if checked == open_ids and all(v.verdict == "OK" or v.is_hack for v in ev.versions):
            ctx.seen_inputs.add(sha256(data).hexdigest())
        for v in ev.versions:
            out = ctx.outcomes[v.version_id]
            if v.verdict not in {"SKIPPED_BUDGET", "COMPILE_ERROR", "LAUNCH_ERROR"}:
                out.counters["executed"] += 1
            ctx.cpu_samples[v.version_id].append((len(data), ev.reference.cpu_time_s, v.cpu_time_s))
            if v.verdict == "TLE_UNCONFIRMED" or (v.verdict == "TLE" and not v.is_hack):
                if out.status in {"open", "matched"}:
                    out.status = "tle_unconfirmed"
                    out.verdict = v.verdict
                    out.evidence = v.reason
                    out.input_bytes = len(data)
                    reject(out, phase, v.reason)
            elif v.is_hack:
                if v.verdict == "WA" and ctx.profile.requires_checker and not v.is_tier1_objective:
                    if out.status == "open":
                        out.status = "requires_checker"
                        out.verdict = "NEEDS_REVIEW"
                        out.evidence = "Multiple valid answers possible without verified witness checker"
                    continue
                confirm_and_store(ctx, v.version_id, data, v.verdict, v.reason, phase, strategy, until)
            elif v.verdict == "OK" and out.status == "open":
                out.status = "matched"
            elif v.verdict not in {"OK", "WA"}:
                reject(out, phase, f"{v.verdict}: {v.reason}")

    def persist_and_build_report() -> dict[str, Any]:
        nonlocal zip_state, zip_metadata
        confirmed_paths = tuple(sorted(
            out.input_path for ctx in contexts.values() for out in ctx.outcomes.values()
            if out.status == "hacked" and out.input_path and Path(out.input_path).is_file()
        ))
        if zip_state != confirmed_paths or not zip_path.is_file():
            zip_metadata = _export_submission_zip(contexts, zip_path)
            zip_state = confirmed_paths
        task_reports: dict[str, Any] = {}
        phase_counts: dict[str, int] = {}
        verdict_counts: dict[str, int] = {}

        for pid, ctx in contexts.items():
            cpu_limit = ctx.limits.cpu_seconds
            for vid, out in ctx.outcomes.items():
                slope = cpu_growth(ctx.cpu_samples[vid], cpu_limit=cpu_limit)
                out.max_cpu_ratio = max(out.max_cpu_ratio, slope.max_ratio)
                out.max_cand_cpu = max(out.max_cand_cpu, slope.max_cand_cpu)
                if out.status == "hacked":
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

            profile_metadata = {
                "profile_source": ctx.profile.source, "answer_kind": ctx.profile.answer_kind,
                "input_trust": ctx.profile.input_trust, "requires_checker": ctx.profile.requires_checker,
                "limitations": list(ctx.profile.limitations),
            }
            if ctx.restored_profile and all(out.resumed for out in ctx.outcomes.values()):
                profile_metadata.update(ctx.restored_profile)
            task_reports[pid] = {
                "status": status,
                **profile_metadata,
                "self_check_errors": ctx.self_check_errors,
                "task_fingerprint": ctx.fingerprint,
                "observations": ctx.observations[-25:],
                "synthesis_rounds": {
                    vid: [iteration.to_dict() for iteration in iterations]
                    for vid, iterations in ctx.synthesis_rounds.items()
                },
                "fingerprint": ctx.fingerprint,
                "limits": {"cpu_seconds": cpu_limit, "memory_mib": ctx.limits.memory_mib},
                "versions": {vid: out.to_dict() for vid, out in ctx.outcomes.items()},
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
                "commit": commit,
                "model": QWEN_MODEL,
                "mode": mode,
                "seed": seed,
                "problems_path": str(problems_path),
                "elapsed_seconds": round(monotonic() - started, 3),
                "environment": environment,
                "interrupted_by": interrupted_by,
                "rag_index": str(rag_index) if rag_index is not None else None,
            },
            "summary": {
                "submission_zip": zip_metadata,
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
        _atomic_write_json(report_path, report)
        return report

    def open_versions(ctx: _TaskContext) -> list[str]:
        return [vid for vid, out in ctx.outcomes.items() if out.status != "hacked"]

    def restore(ctx: _TaskContext, *, after_interrupt: bool = False) -> None:
        old_task = previous.get("tasks", {}).get(ctx.pid, {})
        if old_task.get("fingerprint") not in {None, ctx.fingerprint}:
            raise ValueError(f"Task {ctx.pid} changed. Select a new work directory")
        old_versions = old_task.get("versions", {})
        # A replay manifest is written before the checkpoint. Recover it if interrupted in between.
        for vid, out in ctx.outcomes.items():
            old = old_versions.get(vid, {}) if old_task.get("fingerprint") == ctx.fingerprint else {}
            old_path = old.get("replay_manifest")
            if after_interrupt:
                if out.status == "hacked" and out.input_path:
                    continue
            else:
                out.counters.update(old.get("counters", {}))
                out.rejected.extend(old.get("rejected", []))
                out.elapsed_seconds = old.get("elapsed_seconds", 0.0)
                out.tokens = old.get("tokens", 0)
                out.max_cpu_ratio = old.get("max_cpu_ratio", 0.0)
                out.max_cand_cpu = old.get("max_cand_cpu", 0.0)
            cached = [Path(old_path)] if old_path else []
            cached.extend(sorted((work_dir / "candidates").glob(f"*/{vid}.json")))
            for manifest in dict.fromkeys(cached):
                if not manifest.resolve().is_relative_to(work_dir / "candidates"):
                    continue
                try:
                    record = json.loads(manifest.read_text(encoding="utf-8"))
                    saved = manifest.with_suffix(".in")
                    data = saved.read_bytes()
                except (OSError, ValueError):
                    continue
                if (
                    record.get("format") != REPLAY_FORMAT or record.get("version") != vid or record.get("problem") != ctx.pid
                    or record.get("fingerprint") != ctx.fingerprint
                    or record.get("environment") != environment
                    or record.get("problems_dir") != str(problems_dir)
                    or record.get("sha256") != sha256(data).hexdigest()
                    or record.get("verdict") not in {"WA", "RE", "TLE", *(["MLE"] if allow_mle else [])}
                ):
                    continue
                out.maybe_record_hack(data=data, verdict=record["verdict"], reason=record["evidence"],
                                      phase=record["phase"], strategy=record["strategy"])
                out.replay_manifest, out.input_path = str(manifest), str(saved)
                out.repro_command = replay_command(manifest)
                out.confirmation_attempts = record.get("confirmation_attempts", 0)
                out.resumed = True
                out.stop_reason = "Restored a confirmed candidate with matching sources and input hash"
                fields = ("profile_source", "answer_kind", "input_trust", "requires_checker", "limitations")
                ctx.restored_profile = {key: record[key] for key in fields if key in record}
                if record["profile_replies"] and not ctx.profile_replies:
                    ctx.profile_replies.extend(record["profile_replies"])
                break

    def note(ctx: _TaskContext, versions: list[str], data: bytes, phase: str, reason: str) -> None:
        ctx.observations.append({"phase": phase, "bytes": len(data), "reason": reason})
        for version in versions:
            reject(ctx.outcomes[version], phase, reason)

    def evaluate_case(ctx: _TaskContext, data: bytes, phase: str, strategy: str, cutoff: float, until: float,
                      *, prevalidated: bool = False, count: bool = True,
                      resource_probe: bool = False) -> BatchEvaluation | None:
        versions = open_versions(ctx)
        if not versions or monotonic() >= cutoff:
            return
        key = sha256(data).digest()
        if key in ctx.seen:
            return
        began = monotonic()
        if count:
            for vid in versions:
                ctx.outcomes[vid].counters["generated"] += 1
        if not prevalidated:
            try:
                with within(cutoff):
                    validate_candidate(data, validate=ctx.profile.validate, max_input_bytes=ctx.profile.max_input_bytes)
            except (OSError, RuntimeError, ValueError) as exc:
                note(ctx, versions, data, phase, str(exc) or type(exc).__name__)
                return
        if count:
            for vid in versions:
                ctx.outcomes[vid].counters["valid"] += 1
        with within(cutoff):
            result = runner.evaluate_input(ctx.pid, data, input_name=strategy, versions=versions,
                                           checker=ctx.profile.checker, deadline=cutoff, calibrate_tle=not resource_probe)
        wall = {version.version_id: version.wall_time_s for version in result.versions}
        shared = max(0.0, monotonic() - began - sum(wall.values()))
        for vid in versions:
            ctx.outcomes[vid].elapsed_seconds += shared + wall.get(vid, 0.0)
        if phase == "phase4_resources":
            ctx.observations.append({
                "phase": phase, "workload": strategy, "bytes": len(data),
                "reference": result.reference.to_dict(),
                "versions": [version.to_dict() for version in result.versions],
            })
        if result.reference.verdict != "OK":
            note(ctx, versions, data, phase, f"Reference {result.reference.verdict}: {result.reference.reason}")
        apply_evaluation(ctx, result, data, phase=phase, strategy=strategy, until=until)
        if (result.reference.verdict == "OK" and len(result.versions) == len(versions)
                and all(ver.verdict in {"OK", "COMPILE_ERROR"} or ctx.outcomes[ver.version_id].status == "hacked"
                        for ver in result.versions)):
            ctx.seen.add(key)
        return result

    def local_round(ctx: _TaskContext, until: float, *, quick: bool) -> None:
        if mode == "baseline-raw" or not open_versions(ctx):
            return
        now = monotonic()
        probe_until = now + max(0, until - now) * 0.78
        for data, _ in extract_samples(ctx.statement):
            if monotonic() >= probe_until:
                break
            evaluate_case(ctx, data, "phase2_samples", "statement_sample", probe_until, until)
            if not quick and ctx.profile.source == "contest":
                for mut in apply_mutations(ctx.pid, data.decode("utf-8", errors="replace")):
                    evaluate_case(ctx, mut.input_text.encode(), "phase2_mutations", mut.name, probe_until, until)
        if ctx.profile.input_trust == "uncertain" or not open_versions(ctx) or monotonic() >= probe_until:
            return

        def note_validation(data: bytes, error: str | None) -> None:
            for vid in open_versions(ctx):
                out = ctx.outcomes[vid]
                out.counters["generated"] += 1
                if error is None:
                    out.counters["valid"] += 1
                else:
                    reject(out, "phase2_fuzzer", error)

        def validate(data: bytes) -> None:
            if monotonic() >= probe_until:
                raise InputBudgetExceeded("Local phase deadline reached")
            try:
                with within(probe_until):
                    ctx.profile.validate(data)
            except (OSError, RuntimeError, ValueError) as exc:
                note_validation(data, str(exc) or type(exc).__name__)
                raise ValueError(str(exc)) from exc
            note_validation(data, None)

        def validate_batch(cases: list[bytes]) -> list[str | None]:
            if monotonic() >= probe_until:
                return ["Local phase deadline reached"] * len(cases)
            with within(probe_until):
                try:
                    errors = ctx.profile.validate_batch(cases)
                except (RuntimeError, OSError, ValueError) as exc:
                    errors = [str(exc) or type(exc).__name__] * len(cases)
            for data, error in zip(cases, errors):
                note_validation(data, error)
            return errors

        cases = generate_universal_cases(
            ctx.statement, list(ctx.cards.values()), validate,
            max_input_bytes=min(ctx.profile.max_input_bytes, 4096),
            max_cases=min(max_fuzzer_cases, 8) if quick else max_fuzzer_cases,
            validate_batch_fn=validate_batch if ctx.profile.validate_batch else None,
            schema=ctx.profile.schema, seed=seed, deadline=probe_until,
        )
        for data in cases:
            if monotonic() >= probe_until or not open_versions(ctx):
                break
            evaluate_case(ctx, data, "phase2_fuzzer", "universal_fuzzer", probe_until, until, prevalidated=True, count=False)

    resource_signals = {
        "QUADRATIC_ALLOCATION", "HIGHER_LOOP_DEPTH", "PYTHON_SLOW_IO", "UNVISITED_GRAPH_TRAVERSAL",
        "QUADRATIC_INSORT_OR_INSERT", "LARGE_2D_ALLOC_MLE", "RECURSION_DEPTH_RISK",
    }
    model_visits: dict[str, int] = {}

    def priority(ctx: _TaskContext, vid: str) -> tuple[int, int, int, str]:
        signals = ctx.cards[vid].signals
        logical = [sig for sig in signals if sig.code not in resource_signals | {"SUSPECT_CONSTANTS", "BUFFER_BOUND"}]
        resource = any(sig.code in resource_signals for sig in signals)
        group = 0 if logical else 1 if resource else 2
        strong = sum(sig.severity == "high" for sig in logical)
        return model_visits.get(vid, 0), group, -strong, vid

    def model_round(ctx: _TaskContext, until: float) -> bool:
        if ctx.profile.input_trust == "uncertain":
            return False
        made_progress = False
        pending = sorted(open_versions(ctx), key=lambda vid: priority(ctx, vid))
        for index, vid in enumerate(pending):
            now = monotonic()
            if now >= until or ctx.outcomes[vid].status == "hacked":
                continue
            history = ctx.synthesis_rounds.get(vid, [])
            raw_reply = (raw_replies or {}).get(vid)
            saved_replies = (synth_replies or {}).get(vid) if mode == "full" else None
            if saved_replies is not None and len(history) >= len(saved_replies):
                continue
            if mode == "baseline-raw" and model_visits.get(vid):
                continue
            recorded = saved_replies is not None or (mode == "baseline-raw" and raw_reply is not None)
            rem = until - now
            if not recorded and (rem < 15.0 or not budget.can_afford(1, 1)):
                continue
            min_slice = 45.0 if not recorded else 0.0
            slice_end = min(until, now + max(rem / (len(pending) - index), min_slice))
            probe_end = min(slice_end, now + max((slice_end - now) * 0.85, min_slice))
            versions = open_versions(ctx)
            out = ctx.outcomes[vid]
            calls_before = budget.calls
            tokens_before = budget.committed_input + budget.committed_output
            phase = "phase3_raw_baseline" if mode == "baseline-raw" else "phase3_synthesis"
            attempted = False
            with within(probe_end):
                if mode == "baseline-raw":
                    found = _run_raw_baseline(
                        ctx.pid, vid, ctx.statement, ctx.ref_src, ctx.var_sources[vid], ctx.profile, runner,
                        versions, budget, deadline=probe_end, raw_reply=raw_reply,
                    )
                    attempted = recorded or budget.calls > calls_before
                else:
                    rep = run_generator_synthesis(
                        ctx.pid, vid, ctx.statement, ctx.ref_src, ctx.var_sources[vid], ctx.cards[vid], ctx.profile,
                        runner, open_versions=versions, budget=None if recorded else budget,
                        worker=worker, max_iterations=max_synth_iters if recorded else min(
                            max_synth_iters, max(1, int((probe_end - now) // 45.0)),
                        ),
                        seed=seed, deadline=probe_end, previous_iterations=history,
                        raw_replies=saved_replies[len(history):] if saved_replies is not None else None,
                        seen_inputs=ctx.seen_inputs, rag_index_path=rag_index, rag_bank=rag_bank,
                    )
                    found = rep.hacked_inputs
                    attempted = budget.calls > calls_before or (recorded and bool(rep.iterations))
                    for hv in found:
                        ctx.outcomes[hv].provenance = rep.provenance.get(hv, {})
                    for iteration in rep.iterations:
                        if iteration.error:
                            reject(out, phase, iteration.error)
                        if iteration.error != "token budget exhausted":
                            ctx.synthesis_rounds.setdefault(vid, []).append(iteration)
                        for observer in versions:
                            counters = ctx.outcomes[observer].counters
                            counters["generated"] += iteration.generated_count
                            counters["valid"] += iteration.valid_count
                            counters["executed"] += iteration.executed.get(observer, 0)
            if attempted:
                model_visits[vid] = model_visits.get(vid, 0) + 1
                made_progress = True
            out.elapsed_seconds += monotonic() - now
            out.tokens += budget.committed_input + budget.committed_output - tokens_before
            for hv, (hdata, verdict, reason) in found.items():
                confirm_and_store(ctx, hv, hdata, verdict, reason, phase, "generator_synthesis", slice_end)
            persist_and_build_report()
        return made_progress

    # Load an entry for every version before the first checkpoint. The first sweep is always local.
    for pid, version_ids in catalog_items:
        directory = problems_dir / pid
        reference, variants = runner.discover_solutions(pid)
        ref_src = reference.source_path.read_text(encoding="utf-8-sig")
        statement_path = directory / "statement.md"
        statement = statement_path.read_text(encoding="utf-8-sig") if statement_path.is_file() else ""
        sources = {v.version_id: v.source_path.read_text(encoding="utf-8-sig") for v in variants}
        cards = {v.version_id: analyze_variant(ref_src, sources[v.version_id], v.language, statement) for v in variants}
        outcomes = {vid: VersionOutcome(vid, suspect_signals=[sig.code for sig in cards[vid].signals]) for vid in version_ids}
        profile, _ = build_fallback_profile(directory, pid, problems_root=problems_dir)
        ctx = _TaskContext(pid, directory, version_ids, ref_src, statement, sources, cards, profile, [],
                           outcomes, {vid: [] for vid in version_ids}, [],
                           fingerprint(directory, [reference.source_path, *(v.source_path for v in variants)]),
                           runner.get_limits(pid))
        contexts[pid] = ctx
        if candidate is None:
            restore(ctx)

    try:
        persist_and_build_report()
        if candidate is not None:
            ctx, = contexts.values()
            vid, = ctx.version_ids
            with within(deadline):
                ctx.profile, ctx.self_check_errors = _resolve_profile(
                    ctx.pid, ctx.task_dir, problems_dir, ctx.ref_src, ctx.statement, runner,
                    mode="zero-llm", budget=budget, worker=worker, deadline=deadline, bootstrap_replies=None,
                )
                confirm_and_store(ctx, vid, candidate[0], candidate[1], "Imported candidate",
                                  "confirmation", "provided_input", deadline)
            return persist_and_build_report()
        quick_end = started + seconds * 0.55
        queue = list(contexts.values())
        for index, ctx in enumerate(queue):
            now = monotonic()
            until = now + max(0, quick_end - now) / (len(queue) - index)
            if open_versions(ctx) and now < until:
                with within(until):
                    ctx.profile, ctx.self_check_errors = _resolve_profile(
                        ctx.pid, ctx.task_dir, problems_dir, ctx.ref_src, ctx.statement, runner,
                        mode="zero-llm", budget=budget, worker=worker, deadline=until, bootstrap_replies=None,
                    )
                    local_round(ctx, until, quick=True)
            persist_and_build_report()

        # Refinement may use Qwen after all problems have had an opportunity to run.
        reserve_resources = (sys.platform.startswith("linux") and seconds >= 20
                             and any(ctx.profile.source == "open_final" and open_versions(ctx) for ctx in queue))
        refinement_end = deadline - seconds * 0.32 if reserve_resources else deadline
        pending_tasks = [ctx for ctx in queue if open_versions(ctx)]
        for index, ctx in enumerate(pending_tasks):
            now = monotonic()
            until = now + max(0, refinement_end - now) / (len(pending_tasks) - index)
            if now >= until:
                break
            if (mode == "full" or ctx.profile_replies) and ctx.profile.input_trust == "uncertain":
                boot_end = min(until, now + max((until - now) * 0.55, 45.0))
                replay_profile = {ctx.pid: ctx.profile_replies[:]} if ctx.profile_replies else bootstrap_replies
                with within(boot_end):
                    ctx.profile, ctx.self_check_errors = _resolve_profile(
                        ctx.pid, ctx.task_dir, problems_dir, ctx.ref_src, ctx.statement, runner,
                        mode="full", budget=budget, worker=worker, deadline=boot_end, bootstrap_replies=replay_profile,
                        profile_replies=ctx.profile_replies,
                    )
                ctx.seen.clear()
            if mode != "baseline-raw":
                rem_local = max(0.0, until - monotonic())
                local_end = until if mode == "zero-llm" else min(until, monotonic() + min(15.0, rem_local * 0.30))
                local_round(ctx, local_end, quick=False)
            edge_reply = (edge_case_replies or {}).get(ctx.pid)
            if (mode == "full" and ctx.profile.input_trust != "uncertain" and open_versions(ctx)
                    and (edge_reply is not None or (ctx.profile.source not in {"contest", "open_final"}
                                                   and until - monotonic() >= 45.0 and budget.can_afford(1, 1)))):
                now = monotonic()
                edge_window = (until - now) * 0.25
                if edge_reply is None:
                    edge_window = max(35.0, edge_window)
                edge_end = min(until, now + edge_window)
                with within(edge_end):
                    edges, _ = synthesize_edge_cases_with_qwen(
                        ctx.pid, ctx.statement, ctx.ref_src, ctx.profile,
                        budget=budget if edge_reply is None else None, worker=worker, seed=seed,
                        deadline=edge_end, raw_reply=edge_reply,
                    )
                for data in edges:
                    evaluate_case(ctx, data, "phase2_edge_cases", "qwen_edge_sniper", edge_end, until,
                                  prevalidated=True)
                persist_and_build_report()
            if mode in {"full", "baseline-raw"} and max_synth_iters:
                model_round(ctx, until)
            persist_and_build_report()

        if mode == "full" and max_synth_iters:
            while refinement_end - monotonic() >= 45.0:
                remaining = [ctx for ctx in queue if open_versions(ctx) and ctx.profile.input_trust != "uncertain"]
                progressed = False
                for index, ctx in enumerate(remaining):
                    now = monotonic()
                    if refinement_end - now < 45.0:
                        break
                    share = (refinement_end - now) / (len(remaining) - index)
                    until = min(refinement_end, now + max(45.0, share))
                    if model_round(ctx, until):
                        progressed = True
                if not progressed:
                    break

        if reserve_resources:
            from harness.strategies.resource_cases import resource_cases

            probe_until = monotonic() + max(0.0, deadline - monotonic()) * 0.40
            proposals = {}
            remaining_tasks = [ctx for ctx in queue if ctx.profile.source == "open_final" and open_versions(ctx)]
            for index, ctx in enumerate(remaining_tasks):
                now = monotonic()
                until = now + max(0, probe_until - now) / (len(remaining_tasks) - index)
                if now >= until:
                    break
                for family, size, data in resource_cases(ctx.pid, seed):
                    if not open_versions(ctx) or monotonic() >= until:
                        break
                    label = f"{family}:{size}"
                    result = evaluate_case(ctx, data, "phase4_resources", label, until, until, resource_probe=True)
                    if result is not None and result.reference.verdict == "OK":
                        for version in result.versions:
                            if version.verdict != "TLE" or not eligible_result(
                                "TLE", reference_cpu=result.reference.cpu_time_s, candidate_cpu=version.cpu_time_s,
                                cpu_limit=result.cpu_limit_s, wall_timeout_seconds=None,
                            ):
                                continue
                            margin = version.cpu_time_s / result.cpu_limit_s
                            old = proposals.get(version.version_id)
                            if old is None or (margin, -len(data)) > (old[0], -len(old[2])):
                                proposals[version.version_id] = (margin, ctx, data, label, version.reason, result.cpu_limit_s)
                    persist_and_build_report()

            # A performs three calibrated pairs on one selected version. Give the whole
            # operation a suitable window instead of sharing the small probe slices.
            for vid, (_, ctx, data, label, reason, cpu_limit) in sorted(
                proposals.items(), key=lambda item: (-item[1][0], item[0]),
            ):
                now = monotonic()
                minimum = cpu_limit * 6.5 + 0.75
                if deadline - now < minimum:
                    reject(ctx.outcomes[vid], "phase4_calibration", "Resource probe exceeded CPU limit; insufficient time for three pairs")
                    continue
                until = min(deadline, now + max(10.0, cpu_limit * 12.0))
                confirm_and_store(ctx, vid, data, "TLE", reason, "phase4_calibration", label, until)
                persist_and_build_report()

        for ctx in queue:
            for vid in open_versions(ctx):
                out = ctx.outcomes[vid]
                if ctx.profile.input_trust == "uncertain" and out.stop_reason.startswith("No confirmed"):
                    out.stop_reason = "Input profile is uncertain: " + "; ".join(ctx.self_check_errors or ctx.profile.limitations)
                elif monotonic() >= deadline and out.stop_reason.startswith("No confirmed"):
                    out.stop_reason = "Run deadline reached before confirmation"
        return persist_and_build_report()
    except KeyboardInterrupt as exc:
        signum = exc.args[0] if exc.args and isinstance(exc.args[0], int) else None
        interrupted_by = signum if signum is not None else int(SIGINT)
        if candidate is None:
            for ctx in contexts.values():
                restore(ctx, after_interrupt=True)
        report = persist_and_build_report()
        if signum is None:
            raise
        return report
