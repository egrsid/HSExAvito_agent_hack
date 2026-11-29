"""High-level local runner for evaluating reference + candidate versions on inputs."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any

from harness.checkers import CUSTOM_CHECKERS, CheckerFn, CheckResult, get_checker
from harness.input_gate import (
    CONTEST_PROBLEM_IDS,
    MAX_INPUT_BYTES,
    InputBudgetExceeded,
    eligible_result,
    validate_candidate,
    validate_contest_candidate,
)
from harness.runner.compiler import CompileResult, CppCompiler
from harness.runner.executor import RunResult, build_command, execute_command
from harness.runner.limits import ProblemLimits, parse_problem_limits

SUPPORTED_SUFFIXES = (".py", ".cpp")
REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEST_PROBLEMS_DIR = REPO_ROOT / "problems"


@dataclass(frozen=True)
class SolutionSpec:
    problem_id: str
    version_id: str  # e.g. "4-correct", "4-1"
    label: str  # e.g. "correct", "1"
    source_path: Path
    language: str  # "py" or "cpp"


@dataclass(frozen=True)
class VersionEvaluation:
    version_id: str
    label: str
    language: str
    verdict: str
    cpu_time_s: float
    wall_time_s: float
    returncode: int | None
    reason: str
    stdout_preview: str = ""
    stderr_preview: str = ""
    is_hack: bool = False
    is_tier1_objective: bool = False
    peak_rss_bytes: int | None = None
    resource_repeats: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "label": self.label,
            "language": self.language,
            "verdict": self.verdict,
            "is_hack": self.is_hack,
            "is_tier1_objective": self.is_tier1_objective,
            "peak_rss_bytes": self.peak_rss_bytes,
            "resource_repeats": list(self.resource_repeats),
            "cpu_time_s": round(self.cpu_time_s, 6),
            "wall_time_s": round(self.wall_time_s, 6),
            "returncode": self.returncode,
            "reason": self.reason,
            "stdout_preview": self.stdout_preview,
            "stderr_preview": self.stderr_preview,
        }


@dataclass(frozen=True)
class BatchEvaluation:
    problem_id: str
    input_name: str
    input_bytes: int
    cpu_limit_s: float
    reference: VersionEvaluation
    versions: list[VersionEvaluation] = field(default_factory=list)
    memory_limit_mib: int | None = None

    @property
    def hacked_versions(self) -> list[str]:
        if self.reference.verdict != "OK":
            return []
        return [v.version_id for v in self.versions if v.is_hack]

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "input_name": self.input_name,
            "input_bytes": self.input_bytes,
            "cpu_limit_s": self.cpu_limit_s,
            "memory_limit_mib": self.memory_limit_mib,
            "hacked_versions": self.hacked_versions,
            "reference": self.reference.to_dict(),
            "versions": [v.to_dict() for v in self.versions],
        }


def _preview(text: str, limit: int = 160) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "...[truncated]"


def _version_evaluation(
    spec: SolutionSpec, run: RunResult, *, verdict: str | None = None,
    reason: str | None = None, is_hack: bool = False, is_tier1_objective: bool = False,
    resource_repeats: tuple[dict[str, Any], ...] = (),
) -> VersionEvaluation:
    return VersionEvaluation(
        version_id=spec.version_id,
        label=spec.label,
        language=spec.language,
        verdict=verdict if verdict is not None else run.status,
        cpu_time_s=run.cpu_time_s,
        wall_time_s=run.wall_time_s,
        returncode=run.returncode,
        reason=reason if reason is not None else (run.error_message or "Completed"),
        stdout_preview=_preview(run.stdout),
        stderr_preview=_preview(run.stderr),
        is_hack=is_hack,
        is_tier1_objective=is_tier1_objective,
        peak_rss_bytes=run.peak_rss_bytes,
        resource_repeats=resource_repeats,
    )


def _resource_measurement(run: RunResult) -> dict[str, Any]:
    return {
        "status": run.status,
        "cpu_time_s": run.cpu_time_s,
        "wall_time_s": run.wall_time_s,
        "peak_rss_bytes": run.peak_rss_bytes,
        "wall_timeout_seconds": run.wall_timeout_seconds,
        "reason": run.error_message,
    }


def _calibrate_resource(
    reference_runs: list[RunResult], candidate_runs: list[RunResult],
    cpu_limit: float, memory_limit_mib: int,
) -> tuple[str, str, bool]:
    if any(run.status == "SKIPPED_BUDGET" for run in reference_runs + candidate_runs):
        return "SKIPPED_BUDGET", "Overall budget expired during resource calibration", False
    if any(run.status != "OK" or run.stdout != reference_runs[0].stdout for run in reference_runs):
        return "REFERENCE_ERROR", "Reference failed or returned inconsistent output during calibration", False
    for run in candidate_runs:
        if run.status not in {"OK", "RE", "TLE", "MLE"}:
            return run.status, run.error_message, False
    if candidate_runs[0].status == "MLE":
        memory_margin = memory_limit_mib * 1024 * 1024 // 2
        reference_ok = all(
            run.peak_rss_bytes is not None and 0 < run.peak_rss_bytes <= memory_margin
            for run in reference_runs
        )
        if reference_ok and all(run.status == "MLE" for run in candidate_runs):
            return "MLE", "Allocation failed in three runs with reference RSS below half the limit", False
        return "MLE_UNCONFIRMED", "Repeated allocation failure or reference RSS margin was missing", False
    if any(run.status == "MLE" for run in candidate_runs):
        return "TLE_UNCONFIRMED", "Resource verdict changed to MLE during TLE calibration", False
    confirmed = all(
        candidate.status == "TLE" and eligible_result(
            candidate.status, reference_cpu=reference.cpu_time_s,
            candidate_cpu=candidate.cpu_time_s, cpu_limit=cpu_limit,
            wall_timeout_seconds=candidate.wall_timeout_seconds,
        )
        for reference, candidate in zip(reference_runs, candidate_runs)
    )
    if not confirmed:
        return "TLE_UNCONFIRMED", "Three resource measurements did not consistently meet the TLE margin", False
    times = ", ".join(f"{run.cpu_time_s:.4f}s" for run in candidate_runs)
    return "TLE", f"Three calibrated TLE runs (candidate CPU: {times})", True


class ProblemRunner:
    """Discovers, compiles (once), executes, and checks reference + candidate versions."""

    def __init__(
        self,
        problems_dir: Path | str | None = None,
        cache_dir: Path | str | None = None,
        compiler: str | None = None,
    ) -> None:
        self.problems_dir = Path(problems_dir) if problems_dir else CONTEST_PROBLEMS_DIR
        self.cache_dir = Path(cache_dir) if cache_dir else REPO_ROOT / ".runner_cache"
        self.compiler = CppCompiler(cache_dir=self.cache_dir, compiler=compiler)

    def problem_dir(self, problem_id: str | int) -> Path:
        return self.problems_dir / str(problem_id).strip()

    def get_limits(self, problem_id: str | int) -> ProblemLimits:
        return parse_problem_limits(
            self.problem_dir(problem_id),
            contest=self.problems_dir.resolve() == CONTEST_PROBLEMS_DIR.resolve(),
        )

    def discover_solutions(
        self, problem_id: str | int
    ) -> tuple[SolutionSpec, list[SolutionSpec]]:
        pid = str(problem_id).strip()
        pdir = self.problem_dir(pid)
        if not pdir.is_dir():
            raise FileNotFoundError(f"Problem directory not found: {pdir}")

        reference: SolutionSpec | None = None
        candidates: list[tuple[int, int, str, SolutionSpec]] = []

        version_re = re.compile(rf"^{re.escape(pid)}-(?!correct$)(.+)$")

        for path in sorted(pdir.iterdir()):
            if not path.is_file() or path.suffix not in SUPPORTED_SUFFIXES:
                continue
            stem = path.stem
            lang = path.suffix.lstrip(".")
            if stem == f"{pid}-correct":
                reference = SolutionSpec(
                    problem_id=pid,
                    version_id=stem,
                    label="correct",
                    source_path=path,
                    language=lang,
                )
            else:
                m = version_re.match(stem)
                if m:
                    raw_label = m.group(1)
                    is_num = raw_label.isdigit()
                    candidates.append(
                        (
                            0 if is_num else 1,
                            int(raw_label) if is_num else 0,
                            stem,
                            SolutionSpec(
                                problem_id=pid,
                                version_id=stem,
                                label=str(int(raw_label)) if is_num else raw_label,
                                source_path=path,
                                language=lang,
                            ),
                        )
                    )

        if reference is None:
            raise FileNotFoundError(
                f"Reference solution '{pid}-correct.py/.cpp' not found in {pdir}"
            )

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return reference, [spec for _, _, _, spec in candidates]

    def _prepare_command(
        self, spec: SolutionSpec, deadline: float | None
    ) -> tuple[list[str] | None, CompileResult | None]:
        if spec.language == "py":
            return build_command(spec.source_path), None
        comp = self.compiler.compile(spec.source_path, deadline=deadline)
        if not comp.ok or comp.binary_path is None:
            return None, comp
        return build_command(spec.source_path, comp.binary_path), comp

    def compile_problem(self, problem_id: str | int) -> dict[str, CompileResult]:
        """Pre-compile all C++ solutions in a problem directory."""
        ref, versions = self.discover_solutions(problem_id)
        results: dict[str, CompileResult] = {}
        for spec in [ref, *versions]:
            if spec.language == "cpp":
                results[spec.version_id] = self.compiler.compile(spec.source_path)
        return results

    def _run_spec(
        self,
        spec: SolutionSpec,
        input_data: bytes,
        cpu_limit_s: float,
        memory_limit_mib: int,
        deadline: float | None,
    ) -> RunResult:
        if deadline is not None and monotonic() >= deadline:
            return RunResult("SKIPPED_BUDGET", None, 0.0, 0.0, "", "",
                             error_message="Overall execution budget expired")
        cmd, comp = self._prepare_command(spec, deadline)
        if cmd is None:
            if deadline is not None and monotonic() >= deadline:
                status, reason = "SKIPPED_BUDGET", "Overall execution budget expired"
            else:
                status, reason = "COMPILE_ERROR", comp.stderr if comp else "Unknown compile error"
            return RunResult(status, None, 0.0, comp.elapsed_s if comp else 0.0, "", reason,
                             error_message=reason)
        return execute_command(
            cmd, input_data, cpu_limit_s=cpu_limit_s, memory_limit_mib=memory_limit_mib,
            deadline=deadline,
        )

    def evaluate_input(
        self,
        problem_id: str | int,
        input_text: str | bytes,
        input_name: str = "<stdin>",
        versions: list[str] | None = None,
        cpu_limit_s: float | None = None,
        checker: CheckerFn | None = None,
        *,
        validate: Callable[[bytes], None] | None = None,
        deadline: float | None = None,
    ) -> BatchEvaluation:
        """Validate contest/profile input, then evaluate with the supplied or v1 checker."""
        pid = str(problem_id).strip()
        ref_spec, all_versions = self.discover_solutions(pid)
        limits = self.get_limits(pid)
        eff_cpu_limit = cpu_limit_s if cpu_limit_s is not None else limits.cpu_seconds
        check = checker if checker is not None else get_checker(pid)

        input_data = b""

        def finish(reference: VersionEvaluation, versions: list[VersionEvaluation]) -> BatchEvaluation:
            return BatchEvaluation(
                pid, input_name, len(input_data), eff_cpu_limit, reference, versions,
                memory_limit_mib=limits.memory_mib,
            )

        try:
            input_data = input_text if isinstance(input_text, bytes) else input_text.encode("utf-8")
            checker_input = input_data.decode("utf-8") if isinstance(input_text, bytes) else input_text
        except UnicodeError as exc:
            validation_failure = "INVALID_INPUT", str(exc)
        else:
            validation_failure = self._validate_input(pid, input_data, validate)

        if validation_failure is not None:
            status, reason = validation_failure
            rejected = RunResult(status, None, 0.0, 0.0, "", "", error_message=reason)
            return finish(_version_evaluation(ref_spec, rejected), [])

        wanted = {str(v).strip() for v in versions} if versions is not None else None
        selected = [
            v for v in all_versions if wanted is None or v.label in wanted or v.version_id in wanted
        ]

        def run(spec: SolutionSpec) -> RunResult:
            return self._run_spec(spec, input_data, eff_cpu_limit, limits.memory_mib, deadline)

        ref_run = run(ref_spec)

        def check_output(output: str) -> CheckResult:
            try:
                result = check(checker_input, ref_run.stdout, output)
                if result.verdict in {"OK", "WA", "CHECKER_ERROR"} and result.ok == (result.verdict == "OK"):
                    return result
                return CheckResult(False, "CHECKER_ERROR", "Checker returned an inconsistent verdict")
            except Exception as exc:
                return CheckResult(False, "CHECKER_ERROR", f"Checker failed: {exc}")

        ref_eval = _version_evaluation(ref_spec, ref_run)
        if ref_run.status == "OK" and (checker is not None or pid in CUSTOM_CHECKERS):
            control = check_output(ref_run.stdout)
            if not control.ok:
                ref_eval = _version_evaluation(ref_spec, ref_run, verdict="CHECKER_ERROR", reason=control.reason)

        version_evals: list[VersionEvaluation] = []
        reference_runs = [ref_run]
        if ref_eval.verdict == "OK":
            for spec in selected:
                candidate = run(spec)
                if candidate.status == "OK":
                    result = check_output(candidate.stdout)
                    version_eval = _version_evaluation(
                        spec, candidate, verdict=result.verdict, reason=result.reason,
                        is_hack=result.verdict == "WA",
                        is_tier1_objective=bool(result.details.get("tier1_objective")),
                    )
                elif (
                    candidate.status in {"TLE", "MLE"} and sys.platform.startswith("linux")
                    or candidate.status == "TLE" and sys.platform == "darwin"
                ):
                    # Two further runs on identical input, with paired reference measurements.
                    if len(reference_runs) == 1:
                        reference_runs.extend(run(ref_spec) for _ in range(2))
                    candidate_runs = [candidate, run(spec), run(spec)]
                    verdict, reason, confirmed = _calibrate_resource(
                        reference_runs, candidate_runs, eff_cpu_limit, limits.memory_mib,
                    )
                    version_eval = _version_evaluation(
                        spec, candidate, verdict=verdict, reason=reason, is_hack=confirmed,
                        resource_repeats=tuple({
                            "reference": _resource_measurement(ref),
                            "candidate": _resource_measurement(trial),
                        } for ref, trial in zip(reference_runs, candidate_runs)),
                    )
                else:
                    reason = candidate.error_message
                    if candidate.status == "TLE":
                        reason += "; resource verdict requires Linux calibration"
                    version_eval = _version_evaluation(
                        spec, candidate, reason=reason, is_hack=candidate.status == "RE",
                    )
                version_evals.append(version_eval)

        return finish(ref_eval, version_evals)

    def _validate_input(
        self, pid: str, data: bytes, validate: Callable[[bytes], None] | None,
    ) -> tuple[str, str] | None:
        try:
            if validate is not None:
                validate_candidate(data, validate=validate, max_input_bytes=MAX_INPUT_BYTES)
            elif pid in CONTEST_PROBLEM_IDS and self.problems_dir.resolve() == CONTEST_PROBLEMS_DIR.resolve():
                validate_contest_candidate(pid, data)
        except InputBudgetExceeded as exc:
            return "SKIPPED_BUDGET", str(exc)
        except ValueError as exc:
            return "INVALID_INPUT", str(exc)
        except Exception as exc:
            return "VALIDATOR_ERROR", str(exc)
        return None

    def evaluate_file(
        self,
        problem_id: str | int,
        input_path: Path | str,
        versions: list[str] | None = None,
        cpu_limit_s: float | None = None,
        *,
        checker: CheckerFn | None = None,
        validate: Callable[[bytes], None] | None = None,
        deadline: float | None = None,
    ) -> BatchEvaluation:
        path = Path(input_path)
        return self.evaluate_input(
            problem_id=problem_id,
            input_text=path.read_bytes(),
            input_name=str(path),
            versions=versions,
            cpu_limit_s=cpu_limit_s,
            checker=checker,
            validate=validate,
            deadline=deadline,
        )
