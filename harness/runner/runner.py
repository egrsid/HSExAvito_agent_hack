"""High-level local runner for evaluating reference + candidate versions on inputs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.checkers import CheckResult, check_answer
from harness.runner.compiler import CompileResult, CppCompiler
from harness.runner.executor import RunResult, build_command, execute_command
from harness.runner.limits import ProblemLimits, parse_problem_limits

SUPPORTED_SUFFIXES = (".py", ".cpp")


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
    verdict: str  # "OK", "WA", "RE", "TLE", "COMPILE_ERROR", "LAUNCH_ERROR", "CHECKER_ERROR"
    cpu_time_s: float
    wall_time_s: float
    returncode: int | None
    reason: str
    stdout_preview: str = ""
    stderr_preview: str = ""
    is_hack: bool = False  # True when verdict is WA, RE, or TLE (judge-scorable!)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "label": self.label,
            "language": self.language,
            "verdict": self.verdict,
            "is_hack": self.is_hack,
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

    @property
    def hacked_versions(self) -> list[str]:
        return [v.version_id for v in self.versions if v.is_hack]

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "input_name": self.input_name,
            "input_bytes": self.input_bytes,
            "cpu_limit_s": self.cpu_limit_s,
            "hacked_versions": self.hacked_versions,
            "reference": self.reference.to_dict(),
            "versions": [v.to_dict() for v in self.versions],
        }


def _preview(text: str, limit: int = 160) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "...[truncated]"


class ProblemRunner:
    """Discovers, compiles (once), executes, and checks reference + candidate versions."""

    def __init__(
        self,
        problems_dir: Path | str | None = None,
        cache_dir: Path | str | None = None,
        compiler: str | None = None,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        self.problems_dir = Path(problems_dir) if problems_dir else repo_root / "problems"
        self.cache_dir = Path(cache_dir) if cache_dir else repo_root / ".runner_cache"
        self.compiler = CppCompiler(cache_dir=self.cache_dir, compiler=compiler)

    def problem_dir(self, problem_id: str | int) -> Path:
        return self.problems_dir / str(problem_id).strip()

    def get_limits(self, problem_id: str | int) -> ProblemLimits:
        return parse_problem_limits(self.problem_dir(problem_id))

    def discover_solutions(
        self, problem_id: str | int
    ) -> tuple[SolutionSpec, list[SolutionSpec]]:
        pid = str(problem_id).strip()
        pdir = self.problem_dir(pid)
        if not pdir.is_dir():
            raise FileNotFoundError(f"Problem directory not found: {pdir}")

        reference: SolutionSpec | None = None
        candidates: list[tuple[int, str, SolutionSpec]] = []

        version_re = re.compile(rf"^{re.escape(pid)}-(\d+)$")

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
                    num = int(m.group(1))
                    candidates.append(
                        (
                            num,
                            stem,
                            SolutionSpec(
                                problem_id=pid,
                                version_id=stem,
                                label=str(num),
                                source_path=path,
                                language=lang,
                            ),
                        )
                    )

        if reference is None:
            raise FileNotFoundError(
                f"Reference solution '{pid}-correct.py/.cpp' not found in {pdir}"
            )

        candidates.sort(key=lambda item: (item[0], item[1]))
        return reference, [spec for _, _, spec in candidates]

    def _prepare_command(
        self, spec: SolutionSpec
    ) -> tuple[list[str] | None, CompileResult | None]:
        if spec.language == "py":
            return build_command(spec.source_path), None
        comp = self.compiler.compile(spec.source_path)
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
        input_text: str,
        cpu_limit_s: float,
    ) -> tuple[RunResult | None, CompileResult | None]:
        cmd, comp = self._prepare_command(spec)
        if cmd is None:
            return None, comp
        run = execute_command(cmd, input_text, cpu_limit_s=cpu_limit_s)
        return run, comp

    def evaluate_input(
        self,
        problem_id: str | int,
        input_text: str,
        input_name: str = "<stdin>",
        versions: list[str] | None = None,
        cpu_limit_s: float | None = None,
    ) -> BatchEvaluation:
        """Run reference once and evaluate all (or selected) candidate versions on input_text."""
        pid = str(problem_id).strip()
        ref_spec, all_versions = self.discover_solutions(pid)
        limits = self.get_limits(pid)
        eff_cpu_limit = cpu_limit_s if cpu_limit_s is not None else limits.cpu_seconds

        if versions is not None:
            wanted = {str(v).strip() for v in versions}
            selected = [
                v
                for v in all_versions
                if v.label in wanted or v.version_id in wanted
            ]
        else:
            selected = all_versions

        # 1. Run reference solution once
        ref_run, ref_comp = self._run_spec(ref_spec, input_text, eff_cpu_limit)
        if ref_run is None:
            ref_eval = VersionEvaluation(
                version_id=ref_spec.version_id,
                label=ref_spec.label,
                language=ref_spec.language,
                verdict="COMPILE_ERROR",
                cpu_time_s=0.0,
                wall_time_s=ref_comp.elapsed_s if ref_comp else 0.0,
                returncode=None,
                reason=ref_comp.stderr if ref_comp else "Unknown compile error",
                stderr_preview=_preview(ref_comp.stderr if ref_comp else ""),
            )
            return BatchEvaluation(
                problem_id=pid,
                input_name=input_name,
                input_bytes=len(input_text.encode("utf-8")),
                cpu_limit_s=eff_cpu_limit,
                reference=ref_eval,
                versions=[],
            )

        ref_eval = VersionEvaluation(
            version_id=ref_spec.version_id,
            label=ref_spec.label,
            language=ref_spec.language,
            verdict=ref_run.status,
            cpu_time_s=ref_run.cpu_time_s,
            wall_time_s=ref_run.wall_time_s,
            returncode=ref_run.returncode,
            reason=ref_run.error_message or "Reference completed",
            stdout_preview=_preview(ref_run.stdout),
            stderr_preview=_preview(ref_run.stderr),
        )

        if ref_run.status != "OK":
            # Reference failed (e.g., invalid input or TLE on reference) — stop before scoring versions.
            return BatchEvaluation(
                problem_id=pid,
                input_name=input_name,
                input_bytes=len(input_text.encode("utf-8")),
                cpu_limit_s=eff_cpu_limit,
                reference=ref_eval,
                versions=[],
            )

        # 2. Run and check each candidate version
        version_evals: list[VersionEvaluation] = []
        for spec in selected:
            cand_run, cand_comp = self._run_spec(spec, input_text, eff_cpu_limit)
            if cand_run is None:
                version_evals.append(
                    VersionEvaluation(
                        version_id=spec.version_id,
                        label=spec.label,
                        language=spec.language,
                        verdict="COMPILE_ERROR",
                        cpu_time_s=0.0,
                        wall_time_s=cand_comp.elapsed_s if cand_comp else 0.0,
                        returncode=None,
                        reason=cand_comp.stderr if cand_comp else "Unknown compile error",
                        stderr_preview=_preview(cand_comp.stderr if cand_comp else ""),
                        is_hack=False,
                    )
                )
                continue

            if cand_run.status != "OK":
                version_evals.append(
                    VersionEvaluation(
                        version_id=spec.version_id,
                        label=spec.label,
                        language=spec.language,
                        verdict=cand_run.status,
                        cpu_time_s=cand_run.cpu_time_s,
                        wall_time_s=cand_run.wall_time_s,
                        returncode=cand_run.returncode,
                        reason=cand_run.error_message,
                        stdout_preview=_preview(cand_run.stdout),
                        stderr_preview=_preview(cand_run.stderr),
                        is_hack=cand_run.status in ("RE", "TLE"),
                    )
                )
                continue

            check_res: CheckResult = check_answer(
                pid, input_text, ref_run.stdout, cand_run.stdout
            )
            version_evals.append(
                VersionEvaluation(
                    version_id=spec.version_id,
                    label=spec.label,
                    language=spec.language,
                    verdict=check_res.verdict,
                    cpu_time_s=cand_run.cpu_time_s,
                    wall_time_s=cand_run.wall_time_s,
                    returncode=cand_run.returncode,
                    reason=check_res.reason,
                    stdout_preview=_preview(cand_run.stdout),
                    stderr_preview=_preview(cand_run.stderr),
                    is_hack=check_res.verdict == "WA",
                )
            )

        return BatchEvaluation(
            problem_id=pid,
            input_name=input_name,
            input_bytes=len(input_text.encode("utf-8")),
            cpu_limit_s=eff_cpu_limit,
            reference=ref_eval,
            versions=version_evals,
        )

    def evaluate_file(
        self,
        problem_id: str | int,
        input_path: Path | str,
        versions: list[str] | None = None,
        cpu_limit_s: float | None = None,
    ) -> BatchEvaluation:
        path = Path(input_path)
        text = path.read_text(encoding="utf-8")
        return self.evaluate_input(
            problem_id=problem_id,
            input_text=text,
            input_name=str(path),
            versions=versions,
            cpu_limit_s=cpu_limit_s,
        )
