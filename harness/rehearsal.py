"""Run local correctness checks from a fresh directory and write a rehearsal report."""

import json
import re
from itertools import chain
from pathlib import Path
from random import Random
from time import monotonic

from harness.checkers import CheckResult, check_default_tokens, get_checker
from harness.input_gate import CONTEST_PROBLEM_IDS, validate_contest_candidate
from harness.runner import ProblemRunner
from harness.runner.runner import CONTEST_PROBLEMS_DIR
from harness.strategies.online_cases import generate_cases

_SAMPLE_BLOCK = re.compile(
    r"^\s*(?:\*\*)?(ввод|вывод|input|output)(?:\*\*)?:?[^\S\n]*\n"
    r"\s*\x60{3}[^\n]*\n(.*?)^\x60{3}[^\S\n]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_KNOWN_GENERATORS = {"2", "3", "6", "7", "8", "10"}


def _samples(statement: Path):
    if not statement.is_file():
        return
    pending = None
    for label, data in _SAMPLE_BLOCK.findall(statement.read_text(encoding="utf-8-sig")):
        if label.lower() in {"ввод", "input"}:
            pending = data.encode("utf-8")
        elif pending is not None:
            yield pending, data
            pending = None


def _integer_cases(ranges, limit, seed):
    rng = Random(seed)
    lower = [start for start, _ in ranges]
    upper = [end for _, end in ranges]
    middle = [(start + end) // 2 for start, end in ranges]
    boundaries = [lower, upper, middle]
    for index in range(len(ranges)):
        for boundary in (lower, upper):
            row = middle.copy()
            row[index] = boundary[index]
            boundaries.append(row)
    for index in range(limit):
        row = boundaries[index] if index < len(boundaries) else [
            rng.randint(start, end) for start, end in ranges
        ]
        yield (" ".join(map(str, row)) + "\n").encode("ascii")


def _read_profile(profile: Path):
    config = json.loads(profile.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or config.keys() != {"output", "integer_ranges"}:
        raise ValueError("rehearsal.json requires output and integer_ranges")
    if config["output"] != "tokens":
        raise ValueError("rehearsal.json supports unique token output")
    ranges = config["integer_ranges"]
    if not isinstance(ranges, list) or not 1 <= len(ranges) <= 64:
        raise ValueError("integer_ranges must contain 1 to 64 fields")
    for pair in ranges:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(type(value) is int for value in pair)
                or not -(2**63) <= pair[0] <= pair[1] < 2**63):
            raise ValueError("Each field needs two ordered 64-bit integer bounds")

    def validate(data):
        tokens = data.split()
        if len(tokens) != len(ranges):
            raise ValueError("Wrong token count")
        for token, (start, end) in zip(tokens, ranges):
            if not re.fullmatch(rb"[+-]?[0-9]{1,19}", token) or not start <= int(token) <= end:
                raise ValueError("Integer is outside the declared range")

    return ranges, validate


def _review_only(input_text, expected, candidate):
    if expected.split() == candidate.split():
        return CheckResult(True, "OK", "Outputs agree on this sample")
    return CheckResult(False, "CHECKER_ERROR", "Independent checker required for differing outputs")


def _check_problem(runner, directory, output, limit, seed, deadline, result):
    pid = directory.name
    _, solutions = runner.discover_solutions(pid)
    if len({item.version_id for item in solutions}) != len(solutions):
        raise ValueError("Duplicate version IDs")
    versions = {item.version_id: {"status": "not_run", "tested": 0} for item in solutions}
    result["versions"] = versions
    if not versions:
        raise ValueError("No versions found")
    samples = list(_samples(directory / "statement.md"))
    profile = directory / "rehearsal.json"
    known = runner.problems_dir.resolve() == CONTEST_PROBLEMS_DIR.resolve() and pid in CONTEST_PROBLEM_IDS
    generated = ()
    validate = None
    checker = _review_only
    configured = profile.is_file()
    if configured:
        ranges, validate = _read_profile(profile)
        checker = check_default_tokens
        generated = _integer_cases(ranges, limit, seed)
    elif known:
        def validate(data):
            validate_contest_candidate(pid, data)

        checker = get_checker(pid)
        if pid in _KNOWN_GENERATORS:
            generated = generate_cases(pid, seed=seed, limit=limit)
    else:
        result["note"] = "Unknown input/output contract. Statement samples are observations only."

    observations = result["observations"] = []
    seen = set()
    cases = chain(samples, ((data, None) for data in generated))
    for data, expected in cases:
        if monotonic() >= deadline:
            result["status"] = "budget_exhausted"
            return
        if data in seen and expected is None:
            continue
        seen.add(data)

        def check(input_text, reference, candidate):
            oracle = expected if expected is not None and (known or configured) else reference
            return checker(input_text, oracle, candidate)

        # Explicit sample inputs are supplied by the statement even for an unknown task.
        ev = runner.evaluate_input(pid, data, checker=check, validate=validate, deadline=deadline)
        if ev.reference.verdict != "OK":
            observations.append({"reference": ev.reference.verdict, "reason": ev.reference.reason,
                                 "sample": expected is not None})
            if ev.reference.verdict == "SKIPPED_BUDGET":
                result["status"] = "budget_exhausted"
                return
            if ev.reference.verdict in {"COMPILE_ERROR", "LAUNCH_ERROR", "ENVIRONMENT_ERROR"}:
                result["status"] = "reference_error"
                return
            if expected is not None and (known or configured):
                result["status"] = "sample_control_failed"
                return
            continue
        for version in ev.versions:
            entry = versions[version.version_id]
            if version.verdict == "SKIPPED_BUDGET":
                result["status"] = "budget_exhausted"
                return
            entry["tested"] += 1
            if version.verdict == "WA" and version.is_hack and entry["status"] != "local_mismatch":
                target = output / pid / f"{version.version_id}.in"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                entry.update(status="local_mismatch", input=target.relative_to(output).as_posix(),
                             reason=version.reason)
            elif entry["status"] != "local_mismatch":
                if version.verdict == "OK":
                    if entry["status"] == "not_run":
                        entry["status"] = "matched"
                else:
                    entry.update(status="needs_review", verdict=version.verdict, reason=version.reason)
    if monotonic() >= deadline:
        result["status"] = "budget_exhausted"
    elif not seen:
        result["status"] = "no_inputs"
    elif not (known or configured):
        result["status"] = "needs_checker"
    elif observations or any(entry["status"] in {"not_run", "needs_review"} for entry in versions.values()):
        result["status"] = "partial"
    else:
        result["status"] = "completed"


def rehearse(runner: ProblemRunner, output: Path, *, limit: int, seed: int, seconds: float):
    if not runner.problems_dir.is_dir():
        raise ValueError(f"Problems directory not found: {runner.problems_dir}")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Rehearsal output directory must be empty")
    started = monotonic()
    deadline = started + seconds
    tasks = {}
    for directory in sorted(runner.problems_dir.iterdir()):
        if not directory.is_dir() or directory.is_symlink():
            continue
        if not ((directory / "statement.md").is_file() or (directory / "rehearsal.json").is_file()
                or any((directory / f"{directory.name}-correct{suffix}").is_file()
                       for suffix in (".py", ".cpp"))):
            continue
        result = tasks[directory.name] = {}
        if monotonic() >= deadline:
            result["status"] = "budget_exhausted"
            continue
        try:
            _check_problem(runner, directory, output, limit, seed, deadline, result)
        except (OSError, ValueError) as exc:
            result.update(status="task_error", reason=str(exc))
    report = {
        "seed": seed, "case_limit_per_problem": limit, "budget_seconds": seconds,
        "elapsed_seconds": round(monotonic() - started, 3), "tasks": tasks,
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    return report
