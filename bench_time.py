"""Замер CPU эталона и версии на одинаковом входе."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

from countertests import ROOT, WORK, Runner, save_candidate, solution
from harness.input_gate import eligible_result, validate_contest_candidate
from harness.runner import parse_problem_limits


def fibonacci_input(count):
    if not 1 <= count <= 199:
        raise ValueError("Вход задачи 9 должен укладываться в 1 МБ")
    data = str(count).encode("ascii") + b"\n" + (b"9" * 5000 + b"\n") * count
    return data


def fibonacci_volume_input():
    # Six digits and a newline for the count, then two bytes per query.
    count = (1_000_000 - 7) // 2
    return f"{count}\n".encode("ascii") + b"1\n" * count


def summary(runs):
    times = [run.cpu for run in runs if run.cpu is not None]
    return {
        "median_cpu": round(median(times), 6) if times else None,
        "range_cpu": [round(min(times), 6), round(max(times), 6)] if times else None,
        "runs": [
            {"user_cpu": run.user_cpu, "system_cpu": run.system_cpu,
             "code": run.code, "status": run.status, "issue": run.issue,
             "wall_timeout_seconds": run.wall_timeout_seconds}
            for run in runs
        ],
    }


def bench(runner, root, version, data, repeats):
    task = version.split("-")[0]
    validate_contest_candidate(task, data)
    directory = root / task
    cpu_limit = parse_problem_limits(directory, contest=True).cpu_seconds
    reference = solution(directory, f"{task}-correct")
    variant = solution(directory, version)
    reference_runs, variant_runs = [], []
    for _ in range(repeats):
        reference_runs.append(runner.run(reference, data))
        variant_runs.append(runner.run(variant, data))
    all_runs = reference_runs + variant_runs
    same_output = (
        all(run.code == 0 for run in all_runs)
        and len({tuple(run.stdout.split()) for run in all_runs}) == 1
    )
    candidate = (
        repeats >= 3
        and sys.platform.startswith("linux")
        and len({run.stdout for run in reference_runs}) == 1
        and all(
            reference.status == "OK"
            and variant.status == "TLE"
            and reference.cpu is not None
            and variant.cpu is not None
            and eligible_result(
                "TLE", reference_cpu=reference.cpu, candidate_cpu=variant.cpu,
                cpu_limit=cpu_limit, wall_timeout_seconds=variant.wall_timeout_seconds,
            )
            for reference, variant in zip(reference_runs, variant_runs)
        )
        and all(run.code != 0 or run.stdout.split() == reference_runs[0].stdout.split() for run in variant_runs)
    )
    return {"bytes": len(data), "reference": summary(reference_runs), "version": summary(variant_runs),
            "same_output": same_output, "tle_candidate": candidate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("9-5", "9-3", "2-5"), default="9-5")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--problems", type=Path, default=ROOT / "problems")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cxx")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Число повторов должно быть положительным")
    runner = Runner(args.work, timeout=25, compiler=args.cxx)
    if args.version == "9-5":
        inputs = [(count, fibonacci_input(count)) for count in (20, 80)]
    elif args.version == "9-3":
        inputs = [("query_volume", fibonacci_volume_input())]
    else:
        data = b"1000000000\n1000000000\n"
        inputs = [("large_pair", data)]
    task = args.version.split("-")[0]
    cpu_limit = parse_problem_limits(args.problems / task, contest=True).cpu_seconds
    report = {"version": args.version, "python": sys.version.split()[0], "cpu_limit": cpu_limit, "cases": []}
    try:
        for size, data in inputs:
            result = bench(runner, args.problems, args.version, data, args.repeats)
            result["case"] = size
            if result["tle_candidate"]:
                evidence = (f"{args.repeats} согласованных замера. Медиана CPU эталона {result['reference']['median_cpu']} с, "
                            f"версии {result['version']['median_cpu']} с, лимит {cpu_limit:g} с")
                path = save_candidate(args.work, args.version, data, "TLE", evidence)
                result["input_path"] = str(path)
            report["cases"].append(result)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    args.work.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    (args.work / f"bench-{args.version}.json").write_text(output, encoding="utf-8")
    print(output)
    return 0 if all(case["same_output"] or case["tle_candidate"] for case in report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
