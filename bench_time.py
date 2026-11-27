"""Замер CPU эталона и версии на одинаковом входе."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

from check_answers import validate_input
from countertests import ROOT, WORK, Runner, save_candidate, solution


def fibonacci_input(count):
    if not 1 <= count <= 199:
        raise ValueError("Вход задачи 9 должен укладываться в 1 МБ")
    data = str(count).encode("ascii") + b"\n" + (b"9" * 5000 + b"\n") * count
    return data


def summary(runs):
    times = [run.cpu for run in runs if run.cpu is not None]
    return {
        "median_cpu": round(median(times), 6) if times else None,
        "range_cpu": [round(min(times), 6), round(max(times), 6)] if times else None,
        "runs": [
            {"user_cpu": run.user_cpu, "system_cpu": run.system_cpu,
             "code": run.code, "issue": run.issue}
            for run in runs
        ],
    }


def bench(runner, root, version, data, repeats):
    task = version.split("-")[0]
    directory = root / task
    reference = solution(directory, f"{task}-correct")
    variant = solution(directory, version)
    reference_runs, variant_runs = [], []
    for _ in range(repeats):
        reference_runs.append(runner.run(reference, data))
        variant_runs.append(runner.run(variant, data))
    comparable = all(run.code == 0 and not run.issue for run in reference_runs + variant_runs)
    same_output = comparable and len({
        tuple(run.stdout.split()) for run in reference_runs + variant_runs
    }) == 1
    candidate = same_output and all(
        run.cpu is not None and run.cpu < 2 for run in reference_runs
    ) and all(run.cpu is not None and run.cpu > 2 for run in variant_runs)
    return {"bytes": len(data), "reference": summary(reference_runs), "version": summary(variant_runs),
            "same_output": same_output, "tle_candidate": candidate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("9-5", "2-5"), default="9-5")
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
    else:
        data = b"1000000000\n999999999\n"
        validate_input(2, data)
        inputs = [("large_pair", data)]
    report = {"version": args.version, "python": sys.version.split()[0], "cpu_limit": 2, "cases": []}
    try:
        for size, data in inputs:
            result = bench(runner, args.problems, args.version, data, args.repeats)
            result["case"] = size
            if result["tle_candidate"]:
                evidence = (f"Медиана CPU эталона {result['reference']['median_cpu']} с, "
                            f"версии {result['version']['median_cpu']} с, лимит 2 с")
                path = save_candidate(args.work, args.version, data, "TLE-кандидат", evidence)
                result["input_path"] = str(path)
            report["cases"].append(result)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    args.work.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    (args.work / f"bench-{args.version}.json").write_text(output, encoding="utf-8")
    print(output)
    return 0 if all(case["same_output"] for case in report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
