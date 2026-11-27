"""Unified CLI for Role 2 (local runner) and Role 3 (custom checkers)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from harness.checkers import check_answer
from harness.runner import BatchEvaluation, ProblemRunner


def _format_evaluation(ev: BatchEvaluation) -> str:
    lines = [
        f"=== Problem {ev.problem_id} | Input: {ev.input_name} ({ev.input_bytes} B) | CPU limit: {ev.cpu_limit_s:.2f}s ===",
        (
            f"  {ev.reference.version_id:<10} [{ev.reference.language:<3}] "
            f"{ev.reference.verdict:<13} cpu={ev.reference.cpu_time_s:.4f}s "
            f"wall={ev.reference.wall_time_s:.4f}s | {ev.reference.reason}"
        ),
    ]
    for v in ev.versions:
        marker = " <-- HACK" if v.is_hack else ""
        lines.append(
            f"  {v.version_id:<10} [{v.language:<3}] "
            f"{v.verdict:<13} cpu={v.cpu_time_s:.4f}s "
            f"wall={v.wall_time_s:.4f}s | {v.reason}{marker}"
        )
    if ev.hacked_versions:
        lines.append(f"  => Hacked: {', '.join(ev.hacked_versions)}")
    else:
        lines.append("  => Hacked: none")
    return "\n".join(lines)


def _cmd_run(args: argparse.Namespace) -> int:
    runner = ProblemRunner(
        problems_dir=args.problems_dir,
        cache_dir=args.cache_dir,
    )
    versions = (
        [v.strip() for v in args.versions.split(",") if v.strip()]
        if args.versions
        else None
    )

    input_items: list[tuple[str, str]] = []
    if not args.inputs or args.inputs == ["-"]:
        input_items.append(("<stdin>", sys.stdin.read()))
    else:
        for raw in args.inputs:
            p = Path(raw)
            if p.is_dir():
                for child in sorted(p.glob("*.in")):
                    input_items.append((str(child), child.read_text(encoding="utf-8")))
            else:
                input_items.append((str(p), p.read_text(encoding="utf-8")))

    results = [
        runner.evaluate_input(
            problem_id=args.problem,
            input_text=text,
            input_name=name,
            versions=versions,
            cpu_limit_s=args.cpu_limit,
        )
        for name, text in input_items
    ]

    if args.json:
        payload = [r.to_dict() for r in results]
        print(json.dumps(payload if len(payload) != 1 else payload[0], ensure_ascii=False, indent=2))
    else:
        for idx, res in enumerate(results):
            if idx > 0:
                print()
            print(_format_evaluation(res))

    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    input_text = Path(args.input).read_text(encoding="utf-8")
    expected_text = (
        Path(args.expected).read_text(encoding="utf-8") if args.expected else ""
    )
    candidate_text = Path(args.candidate).read_text(encoding="utf-8")

    res = check_answer(args.problem, input_text, expected_text, candidate_text)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": res.ok,
                    "verdict": res.verdict,
                    "reason": res.reason,
                    "details": res.details,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"{res.verdict}: {res.reason}")
    return 0 if res.ok else 1


def _cmd_compile(args: argparse.Namespace) -> int:
    runner = ProblemRunner(
        problems_dir=args.problems_dir,
        cache_dir=args.cache_dir,
    )
    if args.problems:
        problem_ids = args.problems
    else:
        problem_ids = sorted(
            [p.name for p in runner.problems_dir.iterdir() if p.is_dir()],
            key=lambda s: (int(s) if s.isdigit() else 9999, s),
        )

    all_ok = True
    for pid in problem_ids:
        res_map = runner.compile_problem(pid)
        if not res_map:
            continue
        for vid, comp in res_map.items():
            status = "CACHED" if comp.cached else ("OK" if comp.ok else "FAIL")
            if not comp.ok:
                all_ok = False
            print(f"{vid:<12} {status:<6} {comp.elapsed_s:.3f}s" + (f" | {comp.stderr}" if not comp.ok else ""))
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness",
        description="Local runner (Role 2) and custom checkers for problems 3 & 7 (Role 3).",
    )
    parser.add_argument("--problems-dir", default=None, help="Path to problems/ directory")
    parser.add_argument("--cache-dir", default=None, help="Path to binary cache directory")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run reference and candidate versions on input file(s) or stdin")
    p_run.add_argument("problem", help="Problem ID (e.g. 2, 3, 4, 7)")
    p_run.add_argument("inputs", nargs="*", help="Input .in file(s), directory of .in files, or '-' for stdin")
    p_run.add_argument("--versions", default=None, help="Comma-separated version numbers (e.g. 1,2,3)")
    p_run.add_argument("--cpu-limit", type=float, default=None, help="Override CPU limit in seconds")
    p_run.add_argument("--json", action="store_true", help="Output JSON")
    p_run.set_defaults(func=_cmd_run)

    p_check = sub.add_parser("check", help="Check a candidate output file against input and reference output")
    p_check.add_argument("problem", help="Problem ID (3, 7, or any other for token comparison)")
    p_check.add_argument("--input", required=True, help="Path to input file")
    p_check.add_argument("--expected", default=None, help="Path to reference output file (required for Problem 3 & default)")
    p_check.add_argument("--candidate", required=True, help="Path to candidate output file")
    p_check.add_argument("--json", action="store_true", help="Output JSON")
    p_check.set_defaults(func=_cmd_check)

    p_compile = sub.add_parser("compile", help="Pre-compile C++ solutions into cache")
    p_compile.add_argument("problems", nargs="*", help="Problem IDs (default: all problems)")
    p_compile.set_defaults(func=_cmd_compile)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
