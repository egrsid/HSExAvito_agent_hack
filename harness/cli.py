"""Unified CLI for Role 2 (local runner), Role 3 (checkers), and Strategies 3, 4, 7, 10."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from harness.checkers import check_answer
from harness.input_gate import InputBudgetExceeded, validate_contest_candidate
from harness.rehearsal import rehearse
from harness.runner import BatchEvaluation, ProblemRunner
from harness.strategies import (
    StrategyHistory,
    apply_mutations,
    load_known_versions,
    plan_next_allocations,
    run_adaptive_round,
    run_parametric_sweep,
    run_semantic_boundaries,
)


def _make_journal_saver(work_dir: Path):
    from countertests import save_candidate

    def _save(version: str, data: bytes, kind: str, evidence: str) -> None:
        save_candidate(work_dir, version, data, kind, evidence)

    return _save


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
    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
    versions = (
        [v.strip() for v in args.versions.split(",") if v.strip()]
        if args.versions
        else None
    )

    input_items: list[tuple[str, str | bytes]] = []
    if not args.inputs or args.inputs == ["-"]:
        stdin = getattr(sys.stdin, "buffer", sys.stdin)
        input_items.append(("<stdin>", stdin.read()))
    else:
        for raw in args.inputs:
            p = Path(raw)
            if p.is_dir():
                for child in sorted(p.glob("*.in")):
                    input_items.append((str(child), child.read_bytes()))
            else:
                input_items.append((str(p), p.read_bytes()))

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

    invalid = {"INVALID_INPUT", "SKIPPED_BUDGET", "VALIDATOR_ERROR"}
    return int(any(ev.reference.verdict in invalid for ev in results))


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
    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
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


def _cmd_mutate(args: argparse.Namespace) -> int:
    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
    base_text = Path(args.input).read_text(encoding="utf-8")
    mutations = apply_mutations(args.problem, base_text)
    save_fn = _make_journal_saver(Path(args.work)) if args.save else None

    summary = []
    for m in mutations:
        data = m.input_text.encode("utf-8")
        try:
            validate_contest_candidate(args.problem, data)
        except InputBudgetExceeded as exc:
            summary.append({"mutation": m.name, "skipped": "skipped_budget", "reason": str(exc)})
            continue
        except ValueError as exc:
            summary.append({"mutation": m.name, "skipped": f"invalid input: {exc}"})
            continue
        ev = runner.evaluate_input(args.problem, m.input_text, input_name=f"mut:{m.name}")
        if save_fn is not None:
            for v in ev.versions:
                if v.is_hack:
                    save_fn(v.version_id, data, v.verdict, f"[{m.name}] {v.reason}")
        summary.append(ev.to_dict())

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_boundaries(args: argparse.Namespace) -> int:
    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
    raw_reply = (
        json.loads(Path(args.response).read_text(encoding="utf-8-sig"))
        if args.response
        else None
    )
    save_fn = _make_journal_saver(Path(args.work)) if args.save else None
    rep = run_semantic_boundaries(
        args.problem,
        runner,
        raw_reply=raw_reply,
        save_fn=save_fn,
    )
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
    raw_reply = (
        json.loads(Path(args.response).read_text(encoding="utf-8-sig"))
        if args.response
        else None
    )
    save_fn = _make_journal_saver(Path(args.work)) if args.save else None
    rep = run_parametric_sweep(
        args.problem,
        args.version,
        runner,
        raw_reply=raw_reply,
        save_fn=save_fn,
    )
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    work_dir = Path(args.work)
    if args.plan_only:
        history = StrategyHistory(work_dir / "strategy_history.json")
        known = load_known_versions(work_dir)
        plan = plan_next_allocations(known, history, budget=args.budget)
        print(
            json.dumps(
                {
                    "known_count": len(known),
                    "planned": plan,
                    "metrics": history.metrics(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
    save_fn = _make_journal_saver(work_dir) if args.save else None
    report = run_adaptive_round(
        runner,
        work_dir,
        budget=args.budget,
        mode=args.mode,
        save_fn=save_fn,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_rehearse(args: argparse.Namespace) -> int:
    if args.cases < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("Expected a nonnegative case count and a positive time budget")
    output = Path(args.output)
    runner = ProblemRunner(problems_dir=args.problems_dir, cache_dir=args.cache_dir)
    report = rehearse(runner, output, limit=args.cases, seed=args.seed, seconds=args.seconds)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(not report["tasks"] or any(
        task["status"] != "completed" for task in report["tasks"].values()
    ))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness",
        description="Local runner (Role 2), custom checkers (Role 3), and strategies 3, 4, 7, 10.",
    )
    parser.add_argument("--problems-dir", default=None, help="Path to problems/ directory")
    parser.add_argument("--cache-dir", default=None, help="Path to binary cache directory")
    parser.add_argument("--work", default="work", help="Path to work/ directory for journal & history")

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
    p_check.add_argument("--expected", default=None, help="Path to reference output file")
    p_check.add_argument("--candidate", required=True, help="Path to candidate output file")
    p_check.add_argument("--json", action="store_true", help="Output JSON")
    p_check.set_defaults(func=_cmd_check)

    p_compile = sub.add_parser("compile", help="Pre-compile C++ solutions into cache")
    p_compile.add_argument("problems", nargs="*", help="Problem IDs (default: all problems)")
    p_compile.set_defaults(func=_cmd_compile)

    p_mut = sub.add_parser("mutate", help="Strategy 7: apply metamorphic mutations and evaluate")
    p_mut.add_argument("problem", help="Problem ID (2, 3, 5, 8, 10)")
    p_mut.add_argument("input", help="Path to seed input file")
    p_mut.add_argument("--save", action="store_true", help="Save discovered hacks to work/journal.sqlite3")
    p_mut.set_defaults(func=_cmd_mutate)

    p_bnd = sub.add_parser("boundaries", help="Strategy 3: Qwen semantic boundary inputs")
    p_bnd.add_argument("problem", help="Problem ID")
    p_bnd.add_argument("--response", default=None, help="Offline JSON fixture instead of live Qwen call")
    p_bnd.add_argument("--save", action="store_true", help="Save discovered hacks to work/journal.sqlite3")
    p_bnd.set_defaults(func=_cmd_boundaries)

    p_swp = sub.add_parser("sweep", help="Strategy 4: Qwen source-code hypothesis -> parametric sweep")
    p_swp.add_argument("problem", help="Problem ID")
    p_swp.add_argument("version", help="Target version (e.g. 8-2 or 2)")
    p_swp.add_argument("--response", default=None, help="Offline JSON fixture instead of live Qwen call")
    p_swp.add_argument("--save", action="store_true", help="Save discovered hacks to work/journal.sqlite3")
    p_swp.set_defaults(func=_cmd_sweep)

    p_sch = sub.add_parser("schedule", help="Strategy 10: adaptive scheduler reallocating budget to open versions")
    p_sch.add_argument("--budget", type=int, default=3, help="Number of Qwen attempts in this round")
    p_sch.add_argument("--mode", choices=("sweep", "boundaries"), default="sweep")
    p_sch.add_argument("--plan-only", action="store_true", help="Print planned allocations without calling Qwen")
    p_sch.add_argument("--save", action="store_true", help="Save discovered hacks to work/journal.sqlite3")
    p_sch.set_defaults(func=_cmd_schedule)

    p_reh = sub.add_parser("rehearse", help="Run local correctness checks and write a per-version report")
    p_reh.add_argument("--output", required=True, help="New or empty directory for the report and inputs")
    p_reh.add_argument("--cases", type=int, default=32, help="Generated cases per problem, in addition to samples")
    p_reh.add_argument("--seed", type=int, default=27)
    p_reh.add_argument("--seconds", type=float, default=60, help="Overall local time budget")
    p_reh.set_defaults(func=_cmd_rehearse)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rehearse":
        try:
            return args.func(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
