#!/usr/bin/env python3
"""Run the contest harness or replay a locally confirmed candidate."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path

from harness.replay import replay_candidate
from harness.report import run_autonomous_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run autonomous multi-phase counterexample search on any task directory.",
    )
    parser.add_argument("problems", nargs="?", type=Path, help="Path to a task folder or root of task folders")
    parser.add_argument("--replay", type=Path, help="Confirm an input again from its replay manifest")
    parser.add_argument("--compiler", "--cxx", help="Explicit C++ compiler executable")
    parser.add_argument("--version", action="append", help="Limit search to this version ID. Repeat for multiple versions")
    parser.add_argument("--confirm", type=Path, help="Independently confirm this input for one --version")
    parser.add_argument("--expect", choices=("WA", "RE", "TLE", "MLE"), help="Expected verdict for --confirm")
    parser.add_argument("--allow-mle", action="store_true", help="Enable Linux MLE only when accepted by the contest rules")
    parser.add_argument("--rag-index", type=Path, help="Optional verified RAG card bank")
    parser.add_argument("--rag-recipes", action="store_true", help="Run applicable recipes before Qwen")
    parser.add_argument("--work", type=Path, default=Path("work/agent-v3"), help="Working directory for cache/journal/report.json")
    parser.add_argument("--seconds", type=float, default=180.0, help="Overall wall-clock time budget in seconds")
    parser.add_argument("--token-budget", type=int, default=100_000, help="Total LLM token cap (0 for zero-LLM local mode)")
    parser.add_argument("--mode", choices=("full", "zero-llm", "baseline-raw"), default="full")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--max-fuzzer-cases", type=int, default=260)
    parser.add_argument("--max-synth-iters", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not isfinite(args.seconds) or args.seconds <= 0:
        raise SystemExit("--seconds must be finite and positive")
    if args.token_budget < 0:
        raise SystemExit("--token-budget must be non-negative")
    if args.replay:
        if args.problems is not None:
            raise SystemExit("Use either a problems path or --replay")
        try:
            replay = replay_candidate(args.replay, args.seconds)
        except (KeyError, OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(replay.reason)
        return 0 if replay.data is not None else 1
    if args.problems is None:
        raise SystemExit("Specify a problems path or --replay")
    if bool(args.confirm) != bool(args.expect) or (args.confirm and len(args.version or []) != 1):
        raise SystemExit("--confirm requires --expect and exactly one --version")
    try:
        candidate = (args.confirm.read_bytes(), args.expect) if args.confirm else None
        report = run_autonomous_pipeline(
            args.problems, args.work, seconds=args.seconds, token_budget=args.token_budget,
            mode=args.mode, seed=args.seed, max_fuzzer_cases=args.max_fuzzer_cases,
            max_synth_iters=args.max_synth_iters, compiler=args.compiler, versions=args.version,
            candidate=candidate, allow_mle=args.allow_mle,
            rag_index_path=args.rag_index, rag_recipes=args.rag_recipes,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if report["summary"]["hacked_total"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
