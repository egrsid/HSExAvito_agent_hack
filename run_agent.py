#!/usr/bin/env python3
"""Unified autonomous v3 entrypoint for online, unseen, and final task directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness.report import run_autonomous_pipeline
from harness.strategies.rag import RagIndex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run autonomous multi-phase counterexample search on any task directory.",
    )
    parser.add_argument("problems", type=Path, help="Path to a task folder or root of task folders")
    parser.add_argument("--work", type=Path, default=Path("work/agent-v3"), help="Working directory for cache/journal/report.json")
    parser.add_argument("--seconds", type=float, default=180.0, help="Overall wall-clock time budget in seconds")
    parser.add_argument("--token-budget", type=int, default=100_000, help="Total LLM token cap (0 for zero-LLM local mode)")
    parser.add_argument("--mode", choices=("full", "zero-llm", "baseline-raw"), default="full")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--max-fuzzer-cases", type=int, default=260)
    parser.add_argument("--max-synth-iters", type=int, default=3)
    parser.add_argument("--rag-mode", choices=("off", "cards", "recipes"), default="off")
    parser.add_argument("--rag-bank", type=Path, help="Versioned JSON bank from harness.rag_bank")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seconds <= 0:
        raise SystemExit("--seconds must be positive")
    if args.token_budget < 0:
        raise SystemExit("--token-budget must be non-negative")

    rag_index = None
    if args.rag_mode != "off":
        if args.rag_bank is None or args.mode != "full":
            parser.error("--rag-mode requires --rag-bank and --mode full")
        try:
            rag_index = RagIndex.load(args.rag_bank)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"cannot load RAG bank: {exc}")

    report = run_autonomous_pipeline(
        args.problems,
        args.work,
        seconds=args.seconds,
        token_budget=args.token_budget,
        mode=args.mode,
        seed=args.seed,
        max_fuzzer_cases=args.max_fuzzer_cases,
        max_synth_iters=args.max_synth_iters,
        rag_mode=args.rag_mode,
        rag_index=rag_index,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0 if report["summary"]["hacked_total"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
