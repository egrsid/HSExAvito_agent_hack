"""Compare RAG modes on the frozen dev20 holdout."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path

from harness.catalog import discover_catalog
from harness.rag_bank import manifest_digest, task_hashes
from harness.report import run_autonomous_pipeline
from harness.strategies.rag import RagIndex

_MODES = ("off", "cards", "recipes")


def summarize(reports: list[dict], expected: set[str]) -> dict:
    by_mode = {}
    for mode in _MODES:
        runs = [run for run in reports if run["rag_mode"] == mode]
        latencies = []
        observed_latencies = []
        confirmed = unverified = calls = tokens = 0
        lookup_seconds = 0.0
        for run in runs:
            report = run["report"]
            repeats = report["benchmark"]["repeats"]
            passed = {version: item for version, item in repeats.items() if item["confirmed"]}
            confirmed += len(passed)
            unverified += len(repeats) - len(passed)
            latencies.extend(
                passed[key]["candidate_seconds"] if key in passed else report["benchmark"]["limit_seconds"]
                for key in sorted(expected)
            )
            observed_latencies.extend(item["candidate_seconds"] for item in passed.values())
            calls += report["token_budget"]["calls"]
            tokens += report["token_budget"]["committed_total_tokens"]
            for task in report["tasks"].values():
                lookup_seconds += sum(trace["lookup_seconds"] for trace in task.get("rag_recipes", []))
                lookup_seconds += sum(
                    item.get("retrieval", {}).get("lookup_seconds", 0)
                    for attempts in task["synthesis_rounds"].values()
                    for item in attempts
                )
        ordered = sorted(latencies)
        observed = sorted(observed_latencies)
        by_mode[mode] = {
            "confirmed": confirmed,
            "not_confirmed_on_repeat": unverified,
            "open_at_budget": len(ordered) - confirmed,
            "candidate_seconds_p50": observed[ceil(0.50 * len(observed)) - 1] if observed else None,
            "candidate_seconds_p95": observed[ceil(0.95 * len(observed)) - 1] if observed else None,
            "capped_seconds_p50": ordered[ceil(0.50 * len(ordered)) - 1],
            "capped_seconds_p95": ordered[ceil(0.95 * len(ordered)) - 1],
            "qwen_calls": calls,
            "tokens": tokens,
            "calls_per_confirmed": calls / confirmed if confirmed else None,
            "tokens_per_confirmed": tokens / confirmed if confirmed else None,
            "lookup_seconds": lookup_seconds,
        }
    return by_mode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "holdout", "bank", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--token-budget", type=int, default=100_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[27, 31, 37])
    parser.add_argument("--max-fuzzer-cases", type=int, default=260)
    parser.add_argument("--max-synth-iters", type=int, default=3)
    args = parser.parse_args()
    if args.seconds <= 0 or args.token_budget < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide a positive time limit, a non-negative token budget and distinct seeds")

    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        frozen = manifest["dev20_holdout"]
        index = RagIndex.load(args.bank)
        if index.manifest_sha256 != manifest_digest(manifest):
            raise ValueError("RAG bank and holdout must use the same manifest")
        catalog = discover_catalog(args.holdout)
        if not frozen or {pid: set(versions) for pid, versions in catalog.items()} != {
            pid: set(entry["versions"]) for pid, entry in frozen.items()
        }:
            raise ValueError("Holdout directory must contain precisely the manifest holdout tasks and versions")
        for pid, entry in frozen.items():
            task_hashes(args.holdout / pid, entry)
        args.work.mkdir(parents=True, exist_ok=False)
        reports = []
        for offset, seed in enumerate(args.seeds):
            for mode in _MODES[offset % 3:] + _MODES[:offset % 3]:
                run = run_autonomous_pipeline(
                    args.holdout, args.work / f"{seed}-{mode}",
                    seconds=args.seconds, token_budget=args.token_budget, seed=seed,
                    max_fuzzer_cases=args.max_fuzzer_cases, max_synth_iters=args.max_synth_iters,
                    rag_mode=mode, rag_index=index, verify_candidates=True,
                )
                reports.append({"seed": seed, "rag_mode": mode, "report": run})
        expected = {f"{pid}/{vid}" for pid, versions in catalog.items() for vid in versions}
        summary = summarize(reports, expected)
        output = json.dumps(summary, ensure_ascii=False, indent=2)
        (args.work / "summary.json").write_text(output + "\n", encoding="utf-8")
        print(output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
