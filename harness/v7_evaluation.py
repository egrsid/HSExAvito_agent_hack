"""Run three paired v7 configurations on the frozen holdout, with optional response replay."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path, PurePosixPath
from time import monotonic
from zipfile import ZipFile

from harness.evaluation_manifest import _group_tasks, inventory, task_signatures
from harness.report import _atomic_write_json, run_autonomous_pipeline
from harness.strategies.qwen_client import record_qwen_responses
from harness.strategies.rag_bank import RagBank

ARMS = ("baseline", "cards", "recipes")
# TODO(A/D): measure all three arms with live Qwen on the frozen seven-task holdout.


def verify_bank(bank: RagBank, manifest: dict) -> None:
    signatures = manifest["signatures"]
    allowed = {"problems_dev": ("dev", set(manifest["dev"]) - set(manifest["dev_excluded"])),
               "problems_dev20": ("dev20", set(manifest["dev20_training"]))}
    for card in bank.cards:
        ver = card.verification
        source, tasks = allowed.get(ver.get("source_dataset"), ("", set()))
        task = str(ver.get("problem_id", ""))
        if (task not in tasks or ver.get("reverified") is not True
                or ver.get("statement_sha256") != signatures[source][task]["statement"]):
            raise ValueError(f"RAG card {card.card_id} does not have verified training provenance")


def verify_split(manifest: dict, tasks: set[str]) -> None:
    training, holdout, excluded = (set(manifest[key]) for key in ("dev20_training", "dev20_holdout", "dev20_excluded"))
    if (len(holdout) != 7 or training | holdout | excluded != tasks
            or training & holdout or holdout & excluded or training & excluded):
        raise ValueError("Expected a disjoint frozen partition with seven holdout tasks")
    for group in _group_tasks(manifest["signatures"]):
        sources = {source for source, _ in group}
        extended = {task for source, task in group if source == "dev20"}
        dev = {task for source, task in group if source == "dev"}
        if "final" in sources:
            invalid = extended - excluded or dev - set(manifest["dev_excluded"])
        else:
            invalid = extended & excluded or (extended & holdout and (dev or extended - holdout))
        if invalid:
            raise ValueError("A duplicate group crosses an evaluation boundary")


def _materialize(archive: Path, selected: dict, directory: Path) -> None:
    for task in selected:
        (directory / task).mkdir(parents=True)
    with ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            member = PurePosixPath(entry.filename)
            task = selected.get(member.parent.name)
            if task is None or member.name not in task["sha256"]:
                continue
            data = bundle.read(entry)
            if sha256(data).hexdigest() != task["sha256"][member.name]:
                raise ValueError(f"Archive changed while copying {member}")
            with (directory / member.parent.name / member.name).open("xb") as target:
                target.write(data)


def _quantile(samples: list[float], proportion: float) -> float:
    return round(sorted(samples)[max(0, ceil(len(samples) * proportion) - 1)], 6)


def _measure(report: dict, name: str, seconds: float, task_id: str) -> dict:
    task = report["tasks"][task_id]
    versions = task["versions"].values()
    confirmed = [row for row in versions if row["status"] == "hacked"]
    rounds = [r for items in task["synthesis_rounds"].values() for r in items]
    recipe_events = task["recipe_events"]
    first = min((r["confirmed_at"] for r in confirmed if r.get("confirmed_at") is not None), default=None)
    budget = report["token_budget"]
    return {
        "arm": name, "confirmed_versions": [r["version_id"] for r in confirmed],
        "open_or_unconfirmed": sorted(r["version_id"] for r in versions if r["status"] != "hacked"),
        "versions_executed": sum(r["counters"]["executed"] > 0 for r in versions),
        "rejected_confirmation_attempts": sum(r["confirmation_rejections"] for r in versions),
        "first_confirmed_seconds": first, "time_with_budget_if_open": seconds if first is None else first,
        "wall_seconds": report["metadata"]["elapsed_seconds"],
        "synthesis_rounds": len(rounds), "qwen_requests": report["metadata"]["qwen_requests"],
        "runner_launches": report["metadata"]["runner_launches"],
        "recipes_executed": sum(row["executed"] for row in recipe_events),
        "rounds_with_cards": sum(bool(row.get("rag_card_ids")) for row in rounds),
        "card_ids": sorted({cid for row in rounds + recipe_events for cid in row.get("rag_card_ids", row.get("card_ids", []))}),
        "retrieval_seconds": round(sum(row.get("retrieval_seconds", 0.0) for row in rounds + recipe_events), 6),
        "tokens": budget["committed_input_tokens"] + budget["committed_output_tokens"],
    }


def collect_replies(trace: Path, pid: str, arm: dict) -> None:
    if not trace.is_file():
        return
    for line in trace.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        phase, response = event["phase"], event["response"]
        if phase == "bootstrap":
            arm.setdefault("bootstrap_replies", {}).setdefault(pid, []).append(response)
        elif phase == "edge":
            arm.setdefault("edge_case_replies", {})[pid] = response
        elif phase == "synth":
            arm.setdefault("synth_replies", {}).setdefault(event["target_version"], []).append(response)


def run_evaluation(archive: Path, manifest_path: Path, index_path: Path, work: Path, *,
                   seconds: float, token_budget: int, seed: int, replies_path: Path | None = None,
                   task_ids: list[str] | None = None, live: bool = False, max_runner_launches: int = 1000) -> dict:
    if not isfinite(seconds) or seconds <= 0 or token_budget < 0 or max_runner_launches < 1:
        raise ValueError("Invalid time or token budget")
    if live == bool(replies_path):
        raise ValueError("Select either explicit live execution or an offline replies file")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if manifest.get("schema") != 2:
        raise ValueError("Expected a v7 manifest with duplicate groups")
    signatures = task_signatures(archive)
    full = inventory(archive, 20)
    verify_split(manifest, set(full))
    if signatures != manifest["signatures"]["dev20"] or any(
        full.get(pid) != row for label in ("dev20_holdout", "dev20_training") for pid, row in manifest[label].items()
    ):
        raise ValueError("Archive does not match the frozen dev20 manifest")
    holdout = manifest["dev20_holdout"]
    chosen = task_ids or list(holdout)
    if len(chosen) != len(set(chosen)) or any(pid not in holdout for pid in chosen):
        raise ValueError("Every requested task must be a unique member of the frozen holdout")
    reply_bytes = replies_path.read_bytes() if replies_path else None
    replies = json.loads(reply_bytes.decode("utf-8-sig")) if reply_bytes is not None else {}
    if not live and set(replies) != set(ARMS):
        raise ValueError("Offline replay needs recordings for all three arms")
    work.mkdir(parents=True, exist_ok=False)
    index = work / "rag-bank.json"
    index.write_bytes(index_path.read_bytes())
    bank = RagBank.load(index)
    verify_bank(bank, manifest)
    (work / "manifest.json").write_bytes(manifest_bytes)
    dataset = work / "holdout"
    _materialize(archive, {pid: holdout[pid] for pid in chosen}, dataset)
    report = {
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "rag_index_sha256": sha256(index.read_bytes()).hexdigest(), "rag_bank_version": bank.bank_version,
        "replies_sha256": sha256(reply_bytes).hexdigest() if reply_bytes is not None else None,
        "mode": "live" if live else "offline_replay", "seed": seed, "seconds_per_task": seconds,
        "token_budget_per_task": token_budget if live else None, "runner_launch_limit_per_task": max_runner_launches,
        "tasks": {}, "order": {},
    }
    captured = {arm: {} for arm in ARMS}
    for position, pid in enumerate(chosen):
        rotation = position % len(ARMS)
        report["order"][pid] = order = ARMS[rotation:] + ARMS[:rotation]
        report["tasks"][pid] = rows = {}
        for arm in order:
            recorded = replies.get(arm, {})
            arm_work = work / arm / pid
            with record_qwen_responses(arm_work / "qwen-responses.jsonl" if live else None):
                result = run_autonomous_pipeline(
                    dataset / pid, arm_work, seconds=seconds, seed=seed,
                    token_budget=token_budget if live else 0, mode="full",
                    rag_index_path=index if arm != "baseline" else None, rag_recipes=arm == "recipes",
                    max_runner_launches=max_runner_launches,
                    bootstrap_replies=recorded.get("bootstrap_replies"), synth_replies=recorded.get("synth_replies"),
                    edge_case_replies=recorded.get("edge_case_replies"),
                )
            rows[arm] = _measure(result, arm, seconds, pid)
            if live:
                collect_replies(arm_work / "qwen-responses.jsonl", pid, captured[arm])
                _atomic_write_json(work / "recorded-replies.json", captured)
            report.setdefault("runner", {key: result["metadata"].get(key) for key in ("commit", "model", "environment")})
            _atomic_write_json(work / "comparison.json", report)
    summary = {}
    for arm in ARMS:
        measurements = [rows[arm] for rows in report["tasks"].values()]
        durations = [row["time_with_budget_if_open"] for row in measurements]
        summary[arm] = {
            "p50_seconds": _quantile(durations, 0.50), "p95_seconds": _quantile(durations, 0.95),
            "tasks_without_confirmation": sum(row["first_confirmed_seconds"] is None for row in measurements),
            **{key: sum(row[key] for row in measurements) for key in (
                "tokens", "qwen_requests", "runner_launches", "versions_executed", "rejected_confirmation_attempts",
                "retrieval_seconds", "recipes_executed", "rounds_with_cards",
            )},
            "confirmed_versions": sum(len(row["confirmed_versions"]) for row in measurements),
        }
    report["summary"] = summary
    baseline = summary["baseline"]
    comparisons = {}
    for arm in ARMS[1:]:
        samples = [rows[arm]["time_with_budget_if_open"] - rows["baseline"]["time_with_budget_if_open"]
                   for rows in report["tasks"].values()]
        result = summary[arm]
        improvement = _quantile(samples, 0.50) < 0 or result["qwen_requests"] < baseline["qwen_requests"]
        exercised = result["recipes_executed"] if arm == "recipes" else result["rounds_with_cards"]
        comparisons[arm] = {
            "paired_p50_delta_seconds": _quantile(samples, 0.50),
            "paired_p95_delta_seconds": _quantile(samples, 0.95),
            "eligible_for_default": live and len(chosen) == len(holdout) and bool(exercised) and improvement
            and result["confirmed_versions"] >= baseline["confirmed_versions"]
            and result["versions_executed"] >= baseline["versions_executed"]
            and result["rejected_confirmation_attempts"] <= baseline["rejected_confirmation_attempts"],
        }
    report["comparisons"] = comparisons
    _atomic_write_json(work / "comparison.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("archive", "manifest", "rag-index", "work", "replies"):
        parser.add_argument(f"--{flag}", type=Path, required=flag != "replies")
    parser.add_argument("--task", action="append")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--seconds", type=float, default=40)
    parser.add_argument("--token-budget", type=int, default=20000)
    parser.add_argument("--runner-launches", type=int, default=1000)
    args = parser.parse_args()
    try:
        run_evaluation(args.archive, args.manifest, args.rag_index, args.work, seconds=args.seconds,
                       token_budget=args.token_budget, seed=args.seed, replies_path=args.replies,
                       task_ids=args.task, live=args.live, max_runner_launches=args.runner_launches)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.work / "comparison.json")


if __name__ == "__main__":
    main()
