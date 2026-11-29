"""Build a versioned RAG bank from repeated WA on manifest-approved training tasks."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

from harness.confirmation import confirm_with_runner
from harness.runner import ProblemRunner
from harness.strategies.rag import (
    RagCard, family_key, fingerprint, input_shape, recipe_inputs, statement_shingles,
)
from harness.strategies.signals import analyze_variant
from harness.task_profile import build_fallback_profile, load_declarative_profile, self_check


def manifest_digest(manifest: dict) -> str:
    raw = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256(raw).hexdigest()


def task_hashes(task_dir: Path, entry: dict) -> dict[str, str]:
    expected = entry["sha256"]
    actual = {name: sha256((task_dir / name).read_bytes()).hexdigest() for name in expected}
    if actual != expected:
        raise ValueError(f"{task_dir}: task files differ from the evaluation manifest")
    return actual


def build_bank(manifest: dict, roots: dict[str, Path], records: list[dict], cache: Path) -> dict:
    if not records:
        raise ValueError("At least one reviewed training record is required")
    if manifest["schema"] != 1:
        raise ValueError("Unsupported evaluation manifest schema")
    excluded_hashes = {
        digest
        for split in ("dev20_holdout", "open_final")
        for entry in manifest[split].values()
        for digest in entry["sha256"].values()
    }
    result = []
    ids = set()
    for record in records:
        split, pid = record["split"], str(record["task_id"])
        if split not in {"dev", "dev20_training"} or split not in roots or pid not in manifest[split]:
            raise ValueError(f"Task {split}/{pid} is outside the training splits")
        entry = manifest[split][pid]
        version = record["version_id"]
        if version not in entry["versions"]:
            raise ValueError(f"{split}/{pid}: version {version} is outside the manifest")
        task_dir = roots[split] / pid
        hashes = task_hashes(task_dir, entry)
        if excluded_hashes.intersection(hashes.values()):
            raise ValueError(f"{split}/{pid}: files overlap the holdout or final split")

        runner = ProblemRunner(problems_dir=roots[split], cache_dir=cache / split)
        ref, variants = runner.discover_solutions(pid)
        variant = next(spec for spec in variants if spec.version_id == version)
        if ref.source_path.name not in hashes or variant.source_path.name not in hashes:
            raise ValueError(f"{split}/{pid}: selected sources are outside the manifest")
        statement = (task_dir / "statement.md").read_text(encoding="utf-8-sig")
        reference = ref.source_path.read_text(encoding="utf-8-sig")
        source = variant.source_path.read_text(encoding="utf-8-sig")
        suspect = analyze_variant(reference, source, variant.language, statement)
        observed = {signal.code for signal in suspect.signals} - {"SUSPECT_CONSTANTS"}
        chosen = record.get("signals", sorted(observed))
        if not isinstance(chosen, list) or not chosen or not set(chosen).issubset(observed):
            raise ValueError(f"{split}/{version}: no specific static signal for retrieval")
        declarative = load_declarative_profile(task_dir, pid)
        if declarative is None:
            profile, _ = build_fallback_profile(task_dir, pid, problems_root=roots[split])
            if profile.source != "contest":
                raise ValueError(f"{split}/{pid}: a trusted profile is required")
        else:
            profile, controls = declarative
            if self_check(profile, controls):
                raise ValueError(f"{split}/{pid}: profile self-check failed")
        shape = input_shape(profile.schema)
        if shape == "unknown":
            raise ValueError(f"{split}/{pid}: a declarative input shape is required")

        card_id = record["id"]
        family = record["family"]
        hint = record["hint"].strip()
        recipe = record.get("recipe")
        if not card_id or card_id in ids or not family_key(family) or not hint:
            raise ValueError(f"Missing card fields or duplicate ID: {card_id!r}")
        data = Path(record["input"]).read_bytes()
        if recipe is not None and not any(
            data.split() == candidate.split() for candidate in recipe_inputs(recipe, profile.schema)
        ):
            raise ValueError(f"{card_id}: recipe does not generate the evidence input")
        repeated = confirm_with_runner(
            runner, profile, data, version, "WA", deadline=monotonic() + 15, max_trials=0,
        )
        if repeated.data is None:
            raise ValueError(f"{card_id}: {repeated.reason}")
        card = RagCard(
            card_id, family, shape, tuple(sorted(set(chosen))), hint,
            fingerprint(statement), fingerprint(reference), recipe, statement_shingles(statement),
        )
        result.append({
            "card": {**asdict(card), "statement_shingles": sorted(card.statement_shingles)},
            "evidence": {
                "split": split, "task_id": pid, "version_id": version, "verdict": "WA",
                "input_sha256": sha256(data).hexdigest(), "source_sha256": hashes,
                "replays": repeated.attempts,
            },
        })
        ids.add(card_id)
    return {
        "schema": 1, "manifest_sha256": manifest_digest(manifest),
        "cards": sorted(result, key=lambda entry: entry["card"]["id"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "dev", "dev20", "records", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        bank = build_bank(
            json.loads(args.manifest.read_text(encoding="utf-8-sig")),
            {"dev": args.dev, "dev20_training": args.dev20},
            json.loads(args.records.read_text(encoding="utf-8-sig")),
            args.cache,
        )
        with args.output.open("x", encoding="utf-8") as output:
            output.write(json.dumps(bank, ensure_ascii=False, indent=2) + "\n")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
