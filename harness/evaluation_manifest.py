"""Freeze the development, holdout and open-final task sets from trusted ZIP files."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from harness.runner.runner import SUPPORTED_SUFFIXES


def inventory(archive: Path, expected_count: int) -> dict:
    tasks: dict[str, dict[str, str]] = {}
    with ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            path = PurePosixPath(entry.filename)
            task_id = path.parent.name
            if not task_id.isascii() or not task_id.isdecimal():
                continue
            if path.name != "statement.md" and path.suffix not in SUPPORTED_SUFFIXES:
                continue
            files = tasks.setdefault(task_id, {})
            if path.name in files:
                raise ValueError(f"{archive.name}: duplicate file {task_id}/{path.name}")
            files[path.name] = hashlib.sha256(bundle.read(entry)).hexdigest()

    if len(tasks) != expected_count:
        raise ValueError(f"{archive.name}: expected {expected_count} tasks, got {len(tasks)}")

    result = {}
    for task_id in sorted(tasks, key=int):
        files = tasks[task_id]
        versions = {f"{task_id}-{number}" for number in range(1, 6)}
        sources = [PurePosixPath(name).stem for name in files if name != "statement.md"]
        if "statement.md" not in files or sorted(sources) != sorted(versions | {f"{task_id}-correct"}):
            raise ValueError(f"{archive.name}: task {task_id} needs a statement, a reference and versions 1–5")
        result[task_id] = {
            "versions": sorted(versions),
            "sha256": dict(sorted(files.items())),
        }
    return result


def task_signatures(archive: Path) -> dict[str, dict[str, str]]:
    signatures: dict[str, dict[str, str]] = {}
    with ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            path = PurePosixPath(entry.filename)
            task_id = path.parent.name
            if not task_id.isascii() or not task_id.isdecimal():
                continue
            if path.name == "statement.md":
                text = bundle.read(entry).decode("utf-8-sig")
                signatures.setdefault(task_id, {}).update({
                    "statement": hashlib.sha256(text.encode()).hexdigest(),
                    "normalized_statement": hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest(),
                })
            elif path.stem == f"{task_id}-correct" and path.suffix in SUPPORTED_SUFFIXES:
                lines = bundle.read(entry).decode("utf-8-sig").splitlines()
                normalized = "\n".join(line.strip() for line in lines if line.strip())
                signatures.setdefault(task_id, {})["reference"] = hashlib.sha256(normalized.encode()).hexdigest()
    return signatures


def _group_tasks(signatures: dict[str, dict[str, dict[str, str]]]) -> list[list[tuple[str, str]]]:
    groups: list[list[tuple[str, str]]] = []
    for source, tasks in signatures.items():
        for task_id, sig in tasks.items():
            node = (source, task_id)
            matching = [group for group in groups if any(
                any(sig.get(key) and sig[key] == signatures[label][other].get(key)
                    for key in ("normalized_statement", "reference")) for label, other in group
            )]
            merged = [node]
            for group in matching:
                groups.remove(group)
                merged.extend(group)
            groups.append(sorted(merged))
    return groups


def build_manifest(dev: Path, dev20: Path, final: Path, seed: int) -> dict:
    development = inventory(dev, 10)
    extended = inventory(dev20, 20)
    open_final = inventory(final, 5)
    signatures = {key: task_signatures(path) for key, path in (("dev", dev), ("dev20", dev20), ("final", final))}
    groups = _group_tasks(signatures)
    eligible, dev_excluded, extended_excluded = [], set(), set()
    for group in groups:
        sources = {source for source, _ in group}
        if "final" in sources:
            dev_excluded.update(task for source, task in group if source == "dev")
            extended_excluded.update(task for source, task in group if source == "dev20")
        elif sources == {"dev20"}:
            eligible.append([task for _, task in group])
    random.Random(seed).shuffle(eligible)
    combinations = {0: []}
    for group in eligible:
        for size, chosen in tuple(combinations.items()):
            if size + len(group) <= 7:
                combinations.setdefault(size + len(group), chosen + group)
    if 7 not in combinations:
        raise ValueError("Cannot select seven holdout tasks without splitting duplicate groups")
    holdout = set(combinations[7])
    return {
        "schema": 2,
        "seed": seed,
        "archives": {"dev": dev.name, "dev20": dev20.name, "open_final": final.name},
        "dev": development,
        "dev_excluded": sorted(dev_excluded),
        "dev20_training": {key: task for key, task in extended.items() if key not in holdout | extended_excluded},
        "dev20_holdout": {key: task for key, task in extended.items() if key in holdout},
        "dev20_excluded": sorted(extended_excluded),
        "signatures": signatures,
        "task_groups": groups,
        "open_final": open_final,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "dev20", "final", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()
    try:
        manifest = build_manifest(args.dev, args.dev20, args.final, args.seed)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(manifest, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
