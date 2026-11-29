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


def build_manifest(dev: Path, dev20: Path, final: Path, seed: int) -> dict:
    development = inventory(dev, 10)
    extended = inventory(dev20, 20)
    open_final = inventory(final, 5)
    known_statements = {task["sha256"]["statement.md"] for task in development.values()}
    eligible = [
        task_id for task_id, task in extended.items()
        if task["sha256"]["statement.md"] not in known_statements
    ]
    if len(eligible) < 7:
        raise ValueError("Fewer than seven dev20 tasks have a distinct statement from dev")
    holdout = set(random.Random(seed).sample(eligible, 7))
    return {
        "schema": 1,
        "seed": seed,
        "archives": {"dev": dev.name, "dev20": dev20.name, "open_final": final.name},
        "dev": development,
        "dev20_training": {key: task for key, task in extended.items() if key not in holdout},
        "dev20_holdout": {key: task for key, task in extended.items() if key in holdout},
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
