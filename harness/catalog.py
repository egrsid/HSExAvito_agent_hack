"""Dynamic problem and variant discovery for arbitrary contest/final directories."""

from __future__ import annotations

from pathlib import Path

from harness.runner import ProblemRunner
from harness.runner.runner import SUPPORTED_SUFFIXES


def _is_problem_dir(path: Path) -> bool:
    if not path.is_dir() or path.is_symlink():
        return False
    if (path / "statement.md").is_file() or (path / "profile.json").is_file():
        return True
    pid = path.name
    return any((path / f"{pid}-correct{suffix}").is_file() for suffix in SUPPORTED_SUFFIXES)


def _sort_key(problem_dir: Path) -> tuple[int, int, str]:
    name = problem_dir.name
    if name.isdigit():
        return (0, int(name), name)
    return (1, 0, name)


def discover_catalog(root: Path) -> dict[str, tuple[str, ...]]:
    """Discover task IDs and variant IDs from a single task folder or multi-task root."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Problems root directory not found: {root}")

    if _is_problem_dir(root):
        task_dirs = [root]
    else:
        task_dirs = sorted(
            (child for child in root.iterdir() if _is_problem_dir(child)),
            key=_sort_key,
        )

    catalog: dict[str, tuple[str, ...]] = {}
    for task_dir in task_dirs:
        runner = ProblemRunner(problems_dir=task_dir.parent)
        _, specs = runner.discover_solutions(task_dir.name)
        versions = tuple(spec.version_id for spec in specs)
        if not versions or len(set(versions)) != len(versions):
            raise ValueError(f"Empty or duplicate versions in {task_dir}")
        catalog[task_dir.name] = versions

    if not catalog:
        raise ValueError(f"No valid task directories found in {root}")
    return catalog
