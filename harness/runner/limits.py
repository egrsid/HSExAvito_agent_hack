"""Parse CPU and memory limits from problem statement.md files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CPU_LIMIT_S = 2.0
DEFAULT_MEMORY_LIMIT_MIB = 256

_CPU_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*секунд\w*\s+CPU", re.IGNORECASE)
_MEM_RE = re.compile(r"(\d+)\s*МиБ\s+памяти", re.IGNORECASE)


@dataclass(frozen=True)
class ProblemLimits:
    cpu_seconds: float = DEFAULT_CPU_LIMIT_S
    memory_mib: int = DEFAULT_MEMORY_LIMIT_MIB


def parse_problem_limits(problem_dir: Path) -> ProblemLimits:
    """Read CPU and memory limits from problems/<id>/statement.md if available."""
    statement = problem_dir / "statement.md"
    if not statement.is_file():
        return ProblemLimits()

    try:
        head = statement.read_text(encoding="utf-8", errors="replace")[:1024]
    except OSError:
        return ProblemLimits()

    cpu_seconds = DEFAULT_CPU_LIMIT_S
    memory_mib = DEFAULT_MEMORY_LIMIT_MIB

    cpu_match = _CPU_RE.search(head)
    if cpu_match:
        cpu_seconds = float(cpu_match.group(1).replace(",", "."))

    mem_match = _MEM_RE.search(head)
    if mem_match:
        memory_mib = int(mem_match.group(1))

    return ProblemLimits(cpu_seconds=cpu_seconds, memory_mib=memory_mib)
