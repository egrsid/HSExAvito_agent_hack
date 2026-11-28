"""Token budget accounting enforcing hackathon hourly and stage quotas."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from harness.strategies.qwen_client import QwenUsage


@dataclass(frozen=True)
class TokenReservation:
    estimated_input: int
    max_output: int


def estimate_tokens(payload: str | dict[str, Any]) -> int:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return max(1, len(text) // 3)


class TokenBudget:
    """Tracks prompt/output token usage with conservative reservation on unknown provider usage."""

    def __init__(
        self,
        *,
        total_limit: int | None = None,
        hourly_input_limit: int = 100_000,
        hourly_output_limit: int = 500_000,
        stage_input_limit: int = 2_000_000,
        stage_output_limit: int = 1_000_000,
    ) -> None:
        self.total_limit = total_limit
        self.hourly_input_limit = hourly_input_limit
        self.hourly_output_limit = hourly_output_limit
        self.stage_input_limit = stage_input_limit
        self.stage_output_limit = stage_output_limit
        self.committed_input = 0
        self.committed_output = 0
        self.reserved_input = 0
        self.reserved_output = 0
        self.calls = 0

    @property
    def effective_input(self) -> int:
        return self.committed_input + self.reserved_input

    @property
    def effective_output(self) -> int:
        return self.committed_output + self.reserved_output

    @property
    def effective_total(self) -> int:
        return self.effective_input + self.effective_output

    def can_afford(self, estimated_input: int, max_output: int) -> bool:
        next_in = self.effective_input + max(0, estimated_input)
        next_out = self.effective_output + max(0, max_output)
        if next_in > self.hourly_input_limit or next_in > self.stage_input_limit:
            return False
        if next_out > self.hourly_output_limit or next_out > self.stage_output_limit:
            return False
        if self.total_limit is not None and (next_in + next_out) > self.total_limit:
            return False
        return True

    def reserve(self, estimated_input: int, max_output: int) -> TokenReservation | None:
        est_in = max(1, int(estimated_input))
        max_out = max(1, int(max_output))
        if not self.can_afford(est_in, max_out):
            return None
        self.reserved_input += est_in
        self.reserved_output += max_out
        return TokenReservation(estimated_input=est_in, max_output=max_out)

    def reconcile(self, reservation: TokenReservation, usage: QwenUsage | None) -> None:
        self.reserved_input = max(0, self.reserved_input - reservation.estimated_input)
        self.reserved_output = max(0, self.reserved_output - reservation.max_output)
        self.calls += 1
        if usage is not None and (usage.prompt_tokens > 0 or usage.completion_tokens > 0):
            self.committed_input += usage.prompt_tokens
            self.committed_output += usage.completion_tokens
        else:
            # Keep conservative reservation committed when usage metadata is missing.
            self.committed_input += reservation.estimated_input
            self.committed_output += reservation.max_output

    def to_dict(self) -> dict[str, int | None]:
        return {
            "calls": self.calls,
            "committed_input_tokens": self.committed_input,
            "committed_output_tokens": self.committed_output,
            "committed_total_tokens": self.committed_input + self.committed_output,
            "total_limit": self.total_limit,
            "hourly_input_limit": self.hourly_input_limit,
            "hourly_output_limit": self.hourly_output_limit,
        }
