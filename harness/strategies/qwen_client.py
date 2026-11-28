"""Minimal dependency-free client for Qwen/Qwen3-Coder-Next with token usage tracking."""

from __future__ import annotations

import http.client
import json
import os
from dataclasses import dataclass
from time import sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

QWEN_API_URL = "https://hack-contest.hse-hack-club.ru/v1/chat/completions"
QWEN_MODEL = "Qwen/Qwen3-Coder-Next"


@dataclass(frozen=True)
class QwenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "QwenUsage":
        if not isinstance(data, dict):
            return cls()
        pt = int(data.get("prompt_tokens") or 0)
        ct = int(data.get("completion_tokens") or 0)
        tt = int(data.get("total_tokens") or (pt + ct))
        return cls(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt)

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def extract_json_content(raw_reply: dict[str, Any]) -> tuple[dict[str, Any], QwenUsage]:
    """Extract parsed JSON payload and token usage from an OpenAI-compatible reply or raw dict."""
    usage = QwenUsage.from_dict(raw_reply.get("usage") if isinstance(raw_reply, dict) else None)
    if isinstance(raw_reply, dict) and "choices" in raw_reply:
        content = raw_reply["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Expected string message content from Qwen")
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1]).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Fallback: decode first valid JSON object even with surrounding prose or trailing blocks
            start = text.find("{")
            if start == -1:
                raise
            try:
                parsed, _ = json.JSONDecoder().raw_decode(text, start)
            except json.JSONDecodeError:
                end = text.rfind("}")
                if end <= start:
                    raise
                parsed = json.loads(text[start : end + 1])
    else:
        parsed = raw_reply

    if not isinstance(parsed, dict):
        raise ValueError("Parsed Qwen payload must be a JSON object")
    return parsed, usage


def call_qwen(
    system_prompt: str,
    user_payload: str | dict[str, Any],
    *,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Send a chat completion request to Qwen/Qwen3-Coder-Next."""
    key = api_key or os.environ.get("TEAM_API_KEY")
    if not key:
        raise ValueError("TEAM_API_KEY is not set in environment (source .env first)")

    user_content = (
        user_payload
        if isinstance(user_payload, str)
        else json.dumps(user_payload, ensure_ascii=False)
    )
    payload = {
        "model": QWEN_MODEL,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    req = Request(
        QWEN_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    for attempt in range(2):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code >= 500 and attempt == 0:
                sleep(1.0)
                continue
            raise ValueError(f"Qwen HTTP {exc.code}: {body}") from exc
        except (URLError, http.client.HTTPException, OSError) as exc:
            if attempt == 0:
                sleep(1.0)
                continue
            raise ValueError(f"Failed to reach Qwen API: {exc}") from exc
