"""Minimal dependency-free client for Qwen/Qwen3-Coder-Next with token usage tracking."""

from __future__ import annotations

import http.client
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic, sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from harness.run_budget import remaining

QWEN_API_URL = "https://hack-contest.hse-hack-club.ru/v1/chat/completions"
QWEN_MODEL = "Qwen/Qwen3-Coder-Next"
_requests = ContextVar("qwen_requests", default=0)
_trace_path = ContextVar("qwen_trace_path", default=None)
_trace_phase = ContextVar("qwen_trace_phase", default=None)


@contextmanager
def record_qwen_responses(path: Path | None):
    token = _trace_path.set(path)
    try:
        yield
    finally:
        _trace_path.reset(token)


@contextmanager
def qwen_recording_phase(phase: str):
    token = _trace_phase.set(phase)
    try:
        yield
    finally:
        _trace_phase.reset(token)


def count_qwen_requests(run):
    @wraps(run)
    def collect(*args, **kwargs):
        token = _requests.set(0)
        try:
            return run(*args, **kwargs)
        finally:
            _requests.reset(token)
    return collect


def qwen_request_count() -> int:
    return _requests.get()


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
    deadline = monotonic() + remaining(timeout)
    if deadline <= monotonic():
        raise ValueError("Qwen request deadline exceeded")
    _requests.set(_requests.get() + 1)
    result: Queue[tuple[dict[str, Any] | None, Exception | None]] = Queue(maxsize=1)

    def fetch() -> None:
        try:
            result.put((_fetch_with_retry(req, deadline), None))
        except Exception as exc:
            result.put((None, exc))

    Thread(target=fetch, daemon=True).start()
    try:
        response, error = result.get(timeout=max(0.0, deadline - monotonic()))
    except Empty as exc:
        raise ValueError("Qwen request deadline exceeded") from exc
    if error is not None:
        raise error
    assert response is not None
    if (trace := _trace_path.get()) is not None:
        labels = {key: user_payload[key] for key in ("problem_id", "target_version") if key in user_payload} if isinstance(user_payload, dict) else {}
        with trace.open("a", encoding="utf-8") as output:
            output.write(json.dumps({**labels, "phase": _trace_phase.get(), "response": response}, ensure_ascii=False) + "\n")
    return response


def _fetch_with_retry(req: Request, deadline: float) -> dict[str, Any]:
    for attempt in range(2):
        timeout = deadline - monotonic()
        if timeout <= 0:
            break
        try:
            with urlopen(req, timeout=timeout) as resp:
                parsed = json.load(resp)
                if not isinstance(parsed, dict):
                    raise ValueError("Qwen returned a non-object response")
                return parsed
        except HTTPError as exc:
            if exc.code < 500 or attempt or deadline - monotonic() <= 1.0:
                raise ValueError(f"Qwen HTTP {exc.code}") from exc
        except (URLError, http.client.HTTPException, OSError) as exc:
            if attempt or deadline - monotonic() <= 1.0:
                raise ValueError(f"Failed to reach Qwen API: {exc}") from exc
        sleep(1.0)
    raise ValueError("Qwen request deadline exceeded")
