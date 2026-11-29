"""Sandboxed subprocess worker for LLM-synthesized validators, checkers, and generators."""

from __future__ import annotations

import ast
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Literal

from harness.run_budget import remaining

if os.name == "posix":
    import resource

BLOCKED_MODULES = frozenset(
    {
        "builtins",
        "ctypes",
        "fcntl",
        "ftplib",
        "glob",
        "http",
        "importlib",
        "multiprocessing",
        "os",
        "pathlib",
        "pty",
        "resource",
        "shutil",
        "signal",
        "socket",
        "sqlite3",
        "subprocess",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)
BLOCKED_CALLS = frozenset({"open", "exec", "eval", "compile", "__import__", "breakpoint", "input"})
SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE")

_WORKER_BOOTSTRAP = r"""
import json, sys
req = json.loads(sys.stdin.read())
source = req["source"]
entrypoint = req["entrypoint"]
payload = req["payload"]
ns = {}
try:
    exec(compile(source, "<generated>", "exec"), ns, ns)
    fn_name = "validate_input" if entrypoint == "validate_batch" else entrypoint
    fn = ns[fn_name]
    if entrypoint == "validate_input":
        try:
            result = fn(payload["input"])
        except (ValueError, AssertionError) as exc:
            val = {"valid": False, "reason": str(exc) or type(exc).__name__}
        else:
            if result is not None and type(result) is not bool:
                raise TypeError("validate_input must return None or bool")
            val = {"valid": result is not False}
    elif entrypoint == "validate_batch":
        # Reuse user-defined validate_input across a whole batch in a single subprocess spawn.
        results = []
        for item in payload["inputs"]:
            try:
                result = fn(item)
            except (ValueError, AssertionError) as exc:
                results.append({"valid": False, "reason": str(exc) or type(exc).__name__})
            else:
                if result is not None and type(result) is not bool:
                    results.append({"valid": False, "reason": "validate_input must return None or bool"})
                else:
                    results.append({"valid": result is not False, "reason": ""})
        val = {"results": results}
    elif entrypoint == "check_output":
        res = fn(payload["input"], payload["expected"], payload["candidate"])
        if isinstance(res, dict):
            val = res
        elif isinstance(res, tuple) and len(res) == 2 and type(res[0]) is bool:
            val = {"ok": res[0], "reason": str(res[1])}
        elif type(res) is bool:
            val = {"ok": res, "reason": ""}
        else:
            raise TypeError("check_output must return a bool or (bool, reason)")
    elif entrypoint == "generate":
        import random
        rng = random.Random(int(payload.get("seed", 27)))
        res = fn(rng)
        if isinstance(res, str):
            raw_cases = [res]
        else:
            raw_cases = [
                "\n".join(map(str, item)) if isinstance(item, (list, tuple)) else str(item)
                for item in res
            ]
        val = {"cases": raw_cases}
    else:
        raise ValueError(f"Unknown entrypoint: {entrypoint}")
    sys.stdout.write(json.dumps({"ok": True, "value": val}, ensure_ascii=False))
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
"""


@dataclass(frozen=True)
class GeneratedProgram:
    source: str
    entrypoint: Literal["generate", "validate_input", "validate_batch", "check_output"]


def validate_program_ast(program: GeneratedProgram) -> None:
    """Reject dangerous imports/builtins and confirm entrypoint definition before running."""
    try:
        tree = ast.parse(program.source)
    except SyntaxError as exc:
        raise ValueError(f"Generated code syntax error: {exc}") from exc

    expected_fn = "validate_input" if program.entrypoint == "validate_batch" else program.entrypoint
    has_entrypoint = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == expected_fn:
            has_entrypoint = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in BLOCKED_MODULES:
                    raise ValueError(f"Blocked import in generated code: {root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in BLOCKED_MODULES:
                raise ValueError(f"Blocked import in generated code: {root}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                raise ValueError(f"Blocked call in generated code: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in {"__name__", "__doc__"}:
                raise ValueError(f"Blocked dunder attribute access: {node.attr}")

    if not has_entrypoint:
        raise ValueError(f"Generated code does not define function {program.entrypoint!r}")


class IsolatedWorker:
    """Executes GeneratedProgram in an isolated, secret-free Python subprocess."""

    def __init__(self, *, memory_limit_mib: int = 256) -> None:
        self.memory_limit_mib = memory_limit_mib

    def run(
        self,
        program: GeneratedProgram,
        payload: dict[str, Any],
        *,
        timeout_s: float = 2.0,
        max_output_bytes: int = 4_000_000,
    ) -> dict[str, Any]:
        timeout_s = remaining(timeout_s)
        if timeout_s <= 0:
            return {"ok": False, "error": "round deadline exceeded before worker startup"}
        try:
            validate_program_ast(program)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        env = {k: v for k, v in os.environ.items() if k in SAFE_ENV_KEYS}
        env["PYTHONIOENCODING"] = "utf-8"
        request_bytes = json.dumps(
            {
                "source": program.source,
                "entrypoint": program.entrypoint,
                "payload": payload,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        def preexec() -> None:
            if os.name != "posix":
                return
            cpu_cap = max(1, math.ceil(timeout_s) + 1)
            _, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
            if hard_cpu == resource.RLIM_INFINITY or hard_cpu >= cpu_cap:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_cap, cpu_cap))
            if sys.platform.startswith("linux") and self.memory_limit_mib:
                mem = self.memory_limit_mib * 1024 * 1024
                _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
                if hard_as == resource.RLIM_INFINITY or hard_as >= mem:
                    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_output_bytes, max_output_bytes))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", _WORKER_BOOTSTRAP],
                cwd=tmpdir,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=(os.name == "posix"),
                preexec_fn=preexec if os.name == "posix" else None,
            )

            timed_out = False

            def kill_group() -> None:
                nonlocal timed_out
                timed_out = True
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass

            timer = threading.Timer(remaining(timeout_s), kill_group)
            timer.daemon = True
            timer.start()
            try:
                stdout, stderr = proc.communicate(request_bytes)
            finally:
                timer.cancel()
                timer.join()

        if timed_out:
            return {"ok": False, "error": f"timeout after {timeout_s:g}s"}
        if len(stdout) > max_output_bytes or len(stderr) > max_output_bytes:
            return {"ok": False, "error": "output byte limit exceeded"}
        if proc.returncode != 0 and not stdout.strip():
            err_msg = stderr.decode("utf-8", errors="replace").strip()[:300]
            return {"ok": False, "error": err_msg or f"worker exited with code {proc.returncode}"}
        try:
            parsed = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {"ok": False, "error": f"invalid worker JSON: {exc}"}
        if not isinstance(parsed, dict):
            return {"ok": False, "error": "worker response must be a JSON object"}
        return parsed


def checked_call(
    worker: IsolatedWorker,
    program: GeneratedProgram,
    payload: dict[str, Any],
    *,
    timeout_s: float = 2.0,
    max_output_bytes: int = 4_000_000,
) -> dict[str, Any]:
    """Run an isolated worker and raise ValueError unless a valid value dict is returned."""
    result = worker.run(program, payload, timeout_s=timeout_s, max_output_bytes=max_output_bytes)
    if result.get("ok") is not True or not isinstance(result.get("value"), dict):
        reason = result.get("error") or "invalid result"
        raise ValueError(f"isolated worker failed: {reason}")
    return result["value"]
