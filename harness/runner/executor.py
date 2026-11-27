"""Subprocess execution with exact per-process CPU time measurement via os.wait4."""

from __future__ import annotations

import math
import os
import resource
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

MAX_CAPTURE_BYTES = 20 * 1024 * 1024  # 20 MiB cap for captured stdout/stderr


@dataclass(frozen=True)
class RunResult:
    """Raw execution outcome of a single Python or C++ program on one input."""

    status: str  # "OK", "TLE", "RE", "LAUNCH_ERROR"
    returncode: int | None
    cpu_time_s: float
    wall_time_s: float
    stdout: str
    stderr: str
    signal_num: int | None = None
    error_message: str = ""


def _make_preexec(cpu_cap_seconds: int):
    def _set_limits() -> None:
        # Soft/hard CPU limit slightly above cpu_limit so OS terminates runaway loops cleanly.
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            new_soft = cpu_cap_seconds
            new_hard = cpu_cap_seconds + 1
            if hard != resource.RLIM_INFINITY:
                new_hard = min(new_hard, hard)
                new_soft = min(new_soft, new_hard)
            resource.setrlimit(resource.RLIMIT_CPU, (new_soft, new_hard))
        except (ValueError, OSError):
            pass

    return _set_limits


def execute_command(
    cmd: list[str],
    input_text: str,
    cpu_limit_s: float = 2.0,
    wall_timeout_s: float | None = None,
    cwd: Path | None = None,
) -> RunResult:
    """Run cmd with input_text on stdin and return exact CPU time, wall time, and status."""
    if wall_timeout_s is None:
        wall_timeout_s = max(cpu_limit_s * 3.0 + 1.0, cpu_limit_s + 2.5)

    # Give a small margin to RLIMIT_CPU so we can observe exact cpu_time > cpu_limit_s
    # while still killing infinite loops promptly.
    cpu_cap = max(2, int(math.ceil(cpu_limit_s)) + 1)

    input_bytes = input_text.encode("utf-8")

    with (
        tempfile.TemporaryFile() as fin,
        tempfile.TemporaryFile() as fout,
        tempfile.TemporaryFile() as ferr,
    ):
        fin.write(input_bytes)
        fin.flush()
        fin.seek(0)

        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=fin,
                stdout=fout,
                stderr=ferr,
                cwd=str(cwd) if cwd else None,
                preexec_fn=_make_preexec(cpu_cap),
            )
        except OSError as exc:
            return RunResult(
                status="LAUNCH_ERROR",
                returncode=None,
                cpu_time_s=0.0,
                wall_time_s=time.perf_counter() - t0,
                stdout="",
                stderr="",
                error_message=f"Failed to launch {cmd[0]!r}: {exc}",
            )

        timed_out_event = threading.Event()

        def _kill_on_timeout() -> None:
            timed_out_event.set()
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(wall_timeout_s, _kill_on_timeout)
        timer.daemon = True
        timer.start()

        try:
            _, wait_status, rusage = os.wait4(proc.pid, 0)
        finally:
            timer.cancel()

        wall_time_s = time.perf_counter() - t0
        cpu_time_s = float(rusage.ru_utime + rusage.ru_stime)

        # Inform Popen that the child has been reaped so __del__ won't warn.
        returncode = os.waitstatus_to_exitcode(wait_status)
        proc.returncode = returncode

        sig_num: int | None = None
        if os.WIFSIGNALED(wait_status):
            sig_num = os.WTERMSIG(wait_status)

        fout.seek(0)
        ferr.seek(0)
        stdout_text = fout.read(MAX_CAPTURE_BYTES).decode("utf-8", errors="replace")
        stderr_text = ferr.read(MAX_CAPTURE_BYTES).decode("utf-8", errors="replace")

        is_xcpu = sig_num == signal.SIGXCPU
        if timed_out_event.is_set() or is_xcpu or cpu_time_s > cpu_limit_s:
            reason = (
                f"CPU time {cpu_time_s:.4f}s exceeded limit {cpu_limit_s:.2f}s"
                if cpu_time_s > cpu_limit_s or is_xcpu
                else f"Wall timeout {wall_timeout_s:.2f}s exceeded (CPU {cpu_time_s:.4f}s)"
            )
            return RunResult(
                status="TLE",
                returncode=returncode,
                cpu_time_s=cpu_time_s,
                wall_time_s=wall_time_s,
                stdout=stdout_text,
                stderr=stderr_text,
                signal_num=sig_num,
                error_message=reason,
            )

        if returncode != 0:
            sig_info = f" (signal {sig_num})" if sig_num is not None else ""
            return RunResult(
                status="RE",
                returncode=returncode,
                cpu_time_s=cpu_time_s,
                wall_time_s=wall_time_s,
                stdout=stdout_text,
                stderr=stderr_text,
                signal_num=sig_num,
                error_message=f"Exited with code {returncode}{sig_info}",
            )

        return RunResult(
            status="OK",
            returncode=0,
            cpu_time_s=cpu_time_s,
            wall_time_s=wall_time_s,
            stdout=stdout_text,
            stderr=stderr_text,
            signal_num=None,
            error_message="",
        )


def build_command(source_path: Path, binary_path: Path | None = None) -> list[str]:
    """Return the argv list to execute a Python script or compiled C++ binary."""
    if source_path.suffix == ".py":
        return [sys.executable, str(source_path)]
    if binary_path is not None:
        return [str(binary_path)]
    raise ValueError(f"Missing compiled binary for non-Python source: {source_path}")
