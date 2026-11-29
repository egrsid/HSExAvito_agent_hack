"""Subprocess execution with per-process CPU accounting via wait4."""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

if os.name == "posix":
    import resource

MAX_CAPTURE_BYTES = 20 * 1024 * 1024
CHILD_ENV_KEYS = {"PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR"}
if os.name == "nt":
    CHILD_ENV_KEYS.update({"SYSTEMROOT", "WINDIR", "TEMP", "TMP"})


@dataclass(frozen=True)
class RunResult:
    """Raw execution outcome of a single Python or C++ program on one input."""

    status: str
    returncode: int | None
    cpu_time_s: float
    wall_time_s: float
    stdout: str
    stderr: str
    signal_num: int | None = None
    error_message: str = ""
    wall_timeout_seconds: float | None = None
    user_cpu_s: float = 0.0
    system_cpu_s: float = 0.0
    stdout_bytes: bytes = b""
    stderr_bytes: bytes = b""
    peak_rss_kib: int | None = None


def _make_preexec(cpu_cap_seconds: int, memory_bytes: int | None):
    def _set_limits() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        new_hard = cpu_cap_seconds + 1
        if hard != resource.RLIM_INFINITY:
            if hard < new_hard:
                raise ValueError("inherited hard CPU limit is too low for calibration")
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_cap_seconds, new_hard))

        if memory_bytes is not None:
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard != resource.RLIM_INFINITY and hard < memory_bytes:
                raise ValueError("inherited address-space limit is below the problem limit")
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))

        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_CAPTURE_BYTES, MAX_CAPTURE_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return _set_limits


def _kill_process_group(pid: int) -> bool:
    try:
        os.killpg(pid, signal.SIGKILL)
        return True
    except ProcessLookupError:
        return False


def _memory_failure(stderr: str) -> bool:
    return any(
        marker in stderr
        for marker in (
            "MemoryError",
            "std::bad_alloc",
            "Cannot allocate memory",
            "failed to map segment from shared object",
        )
    )


def _execute_windows(cmd, input_bytes, cwd, env, wall_timeout, deadline) -> RunResult:
    started = time.monotonic()
    with (
        tempfile.TemporaryFile() as fin,
        tempfile.TemporaryFile() as fout,
        tempfile.TemporaryFile() as ferr,
    ):
        fin.write(input_bytes)
        fin.seek(0)
        code = None
        try:
            remaining = deadline - time.monotonic() if deadline is not None else math.inf
            if remaining <= 0:
                return RunResult("SKIPPED_BUDGET", None, 0.0, time.monotonic() - started, "", "",
                                 error_message="Overall execution budget expired")
            budget_limited = remaining <= wall_timeout
            proc = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=ferr, cwd=cwd,
                                  env=env, timeout=min(wall_timeout, remaining), check=False)
        except subprocess.TimeoutExpired:
            status = "SKIPPED_BUDGET" if budget_limited else "TLE"
            reason = "Overall execution budget expired" if budget_limited else "Windows wall-clock timeout"
        except OSError as exc:
            status, reason = "LAUNCH_ERROR", f"Failed to launch {cmd[0]!r}: {exc}"
        else:
            code = proc.returncode
            status, reason = ("OK", "") if code == 0 else ("RE", f"Exited with code {code}")
        fout.seek(0)
        ferr.seek(0)
        stdout = fout.read(MAX_CAPTURE_BYTES)
        stderr = ferr.read(MAX_CAPTURE_BYTES)
    if status in {"OK", "RE"} and MAX_CAPTURE_BYTES in {len(stdout), len(stderr)}:
        status, reason = "OUTPUT_LIMIT", "Output reached local capture limit"
    return RunResult(
        status, code, 0.0, time.monotonic() - started,
        stdout.decode("utf-8", errors="replace"), stderr.decode("utf-8", errors="replace"),
        error_message=reason, stdout_bytes=stdout, stderr_bytes=stderr,
    )


def execute_command(
    cmd: list[str],
    input_text: str | bytes,
    cpu_limit_s: float = 2.0,
    wall_timeout_s: float | None = None,
    cwd: Path | None = None,
    *,
    memory_limit_mib: int | None = None,
    deadline: float | None = None,
) -> RunResult:
    """Run cmd on stdin, optionally capped by a monotonic overall deadline."""
    if wall_timeout_s is None:
        wall_timeout_s = max(cpu_limit_s * 3.0 + 1.0, cpu_limit_s + 2.5)
    if deadline is not None and deadline <= time.monotonic():
        return RunResult("SKIPPED_BUDGET", None, 0.0, 0.0, "", "",
                         error_message="Overall execution budget expired")

    # RLIMIT_CPU is integral. Allow enough measured CPU to confirm the calibration margin.
    cpu_cap = math.floor(1.8 * cpu_limit_s) + 1
    memory_bytes = None
    if sys.platform.startswith("linux") and memory_limit_mib is not None:
        memory_bytes = memory_limit_mib * 1024 * 1024
    input_bytes = input_text.encode("utf-8") if isinstance(input_text, str) else input_text
    env = {key: value for key, value in os.environ.items() if key in CHILD_ENV_KEYS}
    env.update(PYTHONINTMAXSTRDIGITS="0", LANG="C.UTF-8")
    if os.name == "nt":
        return _execute_windows(cmd, input_bytes, cwd, env, wall_timeout_s, deadline)

    with (
        tempfile.TemporaryFile() as fin,
        tempfile.TemporaryFile() as fout,
        tempfile.TemporaryFile() as ferr,
    ):
        fin.write(input_bytes)
        fin.seek(0)

        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=fin,
                stdout=fout,
                stderr=ferr,
                cwd=cwd,
                env=env,
                start_new_session=True,
                preexec_fn=_make_preexec(cpu_cap, memory_bytes),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return RunResult(
                "LAUNCH_ERROR", None, 0.0, time.monotonic() - t0, "", "",
                error_message=f"Failed to launch {cmd[0]!r}: {exc}",
            )

        wall_deadline = t0 + wall_timeout_s
        budget_limited = deadline is not None and deadline <= wall_deadline
        stop_at = deadline if budget_limited else wall_deadline
        stopped_at = None

        def kill_group_on_timeout() -> None:
            nonlocal stopped_at
            if _kill_process_group(proc.pid):
                stopped_at = time.monotonic()

        timer = threading.Timer(max(0.0, stop_at - time.monotonic()), kill_group_on_timeout)
        timer.daemon = True
        timer.start()
        wait_before_reap = hasattr(os, "waitid")
        wait_status = None
        try:
            if wait_before_reap:
                os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            else:
                _, wait_status, rusage = os.wait4(proc.pid, 0)
        finally:
            timer.cancel()
            timer.join()
            if wait_before_reap:
                # Hold the leader's PID until cleanup, even when SIGXCPU or a normal exit
                # ended the leader sooner than the wall timer.
                _kill_process_group(proc.pid)
                _, wait_status, rusage = os.wait4(proc.pid, 0)
            if wait_status is not None:
                proc.returncode = os.waitstatus_to_exitcode(wait_status)

        wall_time = time.monotonic() - t0
        cpu_time = rusage.ru_utime + rusage.ru_stime
        returncode = proc.returncode
        sig_num = os.WTERMSIG(wait_status) if os.WIFSIGNALED(wait_status) else None
        fout.seek(0)
        ferr.seek(0)
        stdout = fout.read(MAX_CAPTURE_BYTES)
        stderr = ferr.read(MAX_CAPTURE_BYTES)
        stdout_text = stdout.decode("utf-8", errors="replace")
        stderr_text = stderr.decode("utf-8", errors="replace")

        wall_timeout = None
        if stopped_at is not None and sig_num == signal.SIGKILL:
            if budget_limited:
                status, reason = "SKIPPED_BUDGET", "Overall execution budget expired"
            else:
                wall_timeout = stopped_at - t0
                status, reason = "TLE", f"Wall timeout after {wall_timeout:.4f}s (CPU {cpu_time:.4f}s)"
        elif sig_num == signal.SIGXFSZ or len(stdout) == MAX_CAPTURE_BYTES or len(stderr) == MAX_CAPTURE_BYTES:
            status, reason = "OUTPUT_LIMIT", "Output reached local capture limit"
        elif returncode != 0 and memory_bytes is not None and _memory_failure(stderr_text):
            status, reason = "MLE", f"Memory allocation failed under {memory_limit_mib} MiB limit"
        elif sig_num == signal.SIGKILL and cpu_time < cpu_cap:
            status, reason = "ENVIRONMENT_ERROR", "Unexpected SIGKILL before local limits"
        elif cpu_time > cpu_limit_s or sig_num == signal.SIGXCPU:
            status, reason = "TLE", f"CPU time {cpu_time:.4f}s exceeded limit {cpu_limit_s:.2f}s"
        elif returncode != 0:
            status, reason = "RE", f"Exited with code {returncode}"
        else:
            status, reason = "OK", ""

        return RunResult(
            status, returncode, cpu_time, wall_time, stdout_text, stderr_text,
            sig_num, reason, wall_timeout, rusage.ru_utime, rusage.ru_stime, stdout, stderr,
            peak_rss_kib=rusage.ru_maxrss if sys.platform.startswith("linux") else None,
        )


def build_command(source_path: Path, binary_path: Path | None = None) -> list[str]:
    """Return the argv list to execute a Python script or compiled C++ binary."""
    if source_path.suffix == ".py":
        return [sys.executable, "-B", str(source_path.resolve())]
    if binary_path is not None:
        return [str(binary_path.resolve())]
    raise ValueError(f"Missing compiled binary for non-Python source: {source_path}")
