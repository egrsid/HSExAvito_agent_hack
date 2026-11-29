"""One-time cached C++ compiler with portable <bits/stdc++.h> fallback."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from harness.runner.executor import CHILD_ENV_KEYS

SHIM_DIR = Path(__file__).resolve().parent / "shim"


@dataclass(frozen=True)
class CompileResult:
    ok: bool
    source_path: Path
    binary_path: Path | None
    command: list[str]
    stderr: str = ""
    cached: bool = False
    elapsed_s: float = 0.0


class CppCompiler:
    """Compiles C++ sources once and caches binaries by content hash."""

    def __init__(
        self,
        cache_dir: Path,
        compiler: str | None = None,
        std: str = "c++20",
    ) -> None:
        self.cache_dir = cache_dir
        self.bin_dir = cache_dir / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.compiler = compiler or self._detect_compiler()
        self.std = std
        self._toolchain_hash = self._toolchain_fingerprint()
        self._session_cache: dict[tuple[Path, str], CompileResult] = {}

    @staticmethod
    def _detect_compiler() -> str:
        for candidate in ("g++", "clang++", "c++"):
            found = shutil.which(candidate)
            if found:
                return candidate
        return "g++"

    def _toolchain_fingerprint(self) -> str:
        executable = Path(shutil.which(self.compiler) or self.compiler).resolve()
        try:
            stat = executable.stat()
            identity = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            identity = None
        payload = (sys.platform, platform.machine(), str(executable), identity, self.std)
        return hashlib.sha256(repr(payload).encode()).hexdigest()[:16]

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.sha256()
        h.update(path.read_bytes())
        return h.hexdigest()[:16]

    def compile(self, source_path: Path, *, deadline: float | None = None) -> CompileResult:
        source_path = source_path.resolve()
        if not source_path.is_file():
            return CompileResult(
                ok=False,
                source_path=source_path,
                binary_path=None,
                command=[],
                stderr=f"Source file not found: {source_path}",
            )

        content_hash = self._file_hash(source_path)
        cache_key = (source_path, content_hash)
        if cache_key in self._session_cache:
            prev = self._session_cache[cache_key]
            if prev.ok and prev.binary_path and prev.binary_path.is_file():
                return CompileResult(
                    ok=True,
                    source_path=source_path,
                    binary_path=prev.binary_path,
                    command=prev.command,
                    stderr=prev.stderr,
                    cached=True,
                    elapsed_s=0.0,
                )
            return prev

        extension = ".exe" if os.name == "nt" else ""
        binary_name = f"{source_path.stem}_{content_hash}_{self._toolchain_hash}{extension}"
        binary_path = self.bin_dir / binary_name

        if binary_path.is_file():
            res = CompileResult(
                ok=True,
                source_path=source_path,
                binary_path=binary_path,
                command=[],
                cached=True,
                elapsed_s=0.0,
            )
            self._session_cache[cache_key] = res
            return res

        # Write to a temp binary and atomically rename to avoid partial binaries.
        tmp_binary = self.bin_dir / f".{binary_name}.tmp.{time.time_ns()}{extension}"
        cmd = [
            self.compiler,
            "-O2",
            f"-std={self.std}",
            "-Wno-narrowing",
            "-idirafter",
            str(SHIM_DIR),
            str(source_path),
            "-o",
            str(tmp_binary),
        ]

        t0 = time.perf_counter()
        timeout = 30.0 if deadline is None else max(0.0, min(30.0, deadline - time.monotonic()))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={key: value for key, value in os.environ.items() if key in CHILD_ENV_KEYS},
                check=False,
            )
        except OSError as exc:
            elapsed = time.perf_counter() - t0
            res = CompileResult(
                ok=False,
                source_path=source_path,
                binary_path=None,
                command=cmd,
                stderr=f"Failed to invoke compiler {self.compiler!r}: {exc}",
                elapsed_s=elapsed,
            )
            self._session_cache[cache_key] = res
            return res
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - t0
            if tmp_binary.exists():
                tmp_binary.unlink(missing_ok=True)
            res = CompileResult(
                ok=False,
                source_path=source_path,
                binary_path=None,
                command=cmd,
                stderr=f"Compilation timed out after {timeout:g}s",
                elapsed_s=elapsed,
            )
            if timeout == 30.0:
                self._session_cache[cache_key] = res
            return res

        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            if tmp_binary.exists():
                tmp_binary.unlink(missing_ok=True)
            res = CompileResult(
                ok=False,
                source_path=source_path,
                binary_path=None,
                command=cmd,
                stderr=proc.stderr.strip(),
                elapsed_s=elapsed,
            )
            self._session_cache[cache_key] = res
            return res

        tmp_binary.replace(binary_path)
        res = CompileResult(
            ok=True,
            source_path=source_path,
            binary_path=binary_path,
            command=cmd,
            stderr=proc.stderr.strip(),
            cached=False,
            elapsed_s=elapsed,
        )
        self._session_cache[cache_key] = res
        return res
