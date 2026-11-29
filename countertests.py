"""Общие функции локального прогона и очереди."""

import ctypes
from contextlib import closing, contextmanager
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
VERSIONS = tuple(f"{task}-{version}" for task in range(1, 11) for version in range(1, 6))
VERSION_FILE = re.compile(r"(10|[1-9])-[1-5]\.in")
SECRETS = {"HACK_TOKEN", "HACK_TOKEN_FILE", "TEAM_API_KEY", "OPENAI_API_KEY"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def database(work):
    work.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(work / "journal.sqlite3", timeout=30)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY,
            version TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            path TEXT NOT NULL,
            kind TEXT NOT NULL,
            evidence TEXT NOT NULL,
            UNIQUE(version, sha256)
        );
        CREATE TABLE IF NOT EXISTS submissions (
            mode TEXT NOT NULL,
            name TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            retry_key TEXT NOT NULL,
            submission_id TEXT,
            PRIMARY KEY(mode, name, sha256)
        );
        CREATE TABLE IF NOT EXISTS submitted_files (
            mode TEXT NOT NULL,
            name TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            version TEXT NOT NULL,
            candidate_sha256 TEXT NOT NULL,
            verdict TEXT,
            PRIMARY KEY(mode, name, sha256, version)
        );
        """)
        yield db


def save_candidate(work, version, data, kind, evidence, *, allowed_versions=VERSIONS):
    if not data or not isinstance(version, str) or not version:
        raise ValueError("Неверная версия или пустой вход")
    if allowed_versions is not None:
        if version not in allowed_versions:
            raise ValueError("Неверная версия или пустой вход")
    elif any(sep in version for sep in ("/", "\\", "\x00")) or version in {".", ".."} or ".." in version:
        raise ValueError("Неверная версия или пустой вход")
    sha256 = digest(data)
    relative = Path("candidates") / sha256 / f"{version}.in"
    path = work / relative
    with database(work) as db:
        db.execute(
            "INSERT OR IGNORE INTO candidates(version, sha256, path, kind, evidence)"
            " VALUES (?, ?, ?, ?, ?)",
            (version, sha256, relative.as_posix(), kind, evidence),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = None
            try:
                with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(data)
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if path.read_bytes() != data:
            raise ValueError(f"Изменилось содержимое {path}")
    return path


@dataclass
class Result:
    stdout: bytes = b""
    stderr: bytes = b""
    code: int | None = None
    user_cpu: float | None = None
    system_cpu: float | None = None
    issue: str | None = None
    status: str | None = None
    wall_timeout_seconds: float | None = None

    @property
    def cpu(self):
        if self.user_cpu is None or self.system_cpu is None:
            return None
        return self.user_cpu + self.system_cpu


def run_process(command, data, timeout, *, cwd=None):
    env = {key: value for key, value in os.environ.items() if key.upper() not in SECRETS}
    if os.name != "nt":
        import resource
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        child = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as error:
        return Result(issue=f"Ошибка запуска: {error}")
    with child:
        issue = None
        try:
            out, err = child.communicate(data, timeout=timeout)
        except subprocess.TimeoutExpired:
            child.kill()
            out, err = child.communicate()
            issue = f"Превышено обычное время прогона ({timeout:g} с)"
        if os.name != "nt":
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            user_cpu = after.ru_utime - before.ru_utime
            system_cpu = after.ru_stime - before.ru_stime
        else:
            from ctypes import wintypes
            times = [wintypes.FILETIME() for _ in range(4)]
            get_times = ctypes.windll.kernel32.GetProcessTimes
            get_times.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            get_times.restype = wintypes.BOOL
            user_cpu = system_cpu = None
            if get_times(int(child._handle), *(ctypes.byref(item) for item in times)):
                system_cpu, user_cpu = [
                    ((item.dwHighDateTime << 32) + item.dwLowDateTime) / 10_000_000
                    for item in times[2:]
                ]
        return Result(out, err, child.returncode, user_cpu, system_cpu, issue)


def solution(directory, version):
    files = [directory / f"{version}{suffix}" for suffix in (".py", ".cpp")]
    found = [file for file in files if file.is_file()]
    if len(found) != 1:
        raise ValueError(f"Ожидается один исходник для {directory / version}")
    return found[0]


class Runner:
    def __init__(self, work, timeout=15, compiler=None):
        self.build = (work / "build").resolve()
        self.timeout = timeout
        compiler = compiler or os.environ.get("CXX")
        if compiler and Path(compiler).is_file():
            self.compiler = [compiler]
        else:
            self.compiler = shlex.split(compiler) if compiler else self.find_compiler()
        self.compiled = {}

    @staticmethod
    def find_compiler():
        for name in ("g++", "clang++", "cl"):
            executable = shutil.which(name)
            if executable:
                return [executable]
        if os.name == "nt":
            installer = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            vswhere = installer / "Microsoft Visual Studio/Installer/vswhere.exe"
            if vswhere.is_file():
                command = [str(vswhere), "-latest", "-products", "*", "-requires",
                           "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                           "-property", "installationPath"]
                probe = run_process(command, b"", 10)
                if probe.code == 0 and probe.stdout.strip():
                    install = Path(os.fsdecode(probe.stdout.strip()))
                    return [str(install / "VC/Auxiliary/Build/vcvars64.bat"), "cl.exe"]
        return []

    def compile(self, source):
        if not self.compiler:
            return None, "Компилятор C++ не найден. Укажите --cxx."
        self.build.mkdir(parents=True, exist_ok=True)
        key = digest(source.read_bytes() + repr(self.compiler).encode())[:16]
        exe = self.build / f"{source.stem}-{key}{'.exe' if os.name == 'nt' else ''}"
        if exe.is_file():
            return exe, None
        with TemporaryDirectory(dir=self.build) as temporary:
            return self.compile_to(source, exe, Path(temporary))

    def compile_to(self, source, exe, temporary):
        output = temporary / exe.name
        compiler = self.compiler[-1].lower()
        if Path(compiler).name in {"cl", "cl.exe"}:
            args = ["/nologo", "/EHsc", "/O2", "/std:c++17", "/FIlimits", "/FIcstdint",
                    f"/Fe:{output}", f"/Fo:{output.with_suffix('.obj')}", str(source.resolve())]
            if len(self.compiler) == 2 and self.compiler[0].endswith(".bat"):
                vcvars = self.compiler[0]
                line = "cl.exe " + subprocess.list2cmdline(args).replace("%", "%%")
                script = f'@echo off\ncall "{vcvars}" >nul\nif errorlevel 1 exit /b 1\n{line}\n'
                (temporary / "build.cmd").write_text(script, encoding="mbcs")
                command = ["cmd.exe", "/d", "/c", "build.cmd"]
            else:
                command = self.compiler + args
        else:
            shim_dir = ROOT / "harness" / "runner" / "shim"
            shim_flags = ["-idirafter", str(shim_dir)] if shim_dir.is_dir() else []
            command = self.compiler + ["-std=c++17", "-O2", "-Wno-narrowing", "-include", "limits",
                                       "-include", "cstdint", *shim_flags, str(source.resolve()), "-o", str(output)]
        result = run_process(command, b"", 60, cwd=temporary)
        if result.code != 0 or result.issue or not output.is_file():
            diagnostics = result.stderr + result.stdout
            try:
                details = diagnostics.decode("utf-8").strip()
            except UnicodeDecodeError:
                encoding = "oem" if os.name == "nt" else "utf-8"
                details = diagnostics.decode(encoding, errors="replace").strip()
            return None, f"Ошибка сборки {source.name}: {result.issue or details}"
        try:
            output.replace(exe)
        except PermissionError:
            if not exe.is_file():
                raise
        return exe, None

    def run(self, source, data):
        if source.suffix == ".py":
            command = [sys.executable, "-I", "-B"]
            command.append(str(source.resolve()))
        else:
            if source not in self.compiled:
                self.compiled[source] = self.compile(source)
            exe, issue = self.compiled[source]
            if issue:
                return Result(issue=issue)
            command = [str(exe)]
        if sys.platform.startswith("linux"):
            from harness.runner import execute_command, parse_problem_limits

            limits = parse_problem_limits(source.parent, contest=True)
            run = execute_command(
                command, data, cpu_limit_s=limits.cpu_seconds, wall_timeout_s=self.timeout,
                memory_limit_mib=limits.memory_mib,
            )
            issue = run.error_message if run.status not in {"OK", "RE"} else None
            return Result(
                run.stdout_bytes, run.stderr_bytes, run.returncode,
                run.user_cpu_s, run.system_cpu_s, issue, run.status, run.wall_timeout_seconds,
            )
        return run_process(command, data, self.timeout)
