"""Очередь, упаковка и отправка подтверждённых конкурсных входов."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from uuid import uuid4
from zipfile import BadZipFile, ZipFile, ZipInfo, ZIP_DEFLATED

from countertests import (
    ROOT, WORK, VERSIONS, VERSION_FILE, Runner, database, digest, save_candidate, solution,
)
from harness.judge_state import (
    CONFIRMED_REJECTIONS, credited_versions, normalize_verdict, store_credited, submission_state,
)

CLIENT = ROOT / "judge_client.py"
LIMIT = 15 * 1024 * 1024
ACCEPTED = {"HACKED", "AC", "ACCEPTED", "CREDITED", "COUNTED", "SOLVED", "OK", "PASSED"}
PENDING = {"PENDING", "QUEUED", "RUNNING", "PROCESSING", "CHECKING", "RECEIVED"}
REPLY_ERRORS = (OSError, ValueError, KeyError, IndexError)


def inspect_payload(name, data):
    if not data or len(data) > LIMIT:
        raise ValueError("Посылка должна быть непустой и не больше 15 МиБ")
    if VERSION_FILE.fullmatch(name):
        return {name[:-3]: digest(data)}
    if not name.endswith(".zip"):
        raise ValueError("Ожидается файл вида 4-1.in или ZIP")
    with ZipFile(io.BytesIO(data)) as archive:
        files = archive.infolist()
        if not 1 <= len(files) <= len(VERSIONS):
            raise ValueError("В ZIP должно быть от 1 до 50 файлов")
        found = {}
        for entry in files:
            if not VERSION_FILE.fullmatch(entry.filename) or not 0 < entry.file_size <= LIMIT:
                raise ValueError(f"Недопустимый файл в ZIP: {entry.filename}")
            version = entry.filename[:-3]
            if version in found:
                raise ValueError(f"Дублируется версия {version}")
            found[version] = digest(archive.read(entry))
    return found


def confirm_first(work, problems, compiler=None):
    directory = problems / "4"
    data = b"2 1\n1 1\n1 2\n"
    runner = Runner(work, compiler=compiler)
    results = [runner.run(solution(directory, name), data) for name in ("4-correct", "4-1")]
    if any(result.issue or result.code != 0 for result in results):
        raise ValueError("Не удалось локально проверить 4-1.in")
    if [result.stdout.split() for result in results] != [[b"2"], [b"1"]]:
        raise ValueError("Не подтвердилось ожидаемое расхождение 2 и 1")
    return save_candidate(work, "4-1", data, "WA", "Эталон: 2. Версия: 1")


def blocked_pairs(db, mode):
    blocked = {}
    rows = db.execute("""
        SELECT f.version, f.candidate_sha256, f.verdict, s.submission_id
        FROM submitted_files f LEFT JOIN submissions s USING(mode, name, sha256)
        WHERE f.mode = ?
    """, (mode,))
    for row in rows:
        pair = row["version"], row["candidate_sha256"]
        state = submission_state(row["verdict"], credited=False, confirmed_rejections=CONFIRMED_REJECTIONS)
        if state == "rejected_by_judge":
            blocked[pair] = "отклонён судьёй"
        elif row["submission_id"]:
            blocked.setdefault(pair, "уже отправлен, проверьте статус посылки")
    return blocked


def candidate_block_reason(version, sha256, credited, blocked):
    if version in credited:
        return "уже зачтён судьёй"
    return blocked.get((version, sha256))


def pack(work, output, paths, limit, *, check_files=None):
    if not output.name.endswith(".zip"):
        raise ValueError("Выходной файл должен иметь расширение .zip")
    with database(work) as db:
        db.execute("BEGIN")
        credited = credited_versions(db)
        blocked = blocked_pairs(db, "live")
        rows = db.execute("SELECT version, sha256, path FROM candidates ORDER BY id").fetchall()
    confirmed = {(row["version"], row["sha256"]) for row in rows}
    if not paths:
        eligible = {}
        for row in rows:
            version = row["version"]
            if not candidate_block_reason(version, row["sha256"], credited, blocked):
                eligible.setdefault(version, []).append(work / row["path"])
        paths = [min(candidates, key=lambda path: path.stat().st_size)
                 for candidates in list(eligible.values())[:limit]]
    buffer = io.BytesIO()
    seen = []
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            if not VERSION_FILE.fullmatch(path.name) or path.name in seen:
                raise ValueError(f"Неверное или повторное имя: {path.name}")
            data = path.read_bytes()
            sha256 = digest(data)
            if (path.stem, sha256) not in confirmed:
                raise ValueError(f"Файл ещё не подтверждён локально: {path}")
            reason = candidate_block_reason(path.stem, sha256, credited, blocked)
            if reason:
                raise ValueError(f"Кандидат для версии {path.stem} {reason}")
            seen.append(path.name)
            archive.writestr(ZipInfo(path.name), data, compress_type=ZIP_DEFLATED)
    data = buffer.getvalue()
    files = inspect_payload(output.name, data)
    if check_files is not None:
        check_files(files)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {"file": str(output), "versions": [name[:-3] for name in seen], "bytes": len(data)}


class Client:
    def __init__(self, path, fixture):
        self.path = path
        self.fixture = json.loads(fixture.read_text(encoding="utf-8-sig")) if fixture else None
        self.mode = "fixture" if fixture else "live"
        self.calls = {}

    def call(self, command, *args):
        if self.mode == "fixture":
            index = self.calls.get(command, 0)
            self.calls[command] = index + 1
            value = self.fixture[command]
            if isinstance(value, list):
                value = value[min(index, len(value) - 1)]
            return value
        if not os.environ.get("HACK_TOKEN"):
            raise ValueError("Для отправки укажите HACK_TOKEN в окружении")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        try:
            result = subprocess.run(
                [sys.executable, "-B", str(self.path), command, *map(str, args)],
                env=env, capture_output=True, timeout=45, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"error": {"code": "CONNECTION_ERROR"}}
        try:
            return json.loads(result.stdout)
        except ValueError as error:
            details = (result.stderr or result.stdout or b"").decode("utf-8", errors="replace").strip()
            suffix = f": {details}" if details else ""
            raise ValueError(f"Клиент не вернул JSON для {command}, код {result.returncode}{suffix}") from error


def status_value(value):
    if not isinstance(value, dict):
        return value
    if value.get("credited") is True or value.get("accepted") is True:
        return "ACCEPTED"
    nested = value.get("submission")
    if isinstance(nested, dict):
        state = status_value(nested)
        if state:
            return state
    return value.get("verdict") or value.get("status") or value.get("state")


def require_reply(value, command):
    if isinstance(value, dict) and value.get("error"):
        error = value["error"]
        code = error.get("code", "UNKNOWN") if isinstance(error, dict) else str(error)
        raise ValueError(f"Клиент вернул ошибку для {command}: {code}")
    return value


def named_verdict(value):
    verdict = status_value(value)
    if isinstance(verdict, list):
        # The judge can include prior attempts in an array for this version.
        states = {normalize_verdict(item) for item in verdict}
        return states.pop() if len(states) == 1 else ""
    return normalize_verdict(verdict)


def version_results(value):
    """Собирает вердикты, если ответ указывает версию по имени или полю."""
    verdicts = {}
    if isinstance(value, dict):
        version = value.get("version") or value.get("filename") or value.get("file_name")
        if version is None:
            problem = value.get("problem_id")
            variant = value.get("variant_id")
            if problem is not None and variant is not None:
                version = f"{problem}-{variant}"
        if isinstance(version, str):
            version = version.removesuffix(".in")
            if version in VERSIONS:
                verdicts[version] = named_verdict(value)
        for key, item in value.items():
            name = key.removesuffix(".in")
            if name in VERSIONS:
                verdicts[name] = "ACCEPTED" if item is True else named_verdict(item)
            if key in {"solved", "accepted", "credited", "solved_versions", "hacked", "completed_versions"}:
                if isinstance(item, list):
                    verdicts.update({x: "ACCEPTED" for x in item if isinstance(x, str) and x in VERSIONS})
            if isinstance(item, (dict, list)):
                verdicts.update(version_results(item))
    elif isinstance(value, list):
        for item in value:
            verdicts.update(version_results(item))
    return verdicts


def progress_credits(response, *, fixture=False):
    if not isinstance(response, dict):
        return set()
    results = response.get("results")
    if isinstance(results, dict):
        credited = set()
        for version, value in results.items():
            history = value if isinstance(value, list) else [value]
            if version in VERSIONS and any(normalize_verdict(verdict) == "HACKED" for verdict in history):
                credited.add(version)
        return credited
    # Older fixtures report completed versions as a top-level list.
    solved = response.get("solved_versions")
    if fixture and "results" not in response and isinstance(solved, list):
        return {version for version in solved if isinstance(version, str) and version in VERSIONS}
    return set()


def reconcile(work, client, submission_id, attempts, interval):
    status = progress = None
    state = ""
    errors = []
    try:
        for index in range(attempts):
            status = require_reply(client.call("status", submission_id), "status")
            state = normalize_verdict(status_value(status))
            if state not in PENDING or index == attempts - 1:
                break
            sleep(interval)
    except REPLY_ERRORS as error:
        errors.append(error)
    try:
        progress = require_reply(client.call("progress"), "progress")
    except REPLY_ERRORS as error:
        errors.append(error)
    individual = version_results(status)
    credited = progress_credits(progress, fixture=client.mode == "fixture")
    if client.mode == "live" and progress is not None:
        store_credited(work, credited)
    with database(work) as db:
        db.execute("BEGIN IMMEDIATE")
        if client.mode == "live":
            credited.update(credited_versions(db))
        rows = db.execute("""
            SELECT f.* FROM submitted_files f JOIN submissions s USING(mode, name, sha256)
            WHERE s.mode = ? AND s.submission_id = ?
        """, (client.mode, submission_id)).fetchall()
        # DONE is an aggregate state. Live rejection codes need a named file.
        aggregate = {"COMPLETED", "DONE", "INVALID_TEST", "NOT_HACKED"}
        fallback = state if len(rows) == 1 and not individual and state not in aggregate else ""
        for row in rows:
            version = row["version"]
            verdict = individual.get(version, fallback)
            previous_state = submission_state(
                row["verdict"], credited=row["verdict"] == "Засчитано", confirmed_rejections=CONFIRMED_REJECTIONS,
            )
            credit_matches_attempt = verdict in ACCEPTED or getattr(client, "strict_attempt_status", False) is not True
            if version in credited and credit_matches_attempt:
                verdict = "Засчитано"
            elif not verdict or previous_state != "unknown":
                continue
            elif verdict in ACCEPTED:
                verdict = "Принято, ждём progress"
            db.execute("""
                UPDATE submitted_files SET verdict = ?
                WHERE mode = ? AND name = ? AND sha256 = ? AND version = ?
            """, (verdict, row["mode"], row["name"], row["sha256"], version))
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ValueError("\n".join(str(error) for error in errors)) from errors[0]
    return {"mode": client.mode, "submission_id": submission_id, "status": status, "progress": progress,
            "credited_versions": [version for version in VERSIONS if version in credited]}


def submit(work, client, path, polls, interval, *, check_files=None):
    data = path.read_bytes()
    files = inspect_payload(path.name, data)
    if check_files is not None:
        check_files(files)
    sha256 = digest(data)
    key = (client.mode, path.name, sha256)
    with database(work) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT retry_key, submission_id FROM submissions WHERE mode = ? AND name = ? AND sha256 = ?",
                         key).fetchone()
        submission_id = row["submission_id"] if row else None
        if not submission_id:
            credited = credited_versions(db) if client.mode == "live" else set()
            blocked = blocked_pairs(db, client.mode)
            for version, candidate_hash in files.items():
                if db.execute("SELECT 1 FROM candidates WHERE version = ? AND sha256 = ?",
                              (version, candidate_hash)).fetchone() is None:
                    raise ValueError(f"Версия {version} ещё не подтверждена локально")
                reason = candidate_block_reason(version, candidate_hash, credited, blocked)
                if reason:
                    raise ValueError(f"Кандидат для версии {version} {reason}")
            retry_key = row["retry_key"] if row else str(uuid4())
            db.execute("INSERT OR IGNORE INTO submissions VALUES (?, ?, ?, ?, NULL)", (*key, retry_key))
            db.executemany("INSERT OR IGNORE INTO submitted_files VALUES (?, ?, ?, ?, ?, NULL)",
                           [(*key, version, file_hash) for version, file_hash in files.items()])
    if not submission_id:
        snapshot = work / "uploads" / sha256 / path.name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.is_file():
            temporary = snapshot.with_name(uuid4().hex + ".tmp")
            temporary.write_bytes(data)
            try:
                temporary.replace(snapshot)
            except PermissionError:
                if not snapshot.is_file():
                    raise
            finally:
                temporary.unlink(missing_ok=True)
        if digest(snapshot.read_bytes()) != sha256:
            raise ValueError("Изменилось содержимое сохранённой посылки")
        for _ in range(2):
            reply = client.call("submit", snapshot, "--key", retry_key)
            error = reply.get("error") if isinstance(reply, dict) else None
            if not isinstance(error, dict) or error.get("code") != "CONNECTION_ERROR":
                break
        if isinstance(reply, dict):
            body = reply.get("submission", reply)
            if isinstance(body, dict):
                submission_id = body.get("submission_id") or body.get("id")
        if not isinstance(submission_id, str) or not submission_id:
            raise ValueError(f"Клиент не вернул ID посылки: {reply}")
        with database(work) as db:
            db.execute("UPDATE submissions SET submission_id = ? WHERE mode = ? AND name = ? AND sha256 = ?",
                       (submission_id, *key))
    return reconcile(work, client, submission_id, polls, interval)


def show(work, client=None):
    response = require_reply(client.call("progress"), "progress") if client else None
    credited = progress_credits(response, fixture=client is not None and client.mode == "fixture")
    if client and client.mode == "live":
        store_credited(work, credited)
    with database(work) as db:
        credited.update(credited_versions(db))
        candidates = list(map(dict, db.execute("SELECT * FROM candidates ORDER BY id")))
        submissions = list(map(dict, db.execute("""
            SELECT f.mode, f.name, f.version, f.verdict, s.submission_id
            FROM submitted_files f JOIN submissions s USING(mode, name, sha256)
            ORDER BY s.rowid, f.version
        """)))
    ready = {row["version"] for row in candidates}
    versions = {}
    for version in VERSIONS:
        if version in credited:
            versions[version] = "Засчитано"
        elif version in ready:
            versions[version] = "Подтверждено локально"
        else:
            versions[version] = "Открыто"
    return {"mode": client.mode if client else "local", "versions": versions, "locally_confirmed": len(ready),
            "credited": sum(state == "Засчитано" for state in versions.values()),
            "candidates": candidates, "attempts": submissions, "progress": response}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("first", "seed"):
        setup = commands.add_parser(name)
        setup.add_argument("--problems", type=Path, default=ROOT / "problems")
        setup.add_argument("--cxx")
    from seed_cases import DEFAULT_LIMIT, DEFAULT_SEED

    setup.add_argument("--seed", type=int, default=DEFAULT_SEED)
    setup.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Число новых входов на профиль")
    packing = commands.add_parser("pack")
    packing.add_argument("output", type=Path)
    packing.add_argument("files", nargs="*", type=Path)
    packing.add_argument("--limit", type=int, default=10)
    sending = commands.add_parser("submit")
    sending.add_argument("file", type=Path)
    checking = commands.add_parser("status")
    checking.add_argument("submission_id")
    progress = commands.add_parser("progress")
    progress.add_argument("--live", action="store_true")
    for command in (sending, checking, progress):
        command.add_argument("--client", type=Path, default=CLIENT)
        command.add_argument("--fixture", type=Path)
    for command in (sending, checking):
        command.add_argument("--polls", type=int, default=5)
        command.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    try:
        if args.command == "first":
            result = {"file": str(confirm_first(args.work, args.problems, args.cxx))}
        elif args.command == "seed":
            from seed_cases import seed
            result = seed(args.problems, args.work, args.cxx, seed_value=args.seed, limit=args.limit)
        elif args.command == "pack":
            if not 1 <= args.limit <= len(VERSIONS):
                raise ValueError("--limit должен быть от 1 до 50")
            result = pack(args.work, args.output, args.files, args.limit)
        elif args.command == "progress":
            client = Client(args.client, args.fixture) if args.live or args.fixture else None
            result = show(args.work, client)
        else:
            if args.polls < 1 or args.interval < 0:
                raise ValueError("Неверный интервал или число проверок")
            client = Client(args.client, args.fixture)
            if args.command == "submit":
                result = submit(args.work, client, args.file, args.polls, args.interval)
            else:
                result = reconcile(args.work, client, args.submission_id, args.polls, args.interval)
    except (OSError, ValueError, BadZipFile, KeyError, IndexError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
