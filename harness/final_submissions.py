"""Register, replay and submit confirmed cases for the fingerprinted open final."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile, ZipFile

from countertests import WORK, database, digest, save_candidate
from harness.confirmation import confirm_with_runner
from harness.evaluation_manifest import inventory
from harness.final_profiles import load_final_profile
from harness.judge_state import (
    credited_versions, final_progress_snapshot, read_final_progress, save_final_progress,
)
from harness.runner import ProblemRunner
from harness.task_profile import extract_samples
from submit_tests import (
    CLIENT, LIMIT, Client, blocked_pairs, candidate_block_reason, inspect_payload, pack,
    reconcile, require_reply, submit,
)


class FinalJournal:
    def __init__(self, work: Path, archive: Path, manifest: Path | None = None):
        self.archive = archive
        self.tasks = inventory(archive, 5)
        if set(self.tasks) != {"1", "2", "3", "4", "5"}:
            raise ValueError("Expected the five open-final task IDs, 1–5")
        if manifest is not None:
            expected = json.loads(manifest.read_text(encoding="utf-8-sig"))
            if not isinstance(expected, dict) or expected.get("open_final") != self.tasks:
                raise ValueError("Final archive does not match the evaluation manifest")
        self.fingerprint = sha256(json.dumps(self.tasks, sort_keys=True).encode()).hexdigest()
        self.versions = tuple(version for task in self.tasks.values() for version in task["versions"])
        # Candidate directories already contain a full input hash. Keep Windows paths short.
        self.work = (work / "open-final" / self.fingerprint[:20]).resolve()
        if os.name == "nt" and len(str(self.work)) > 120:
            path = str(self.work)
            self.work = Path("\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path)
        with database(self.work) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS final_scope(
                    id INTEGER PRIMARY KEY CHECK(id = 1), sha256 TEXT NOT NULL
                )
            """)
            db.execute("INSERT OR IGNORE INTO final_scope VALUES (1, ?)", (self.fingerprint,))
            if db.execute("SELECT sha256 FROM final_scope WHERE id = 1").fetchone()[0] != self.fingerprint:
                raise ValueError("Final journal belongs to a different archive")

    def confirmed_rows(self) -> dict[tuple[str, str], dict]:
        with database(self.work) as db:
            rows = db.execute("SELECT * FROM candidates ORDER BY id").fetchall()
        result = {}
        for row in rows:
            try:
                evidence = json.loads(row["evidence"])
            except ValueError:
                continue
            if (isinstance(evidence, dict)
                    and evidence.get("dataset_sha256") == self.fingerprint
                    and evidence.get("version") == row["version"]
                    and evidence.get("sha256") == row["sha256"]
                    and evidence.get("verdict") == row["kind"]
                    and evidence.get("confirmed") is True):
                result[row["version"], row["sha256"]] = dict(row)
        return result

    def check_confirmed(self, files: dict[str, str]) -> None:
        confirmed = self.confirmed_rows()
        for version, file_hash in files.items():
            if version not in self.versions or (version, file_hash) not in confirmed:
                raise ValueError(f"{version}: input has no matching confirmation in this final journal")

    def build_package(self, output: Path, files: list[Path], limit: int) -> dict:
        rows = self.confirmed_rows()
        if not files:
            eligible = {}
            with database(self.work) as db:
                credited = credited_versions(db)
                blocked = blocked_pairs(db, "live")
            for (version, file_hash), row in rows.items():
                if not candidate_block_reason(version, file_hash, credited, blocked):
                    path = self.work / row["path"]
                    if not path.is_file() or digest(path.read_bytes()) != file_hash:
                        raise ValueError(f"{version}: recorded candidate is missing or has changed")
                    previous = eligible.get(version)
                    if previous is None or path.stat().st_size < previous.stat().st_size:
                        eligible[version] = path
            files = list(eligible.values())[:limit]
        if not files:
            raise ValueError("No confirmed, open versions to package")
        if len(files) > limit:
            raise ValueError(f"Package exceeds --limit {limit}")
        return pack(self.work, output, files, limit, check_files=self.check_confirmed)

    def check_submission_id(self, client: Client, submission_id: str) -> None:
        with database(self.work) as db:
            found = db.execute("SELECT 1 FROM submissions WHERE mode = ? AND submission_id = ?",
                               (client.mode, submission_id)).fetchone()
        if found is None:
            raise ValueError(f"Submission {submission_id} is not recorded in this final journal")

    def progress(self, client: Client | None) -> dict:
        if client is not None:
            client.call("progress")
            snapshot = client.snapshot
        else:
            snapshot = read_final_progress(self.work, self.versions)
        with database(self.work) as db:
            attempts = [dict(row) for row in db.execute("""
                SELECT f.mode, f.name, f.version, f.candidate_sha256, f.verdict,
                       s.sha256 AS package_sha256, s.retry_key, s.submission_id
                FROM submitted_files f JOIN submissions s USING (mode, name, sha256)
                ORDER BY s.rowid, f.version
            """)]
        return {
            "dataset_sha256": self.fingerprint,
            "mode": client.mode if client is not None else "local",
            "expected_versions": list(self.versions),
            "locally_confirmed_versions": sorted({version for version, _ in self.confirmed_rows()}),
            "platform": snapshot if client is None or client.mode == "live" else None,
            "fixture": snapshot if client is not None and client.mode == "fixture" else None,
            "attempts": attempts,
        }

    def run_confirmation(self, path: Path, verdict: str, compiler: str | None, seconds: float):
        if path.suffix != ".in" or path.stem not in self.versions:
            raise ValueError("Expected an input named after a version of this final set")
        if not 0 < path.stat().st_size <= LIMIT:
            raise ValueError("Input must be nonempty and at most 15 MiB")
        version = path.stem
        task_id = version.split("-")[0]
        files = self.tasks[task_id]["sha256"]
        data = path.read_bytes()
        with TemporaryDirectory() as tmp, ZipFile(self.archive) as bundle:
            root = Path(tmp) / "problems_final"
            task_dir = root / task_id
            task_dir.mkdir(parents=True)
            for entry in bundle.infolist():
                member = PurePosixPath(entry.filename)
                if member.parent.name == task_id and member.name in files:
                    content = bundle.read(entry)
                    if digest(content) != files[member.name]:
                        raise ValueError(f"Archive changed during verification: {member.name}")
                    target = task_dir / member.name
                    with target.open("xb") as handle:
                        handle.write(content)
            if {file.name for file in task_dir.iterdir()} != set(files):
                raise ValueError("Archive is missing files from the recorded task")
            statement = (task_dir / "statement.md").read_text(encoding="utf-8-sig")
            loaded = load_final_profile(task_dir, task_id, statement, extract_samples(statement))
            if loaded is None:
                raise ValueError(f"No trusted open-final profile for task {task_id}")
            runner = ProblemRunner(root, self.work / "cache", compiler=compiler)
            confirmation = confirm_with_runner(runner, loaded[0], data, version, verdict,
                                               deadline=monotonic() + seconds, max_trials=0)
        return data, confirmation

    def register(self, path: Path, verdict: str, compiler: str | None, seconds: float) -> dict:
        data, confirmation = self.run_confirmation(path, verdict, compiler, seconds)
        if confirmation.data != data:
            raise ValueError(confirmation.reason)
        evidence = {"dataset_sha256": self.fingerprint, "version": path.stem, "sha256": digest(data),
                    "verdict": verdict, "confirmed": True, "reason": confirmation.reason,
                    "attempts": confirmation.attempts}
        stored = save_candidate(self.work, path.stem, data, verdict, json.dumps(evidence),
                                allowed_versions=self.versions)
        self.check_confirmed({path.stem: digest(data)})
        return {**evidence, "path": str(stored)}

    def regression(self, compiler: str | None, seconds: float) -> dict:
        results = []
        for (version, file_hash), row in self.confirmed_rows().items():
            path = self.work / row["path"]
            try:
                if digest(path.read_bytes()) != file_hash:
                    raise ValueError("Stored input hash has changed")
                data, confirmation = self.run_confirmation(path, row["kind"], compiler, seconds)
                confirmed = confirmation.data == data
                reason = confirmation.reason
            except (OSError, ValueError) as error:
                confirmed, reason = False, str(error)
            results.append({"version": version, "sha256": file_hash,
                            "reproduced": confirmed, "reason": reason})
        return {"dataset_sha256": self.fingerprint, "cases": results,
                "reproduced": sum(case["reproduced"] for case in results)}


class FinalClient:
    """Validate the contest roster before a submission or a status lookup."""

    # TODO(D): reconcile the current final roster and credits with the live platform.
    strict_attempt_status = True

    def __init__(self, client: Client, journal: FinalJournal):
        self.client = client
        self.mode = client.mode
        self.journal = journal
        self.snapshot = None

    def call(self, command, *args):
        if command != "progress":
            return self.client.call(command, *args)
        response = require_reply(self.client.call("progress"), "progress")
        self.snapshot = final_progress_snapshot(response, self.journal.versions)
        if self.mode == "live":
            save_final_progress(self.journal.work, self.snapshot)
        return response


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Trusted open-final problems ZIP")
    parser.add_argument("--manifest", type=Path, help="Cross-check the final set against the v5 manifest")
    parser.add_argument("--work", type=Path, default=WORK)
    commands = parser.add_subparsers(dest="command", required=True)
    register_parser = commands.add_parser("register")
    register_parser.add_argument("file", type=Path)
    register_parser.add_argument("verdict", choices=("WA", "RE", "TLE"))
    regression_parser = commands.add_parser("regression")
    for command in (register_parser, regression_parser):
        command.add_argument("--cxx")
        command.add_argument("--seconds", type=float, default=30)
    pack_parser = commands.add_parser("pack")
    pack_parser.add_argument("output", type=Path)
    pack_parser.add_argument("files", nargs="*", type=Path)
    pack_parser.add_argument("--limit", type=int, choices=range(1, 26), default=1)
    send_parser = commands.add_parser("submit")
    send_parser.add_argument("file", type=Path)
    status_parser = commands.add_parser("status")
    status_parser.add_argument("submission_id")
    progress_parser = commands.add_parser("progress")
    progress_parser.add_argument("--live", action="store_true")
    for command in (send_parser, status_parser, progress_parser):
        command.add_argument("--fixture", type=Path)
        command.add_argument("--client", type=Path, default=CLIENT)
    for command in (send_parser, status_parser):
        command.add_argument("--polls", type=int, default=5)
        command.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    try:
        journal = FinalJournal(args.work, args.archive, args.manifest)
        if args.command in {"register", "regression"} and not 0 < args.seconds < float("inf"):
            raise ValueError("--seconds must be finite and positive")
        if args.command == "register":
            result = journal.register(args.file, args.verdict, args.cxx, args.seconds)
        elif args.command == "regression":
            result = journal.regression(args.cxx, args.seconds)
        elif args.command == "pack":
            result = journal.build_package(args.output, args.files, args.limit)
        else:
            client = FinalClient(Client(args.client, args.fixture), journal)
            if args.command == "progress":
                result = journal.progress(client if args.live or args.fixture else None)
            else:
                if args.polls < 1 or not 0 <= args.interval < float("inf"):
                    raise ValueError("Expected positive --polls and finite nonnegative --interval")
                if args.command == "status":
                    journal.check_submission_id(client, args.submission_id)
                else:
                    journal.check_confirmed(inspect_payload(args.file.name, args.file.read_bytes()))
                client.call("progress")
                if args.command == "submit":
                    result = submit(journal.work, client, args.file, args.polls, args.interval,
                                    check_files=journal.check_confirmed)
                else:
                    result = reconcile(journal.work, client, args.submission_id, args.polls, args.interval)
                result["dataset_sha256"] = journal.fingerprint
                result["platform" if client.mode == "live" else "fixture"] = client.snapshot
    except (OSError, ValueError, BadZipFile, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "regression":
        return int(not result["cases"] or result["reproduced"] != len(result["cases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
