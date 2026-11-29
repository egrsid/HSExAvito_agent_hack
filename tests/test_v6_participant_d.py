from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from countertests import save_candidate
from harness.confirmation import Confirmation
from harness.final_submissions import FinalClient, FinalJournal
from harness.judge_state import final_progress_snapshot, store_credited
from submit_tests import submit


class FinalSubmissionTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.make_archive("final.zip", "final")
        self.journal = FinalJournal(self.root, self.archive)
        self.path = self.root / "4-1.in"
        self.path.write_bytes(b"2 1\n")
        self.response = {"results": dict.fromkeys(self.journal.versions, [])}

    def make_archive(self, name, label):
        path = self.root / name
        with ZipFile(path, "w") as archive:
            for task in range(1, 6):
                archive.writestr(f"problems_final/{task}/statement.md", label)
                for version in ("correct", 1, 2, 3, 4, 5):
                    archive.writestr(f"problems_final/{task}/{task}-{version}.py", "pass")
        return path

    def register(self):
        data = self.path.read_bytes()
        real_result = (data, Confirmation(data, "Reproduced WA", 2))
        with patch.object(self.journal, "run_confirmation", return_value=real_result):
            self.journal.register(self.path, "WA", None, 5)

    def test_progress_credit_does_not_overwrite_rejected_attempt(self):
        self.register()
        self.response["results"]["4-1"] = "HACKED"
        transport = Mock(mode="live")
        transport.call.side_effect = [
            {"submission_id": "other-credit"},
            {"state": "completed", "results": [{"filename": "4-1.in", "verdict": "REJECTED"}]},
            self.response,
        ]
        client = FinalClient(transport, self.journal)
        submit(self.journal.work, client, self.path, 1, 0, check_files=self.journal.check_confirmed)
        report = self.journal.progress(None)
        self.assertEqual(report["attempts"][0]["verdict"], "REJECTED")

    def test_old_round_and_different_archives_cannot_supply_final_input_or_credit(self):
        save_candidate(self.root, "4-1", self.path.read_bytes(), "WA", "from qualifier")
        store_credited(self.root, ["4-1"])
        with self.assertRaises(ValueError):
            self.journal.build_package(self.root / "batch.zip", [self.path], 1)
        self.register()
        other = FinalJournal(self.root, self.make_archive("other.zip", "other statements"))
        self.assertNotEqual(other.work, self.journal.work)
        self.assertIsNone(self.journal.progress(None)["platform"])
        self.assertEqual(other.progress(None)["locally_confirmed_versions"], [])

    def test_progress_only_counts_hacked_and_rejects_wrong_roster(self):
        self.response["results"]["4-1"] = ["REJECTED", "HACKED", "HACKED"]
        self.response["results"]["5-5"] = "ACCEPTED"
        snapshot = final_progress_snapshot(self.response, self.journal.versions)
        self.assertEqual(snapshot["credited_versions"], ["4-1"])
        self.assertEqual(len(snapshot["open_versions"]), 24)
        self.response["results"]["9-1"] = "HACKED"
        with self.assertRaisesRegex(ValueError, "exactly the 25"):
            final_progress_snapshot(self.response, self.journal.versions)

    def test_fixture_retry_reuses_key_and_cannot_create_platform_credit(self):
        self.register()
        file = self.root / "batch.zip"
        self.journal.build_package(file, [], 1)
        self.response["results"]["4-1"] = ["HACKED"]
        answers = iter([{"error": {"code": "CONNECTION_ERROR"}}, {"submission_id": "sub_retry"}])

        def reply(command, *_args):
            if command == "submit":
                return next(answers)
            if command == "status":
                return {"state": "DONE"}
            return self.response

        backend = SimpleNamespace(mode="fixture", call=Mock(side_effect=reply))
        client = FinalClient(backend, self.journal)
        client.call("progress")
        result = submit(self.journal.work, client, file, 1, 0, check_files=self.journal.check_confirmed)
        self.assertEqual(result["submission_id"], "sub_retry")
        calls = [entry.args for entry in backend.call.call_args_list if entry.args[0] == "submit"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertIsNone(self.journal.progress(None)["platform"])
        self.journal.check_submission_id(client, "sub_retry")
        with self.assertRaisesRegex(ValueError, "not recorded"):
            self.journal.check_submission_id(SimpleNamespace(mode="live"), "sub_retry")

    def test_new_live_snapshot_replaces_old_score(self):
        backend = SimpleNamespace(mode="live", call=lambda *_: self.response)
        client = FinalClient(backend, self.journal)
        for version in self.response["results"]:
            self.response["results"][version] = "HACKED"
        client.call("progress")
        self.assertTrue(self.journal.progress(None)["platform"]["complete"])
        self.response["results"]["4-1"] = []
        client.call("progress")
        stored = self.journal.progress(None)["platform"]
        self.assertFalse(stored["complete"])
        self.assertEqual(stored["open_versions"], ["4-1"])
