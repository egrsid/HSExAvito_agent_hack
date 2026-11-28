import io
from pathlib import Path
from shutil import copyfile
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

from bench_time import fibonacci_input
from check_answers import answer, validate_input
from countertests import database, digest, save_candidate
from harness.judge_state import store_credited, submission_state
from harness.strategies import scheduler
from harness.strategies.qwen_client import QwenUsage
from search_wa import parsed_reply
from submit_tests import Client, inspect_payload, pack, reconcile, show, submit

ROOT = Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def test_graph_accepts_parallel_edges(self):
        validate_input(8, b"3 3\n1 2\n1 2\n2 3\n1 3\n")
        with self.assertRaisesRegex(ValueError, "не связен"):
            validate_input(8, b"3 2\n1 2\n1 2\n1 3\n")
        with self.assertRaisesRegex(ValueError, "должны различаться"):
            validate_input(8, b"2 1\n1 2\n1 1\n")

    def test_different_optimal_routes(self):
        route = validate_input(3, b"4\na\nb\nc\nd\n1\n3\n")
        self.assertEqual(answer(3, route, b"2\nup\nup\n"), answer(3, route, b"2\ndown\ndown\n"))
        with self.assertRaisesRegex(ValueError, "другому файлу"):
            answer(3, route, b"2\nAlt\nb\n")

    def test_different_valid_tables(self):
        scores = validate_input(7, b"3\n2 2 2\n")
        self.assertTrue(answer(7, scores, b"0 1 1\n1 0 1\n1 1 0\n"))
        self.assertTrue(answer(7, scores, b"0 2 0\n0 0 2\n2 0 0\n"))
        with self.assertRaises(ValueError):
            answer(7, scores, b"0 2 0\n2 0 0\n2 0 0\n")

    def test_benchmark_inputs(self):
        self.assertEqual(len(fibonacci_input(20)), 100023)
        self.assertEqual(len(fibonacci_input(80)), 400083)
        with self.assertRaises(ValueError):
            fibonacci_input(200)

    def test_qwen_reply_must_contain_data(self):
        payload = {"choices": [{"message": {"content": 'not JSON'}}]}
        with self.assertRaises(ValueError):
            parsed_reply(payload)


class SubmissionTests(unittest.TestCase):
    def test_zip_with_directory_is_invalid(self):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("nested/4-1.in", b"input")
        with self.assertRaises(ValueError):
            inspect_payload("batch.zip", buffer.getvalue())

    def test_retry_and_reconcile_without_affecting_live_scores(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            path = save_candidate(work, "4-1", b"first", "WA", "evidence")
            client = Client(None, ROOT / "fixtures/judge_first.json")
            with patch.object(client, "call", wraps=client.call) as calls:
                reply = submit(work, client, path, 2, 0)
            attempts = [call.args for call in calls.call_args_list if call.args[0] == "submit"]
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0], attempts[1])
            self.assertEqual(reply["credited_versions"], ["4-1"])
            again = Client(None, ROOT / "fixtures/judge_first.json")
            submit(work, again, path, 2, 0)
            self.assertNotIn("submit", again.calls)
            self.assertEqual(show(work, client)["credited"], 1)
            self.assertEqual(show(work)["credited"], 0)
            self.assertEqual(scheduler.load_known_versions(work), set())
            self.assertEqual(len(show(work)["versions"]), 50)

    def test_batch_is_stable_and_keeps_individual_verdicts(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            first = save_candidate(work, "8-2", b"graph", "WA", "evidence")
            second = save_candidate(work, "9-5", b"digits", "TLE-кандидат", "evidence")
            batch = work / "batch.zip"
            pack(work, batch, [first, second], 10)
            payload = batch.read_bytes()
            pack(work, batch, [first, second], 10)
            self.assertEqual(batch.read_bytes(), payload)
            client = Client(None, ROOT / "fixtures/judge_batch.json")
            submit(work, client, batch, 2, 0)
            with database(work) as db:
                rows = db.execute("SELECT version, verdict FROM submitted_files").fetchall()
                self.assertEqual({row["version"]: row["verdict"] for row in rows},
                                 {"8-2": "Засчитано", "9-5": "REJECTED"})
            with self.assertRaises(ValueError):
                pack(work, batch, [first, first], 10)

    def test_local_candidate_does_not_close_version(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            save_candidate(work, "4-1", b"first", "WA", "evidence")
            self.assertEqual(scheduler.load_known_versions(work), set())
            store_credited(work, {"4-1"})
            self.assertEqual(scheduler.load_known_versions(work), {"4-1"})

    def test_missing_verdict_keeps_version_open(self):
        rejected = frozenset({"REJECTED"})
        for verdict in (None, "", "expired", "running", "accepted"):
            self.assertEqual(submission_state(verdict, credited=False, confirmed_rejections=rejected), "unknown")
        self.assertEqual(submission_state(" rejected ", credited=False, confirmed_rejections=rejected),
                         "rejected_by_judge")
        self.assertEqual(submission_state(None, credited=True, confirmed_rejections=rejected), "credited")

    def test_mixed_batch_uses_live_progress_and_keeps_blank_verdict_open(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            first = save_candidate(work, "8-2", b"graph", "WA", "evidence")
            second = save_candidate(work, "9-5", b"digits", "WA", "evidence")
            batch = work / "batch.zip"
            pack(work, batch, [first, second], 10)
            client = Mock(mode="live")
            client.call.side_effect = [
                {"submission_id": "sub_mixed"},
                {"state": "completed", "results": [
                    {"filename": "8-2.in", "verdict": None},
                    {"filename": "9-5.in", "verdict": ""},
                ]},
                {"results": {"8-2": "HACKED", "4-1": "HACKED", "9-5": ["INVALID_TEST"]}},
                {"results": {"7-1": ["INVALID_TEST", "HACKED"]}},
            ]
            result = submit(work, client, batch, 2, 0)
            self.assertEqual(result["credited_versions"], ["4-1", "8-2"])
            self.assertEqual(scheduler.load_known_versions(work), {"4-1", "8-2"})
            summary = show(work, client)
            self.assertEqual(summary["versions"]["7-1"], "Засчитано")
            self.assertEqual(show(work)["credited"], 3)
            self.assertEqual(summary["versions"]["9-5"], "Подтверждено локально")
            attempts = [(row["version"], row["verdict"], row["submission_id"]) for row in summary["attempts"]]
            self.assertEqual(attempts, [("8-2", "Засчитано", "sub_mixed"), ("9-5", None, "sub_mixed")])
            with self.assertRaises(ValueError):
                pack(work, work / "duplicate.zip", [first], 10)
            with self.assertRaises(ValueError):
                pack(work, work / "duplicate.zip", [second], 10)
            save_candidate(work, "9-5", b"different digits", "WA", "evidence")
            self.assertEqual(pack(work, work / "next.zip", [], 10)["versions"], ["9-5"])

    def test_rejected_pair_cannot_be_repacked_or_resent_with_different_archive(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            rejected = save_candidate(work, "4-1", b"first", "WA", "evidence")
            alternate = save_candidate(work, "4-1", b"second", "WA", "evidence")
            batch = work / "batch.zip"
            pack(work, batch, [rejected], 10)
            client = Mock(mode="live")
            client.call.side_effect = [
                {"submission_id": "sub_rejected"}, {"status": " rejected "}, {},
                {"status": "expired"}, {},
            ]
            submit(work, client, rejected, 2, 0)
            self.assertEqual(scheduler.load_known_versions(work), set())
            self.assertEqual(show(work)["attempts"][0]["verdict"], "REJECTED")
            with self.assertRaisesRegex(ValueError, "отклон"):
                pack(work, work / "rejected.zip", [rejected], 10)
            with self.assertRaisesRegex(ValueError, "отклон"):
                submit(work, client, batch, 2, 0)
            submit(work, client, rejected, 2, 0)
            self.assertEqual(client.call.call_args_list[-2:], [call("status", "sub_rejected"), call("progress")])
            self.assertEqual(show(work)["attempts"][0]["verdict"], "REJECTED")
            next_batch = work / "next.zip"
            pack(work, next_batch, [], 10)
            with ZipFile(next_batch) as archive:
                self.assertEqual(archive.read("4-1.in"), alternate.read_bytes())

    def test_invalid_test_quarantines_only_explicit_per_file_verdict(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            candidate = save_candidate(work, "4-1", b"first", "WA", "evidence")
            batch = work / "batch.zip"
            pack(work, batch, [candidate], 10)
            client = Mock(mode="live")
            progress = {"results": {"4-1": ["INVALID_TEST"]}}
            client.call.side_effect = [
                {"submission_id": "sub_invalid"}, {"status": "INVALID_TEST"}, progress,
                {"status": "REJECTED", "results": {"9-3": ["NOT_HACKED"]}}, progress,
                {"results": {"4-1.in": "INVALID_TEST"}}, progress,
            ]
            submit(work, client, candidate, 1, 0)
            self.assertIsNone(show(work)["attempts"][0]["verdict"])
            reconcile(work, client, "sub_invalid", 1, 0)
            self.assertIsNone(show(work)["attempts"][0]["verdict"])
            with self.assertRaisesRegex(ValueError, "уже отправлен"):
                submit(work, client, batch, 1, 0)
            reconcile(work, client, "sub_invalid", 1, 0)
            self.assertEqual(show(work)["attempts"][0]["verdict"], "INVALID_TEST")
            with self.assertRaisesRegex(ValueError, "отклон"):
                submit(work, client, batch, 1, 0)
            self.assertEqual(scheduler.load_known_versions(work), set())

    def test_progress_ignores_metadata_and_prefers_the_observed_results_mapping(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            client = Mock(mode="live")
            client.call.return_value = {
                "results": {"8-2": "HACKED", "2-1": ["INVALID_TEST", "HACKED"],
                            "7-1": {"status": "OK"}, "9-5": ["INVALID_TEST", "OK"]},
                "solved_versions": ["4-1"],
                "metadata": {"8-2": "INVALID_TEST", "4-1": "OK", "1-1": True},
            }
            self.assertEqual(show(work, client)["credited"], 2)
            self.assertEqual(scheduler.load_known_versions(work), {"2-1", "8-2"})

    def test_legacy_progress_list_is_authoritative_only_for_fixture_display(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            candidate = save_candidate(work, "4-1", b"first", "WA", "evidence")
            reply = {"solved_versions": ["4-1"]}
            live = Mock(mode="live")
            live.call.side_effect = [
                reply, {"submission_id": "sub_live"}, {"results": {"4-1": "HACKED"}}, reply,
            ]
            self.assertEqual(show(work, live)["credited"], 0)
            self.assertEqual(submit(work, live, candidate, 1, 0)["credited_versions"], [])
            self.assertEqual(show(work)["attempts"][0]["verdict"], "Принято, ждём progress")
            fixture = Mock(mode="fixture")
            fixture.call.return_value = reply
            self.assertEqual(show(work, fixture)["credited"], 1)
            self.assertEqual(scheduler.load_known_versions(work), set())

    def test_named_terminal_status_array_quarantines_only_its_candidate(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            paths = [save_candidate(work, version, b"first", "WA", "evidence")
                     for version in ("9-3", "4-1", "8-2", "2-5")]
            batch = work / "batch.zip"
            pack(work, batch, paths, 10)
            client = Mock(mode="live")
            client.call.side_effect = [
                {"submission_id": "sub_batch"},
                {"state": "DONE", "results": {
                    "9-3": ["NOT_HACKED"], "4-1.in": ["INVALID_TEST"],
                    "2-5": ["INVALID_TEST", "NOT_HACKED"],
                }},
                {"results": {"8-2": ["NOT_HACKED", "INVALID_TEST"]}},
            ]
            submit(work, client, batch, 1, 0)
            attempts = {row["version"]: row["verdict"] for row in show(work)["attempts"]}
            self.assertEqual(attempts, {"9-3": "NOT_HACKED", "4-1": "INVALID_TEST", "8-2": None, "2-5": None})
            for path in paths[:2]:
                with self.assertRaisesRegex(ValueError, "отклон"):
                    pack(work, work / "rejected.zip", [path], 10)
            for path in paths[2:]:
                with self.assertRaisesRegex(ValueError, "уже отправлен"):
                    pack(work, work / "known.zip", [path], 10)
            self.assertEqual(scheduler.load_known_versions(work), set())

    def test_reconcile_persists_named_rejection_when_progress_fails(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            candidate = save_candidate(work, "4-1", b"first", "WA", "evidence")
            client = Mock(mode="live")
            client.call.side_effect = [
                {"submission_id": "sub_invalid"}, {"results": {"4-1.in": "INVALID_TEST"}},
                {"error": {"code": "CONNECTION_ERROR"}},
            ]
            with self.assertRaisesRegex(ValueError, "progress: CONNECTION_ERROR"):
                submit(work, client, candidate, 1, 0)
            self.assertEqual(show(work)["attempts"][0]["verdict"], "INVALID_TEST")
            with self.assertRaisesRegex(ValueError, "отклон"):
                pack(work, work / "duplicate.zip", [candidate], 10)

    def test_reconcile_persists_live_progress_when_status_fails(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            candidate = save_candidate(work, "4-1", b"first", "WA", "evidence")
            client = Mock(mode="live")
            client.call.side_effect = [
                {"submission_id": "sub_expired"}, {"error": {"code": "SUBMISSION_EXPIRED"}},
                {"results": {"4-1": "HACKED", "8-2": "HACKED"}},
            ]
            with self.assertRaisesRegex(ValueError, "status: SUBMISSION_EXPIRED"):
                submit(work, client, candidate, 1, 0)
            self.assertEqual(scheduler.load_known_versions(work), {"4-1", "8-2"})
            attempt = show(work)["attempts"][0]
            self.assertEqual((attempt["submission_id"], attempt["verdict"]), ("sub_expired", "Засчитано"))

    def test_corrupt_journal_is_not_read_as_an_empty_score(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "journal.sqlite3").write_bytes(b"corrupt")
            with self.assertRaises(sqlite3.DatabaseError):
                scheduler.load_known_versions(work)

    def test_retry_reuses_key_after_both_initial_uploads_fail(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            path = save_candidate(work, "4-1", b"first", "WA", "evidence")
            client = Mock(mode="live")
            error = {"error": {"code": "CONNECTION_ERROR"}}
            client.call.side_effect = [error, error]
            with self.assertRaisesRegex(ValueError, "ID посылки"):
                submit(work, client, path, 1, 0)
            initial_call = client.call.call_args
            self.assertEqual(initial_call.args[1].read_bytes(), b"first")
            self.assertIsNone(show(work)["attempts"][0]["submission_id"])
            self.assertEqual(pack(work, work / "pending.zip", [], 10)["versions"], ["4-1"])
            client.call.reset_mock()
            client.call.side_effect = [{"submission_id": "sub_retry"}, {"status": "queued"}, {}]
            submit(work, client, path, 1, 0)
            self.assertEqual(client.call.call_args_list, [initial_call, call("status", "sub_retry"), call("progress")])
            self.assertEqual(scheduler.load_known_versions(work), set())
            with self.assertRaises(ValueError):
                pack(work, work / "duplicate.zip", [path], 10)

    def test_legacy_journal_preserves_credits_id_and_retry_key(self):
        with TemporaryDirectory() as temp:
            legacy = Path(temp) / "legacy"
            candidate = save_candidate(legacy, "4-1", b"first", "WA", "evidence")
            key = ("live", candidate.name, digest(candidate.read_bytes()))
            with database(legacy) as db:
                db.execute("INSERT INTO submissions VALUES (?, ?, ?, 'legacy-key', 'sub_legacy')", key)
                db.execute("INSERT INTO submitted_files VALUES (?, ?, ?, '4-1', ?, 'Засчитано')", (*key, key[-1]))
                fixture_key = ("fixture", "9-5.in", "fixture-sha")
                db.execute("INSERT INTO submissions VALUES (?, ?, ?, 'fixture-key', 'sub_fixture')", fixture_key)
                db.execute("INSERT INTO submitted_files VALUES (?, ?, ?, '9-5', ?, 'Засчитано')",
                           (*fixture_key, fixture_key[-1]))
            work = Path(temp) / "copy"
            work.mkdir()
            copyfile(legacy / "journal.sqlite3", work / "journal.sqlite3")
            self.assertEqual(scheduler.load_known_versions(work), {"4-1"})
            client = Mock(mode="live")
            client.call.side_effect = [{"state": "expired"}, {}]
            result = submit(work, client, candidate, 1, 0)
            self.assertEqual(client.call.call_args_list, [call("status", "sub_legacy"), call("progress")])
            self.assertEqual(result["credited_versions"], ["4-1"])
            with database(work) as db:
                row = db.execute("SELECT retry_key, submission_id FROM submissions WHERE mode = 'live'").fetchone()
                self.assertEqual(tuple(row), ("legacy-key", "sub_legacy"))

    def test_status_and_expiration_do_not_credit_or_reject_a_version(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            path = save_candidate(work, "4-1", b"first", "WA", "evidence")
            client = Mock(mode="live")
            client.call.side_effect = [
                {"submission_id": "sub_pending"}, {"status": "accepted"}, {},
                {"status": "expired"}, {},
            ]
            submit(work, client, path, 1, 0)
            self.assertEqual(show(work)["attempts"][0]["verdict"], "Принято, ждём progress")
            self.assertEqual(scheduler.load_known_versions(work), set())
            reconcile(work, client, "sub_pending", 1, 0)
            self.assertEqual(show(work)["attempts"][0]["verdict"], "EXPIRED")
            self.assertEqual(scheduler.load_known_versions(work), set())
            with self.assertRaises(ValueError):
                pack(work, work / "duplicate.zip", [path], 10)

    def test_scheduler_counts_local_result_once_per_round_and_can_try_again(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            report = SimpleNamespace(hacked_versions=["4-1"], evaluated=[], usage=QwenUsage(), to_dict=dict)

            def run(*args, **kwargs):
                save_candidate(work, "4-1", b"first", "WA", "evidence")
                return report

            with patch.object(scheduler, "run_semantic_boundaries", side_effect=run) as strategy, \
                 patch.object(scheduler, "plan_next_allocations", return_value=[("4", "4-1")] * 2) as plan:
                first = scheduler.run_adaptive_round(None, work, mode="boundaries")
                second = scheduler.run_adaptive_round(None, work, mode="boundaries")
            self.assertEqual(first["metrics"]["total_new_hacks"], 1)
            self.assertEqual(second["metrics"]["total_new_hacks"], 2)
            self.assertEqual(strategy.call_count, 4)
            self.assertEqual([request.args[0] for request in plan.call_args_list], [set(), set()])

    def test_client_surfaces_stderr_when_subprocess_returns_non_json(self):
        client = Client(Path("judge_client.py"), None)
        completed = SimpleNamespace(returncode=1, stdout=b"", stderr=b"TimeoutError: timed out\n")
        with (
            patch.dict("os.environ", {"HACK_TOKEN": "token"}, clear=False),
            patch("submit_tests.subprocess.run", return_value=completed),
            self.assertRaisesRegex(ValueError, "TimeoutError: timed out"),
        ):
            client.call("submit", Path("8-3.in"))


if __name__ == "__main__":
    unittest.main()
