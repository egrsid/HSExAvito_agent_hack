import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from bench_time import fibonacci_input
from check_answers import answer, validate_input
from countertests import database, save_candidate
from search_wa import parsed_reply
from submit_tests import Client, inspect_payload, pack, show, submit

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
            self.assertEqual(show(work)["credited"], 0)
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


if __name__ == "__main__":
    unittest.main()
