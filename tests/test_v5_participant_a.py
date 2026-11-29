from __future__ import annotations

import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harness.checkers import check_default_tokens
from harness.confirmation import confirm_counterexample, confirm_with_runner
from harness.runner.runner import BatchEvaluation, ProblemRunner, VersionEvaluation
from harness.strategies.generated_profile import _worker_batch_validator, bootstrap_profile_with_qwen
from harness.strategies.isolated_worker import IsolatedWorker
from harness.task_profile import (
    InconclusiveInput,
    ProfileControls,
    TaskProfile,
    load_declarative_profile,
    self_check,
    statement_header_checker,
)


class OpenFinalProfiles(unittest.TestCase):
    def profile(self, directory: Path, problem_id: str) -> TaskProfile:
        task = directory / "problems_final" / problem_id
        task.mkdir(parents=True, exist_ok=True)
        statement = f"# Test profile {problem_id}\n"
        (task / "statement.md").write_text(statement, encoding="utf-8")
        digest = hashlib.sha256(statement.strip().encode()).hexdigest()
        with patch.dict("harness.final_profiles._STATEMENTS", {problem_id: digest}):
            loaded = load_declarative_profile(task, problem_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(self_check(*loaded), [])
        return loaded[0]

    def test_subset_validation_and_statement_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = self.profile(root, "4")
            touching = b"2 1 1\n0 0 0 1 1 1\n0 0 1 1 1 2\n"
            ambiguous = b"3 3 3\n0 0 0 3 3 1\n0 0 1 1 3 2\n1 0 1 3 3 2\n"
            with patch("harness.final_profiles._MAX_OVERLAP_PAIRS", 0):
                statuses = profile.validate_batch([ambiguous, b"2 1 1\n", touching])
            self.assertIsInstance(statuses[0], InconclusiveInput)
            self.assertIsInstance(statuses[1], str)
            self.assertNotIsInstance(statuses[1], InconclusiveInput)
            self.assertIsNone(statuses[2])

            alternate = root / "problems_dev20" / "4"
            alternate.mkdir(parents=True)
            (alternate / "statement.md").write_text("# Test profile 4\n", encoding="utf-8")
            digest = hashlib.sha256(b"# Test profile 4").hexdigest()
            with patch.dict("harness.final_profiles._STATEMENTS", {"4": digest}):
                self.assertIsNone(load_declarative_profile(alternate, "4"))
                original = root / "problems_final" / "4"
                (original / "statement.md").write_text("# Different task\n", encoding="utf-8")
                self.assertIsNone(load_declarative_profile(original, "4"))

    def test_final_input_ranges_and_witnesses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "1": (b"0\n", b"0\n1 2 3\n"),
                "2": (b"3\n0 0\n1 0\n2 0\n", b"3\n0 0\n1 0\n1 0\n"),
                "3": (b"2 2\n1 7 null null R\n2 7 1 null B\n",
                      b"3 1\n1 5 null null B\n2 9 3 null B\n3 0 2 null B\n"),
                "4": (b"1 2 2\n0 0 0 2 2 1\n", b"1 1 1\n0 0 0 2 1 1\n"),
                "5": (b"1\n2\n0 262143\n", b"1\n2\n0 262144\n"),
            }
            for problem_id, (good, bad) in cases.items():
                with self.subTest(problem_id=problem_id):
                    profile = self.profile(root, problem_id)
                    profile.validate(good)
                    with self.assertRaises(ValueError):
                        profile.validate(bad)

            radio = self.profile(root, "2").checker
            points = cases["2"][0].decode()
            reference = "1\n1 2 1\n"
            self.assertTrue(radio(points, reference, "1.000001\n2 1 2\n").ok)
            self.assertFalse(radio(points, reference, "1.00000101\n2 1 2\n").ok)
            self.assertFalse(radio(points, reference, "1\n1 1 2\n").ok)

            roof = self.profile(root, "4").checker
            boxes = "4 2 1\n0 0 0 1 1 1\n1 0 0 2 1 1\n0 0 1 1 1 2\n1 0 1 2 1 2\n"
            self.assertTrue(roof(boxes, "YES\n2 1 2", "YES\n2 3 4").ok)
            self.assertFalse(roof(boxes, "YES\n2 1 2", "YES\n2 1 4").ok)
            self.assertFalse(roof(boxes, "YES\n2 1 2", "YES\n2 1 1").ok)

    def test_confirmation_runs_with_final_profile_and_preserves_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = self.profile(root, "1")
            directory = root / "problems_final" / "1"
            (directory / "1-correct.py").write_text("input()\nprint(*sorted(map(int, input().split())))\n")
            (directory / "1-1.py").write_text("input()\nprint(*map(int, input().split()))\n")
            runner = ProblemRunner(directory.parent, cache_dir=root / "cache")
            data = b"2\n2 1\n"
            trace = []
            confirmed = confirm_with_runner(runner, profile, data, "1-1", "WA", trace=trace)
            self.assertEqual(confirmed.data, data)
            digest = hashlib.sha256(data).hexdigest()
            repeats = [entry for entry in trace if entry["input_sha256"] == digest]
            self.assertEqual(len(repeats), 2)
            for entry in repeats:
                self.assertEqual(entry["validation"], "OK")
                self.assertEqual(entry["status"], "MATCHED")
                self.assertEqual(entry["evaluation"]["reference"]["verdict"], "OK")
                self.assertEqual(entry["evaluation"]["versions"][0]["verdict"], "WA")
            self.assertGreaterEqual(confirmed.attempts, 2)
            self.assertIsNone(confirm_with_runner(runner, profile, b"0\n2 1\n", "1-1", "WA").data)


class ConfirmationAndBatch(unittest.TestCase):
    def test_failed_witness_checker_preserves_input_validator(self) -> None:
        statement = (
            "## Формат вывода\nВыведите любой допустимый набор номеров.\n"
            "**Ввод**\n```\n2 3\n```\n**Вывод**\n```\nYES 2\n```\n"
        )
        reply = {
            "answer_kind": "multiple",
            "validate_py": "def validate_input(text):\n    a, b = map(int, text.split())\n    assert a < b\n",
            "check_py": "def check_output(inp, ref, cand):\n    return ref.split() == cand.split()\n",
            "output_controls": [
                {"input": "2 3", "candidate": "YES 3", "accepted": True},
                {"input": "2 3", "candidate": "YES 1", "accepted": False},
            ],
        }
        profile, errors, _ = bootstrap_profile_with_qwen("X", statement, "", raw_replies=[reply])
        self.assertEqual(errors, [])
        self.assertEqual(profile.input_trust, "self_checked")
        self.assertTrue(profile.requires_checker)
        self.assertEqual(profile.validate_batch([b"1 2", b"3 2"]), [None, "AssertionError"])
        self.assertTrue(profile.checker("2 3", "YES 2", "YES 3").ok)

    def test_only_a_proven_objective_can_confirm_wa_with_partial_checker(self) -> None:
        statement = "## Формат вывода\nВыведите YES и любой набор номеров.\n"
        checker = statement_header_checker(statement, "multiple", None, "either")
        self.assertTrue(checker("", "YES 1 2", "YES 2 3 4").ok)
        profile = TaskProfile("X", lambda _: None, checker, requires_checker=True)
        ref = VersionEvaluation("X-correct", "correct", "py", "OK", 0, 0, 0, "")
        wa = VersionEvaluation("X-1", "1", "py", "WA", 0, 0, 0, "", is_hack=True)
        data = b"1\n"

        def evaluate(test, version, deadline):
            return BatchEvaluation("X", "", len(test), 2, ref, [wa])

        self.assertIsNone(confirm_counterexample(profile, data, "X-1", "WA", evaluate).data)
        wa = replace(wa, is_tier1_objective=True)
        self.assertEqual(confirm_counterexample(profile, data, "X-1", "WA", evaluate).data, data)
        profile = replace(profile, unchecked_constraints=("connectivity",))
        self.assertIsNone(confirm_counterexample(profile, data, "X-1", "WA", evaluate).data)

    def test_confirmation_reports_validation_environment_and_budget_failures(self) -> None:
        checker = statement_header_checker("", "multiple", None, "either")
        profile = TaskProfile("X", lambda _: None, checker)
        reference = VersionEvaluation("X-correct", "correct", "cpp", "OK", 0, 0, 0, "")
        candidate = VersionEvaluation("X-1", "1", "cpp", "COMPILE_ERROR", 0, 0, 0, "compiler failed")

        def evaluate(data, version, deadline):
            return BatchEvaluation("X", "", len(data), 2, reference, [candidate])

        invalid = confirm_counterexample(profile, b"", "X-1", "WA", evaluate)
        self.assertEqual(invalid.status, "INVALID_INPUT")
        result = confirm_counterexample(profile, b"1", "X-1", "WA", evaluate)
        self.assertEqual(result.status, "ENVIRONMENT_ERROR")
        self.assertIn("compiler failed", result.reason)
        budget = confirm_counterexample(profile, b"1", "X-1", "WA", evaluate, deadline=0)
        self.assertEqual(budget.status, "SKIPPED_BUDGET")
        self.assertEqual(budget.attempts, 0)

    def test_inconclusive_batch_entry_does_not_poison_neighbors_or_pass_control(self) -> None:
        source = (
            "def validate_input(text):\n"
            "    num = int(text)\n"
            "    if num > 10: raise RuntimeError('outside verified domain')\n"
            "    if num < 1: raise ValueError('below minimum')\n"
        )
        batch = _worker_batch_validator(IsolatedWorker(), source, None)
        good, inconclusive, bad = batch([b"1", b"99", b"-2"])
        self.assertIsNone(good)
        self.assertIsInstance(inconclusive, InconclusiveInput)
        self.assertEqual(bad, "below minimum")
        profile = TaskProfile("X", lambda _: None, check_default_tokens, validate_batch=batch)
        self.assertIn("inconclusive", self_check(profile, ProfileControls((b"1",), (b"99",)))[0])


if __name__ == "__main__":
    unittest.main()
