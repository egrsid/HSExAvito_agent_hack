"""Integration tests for Role 2 local Python & C++ runner."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from harness.runner import ProblemRunner, execute_command, parse_problem_limits

CXX_AVAILABLE = any(shutil.which(name) for name in ("g++", "clang++", "c++"))


class TestContestLimits(unittest.TestCase):
    def test_updated_cpu_limits_apply_only_to_contest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for task, expected_cpu in (("2", 1.5), ("9", 2.0)):
                directory = Path(tmp) / task
                directory.mkdir()
                (directory / "statement.md").write_text(
                    "Лимиты: 3 секунды CPU, 128 МиБ памяти.", encoding="utf-8",
                )
                updated = parse_problem_limits(directory, contest=True)
                self.assertEqual(updated.cpu_seconds, expected_cpu)
                self.assertEqual(updated.memory_mib, 128)
                self.assertEqual(ProblemRunner(tmp).get_limits(task).cpu_seconds, 3.0)


class TestExecutor(unittest.TestCase):
    def test_re_detection(self) -> None:
        res = execute_command([sys.executable, "-c", "import sys; sys.exit(3)"], "", cpu_limit_s=1.0)
        self.assertEqual(res.status, "RE")
        self.assertEqual(res.returncode, 3)

    def test_tle_detection(self) -> None:
        res = execute_command(
            [sys.executable, "-c", "x = 0\nwhile True:\n    x += 1\n"],
            "",
            cpu_limit_s=0.3,
            wall_timeout_s=2.0,
        )
        self.assertEqual(res.status, "TLE")
        if sys.platform != "win32":
            self.assertGreater(res.cpu_time_s, 0.25)
        else:
            self.assertEqual(res.cpu_time_s, 0.0)

    def test_launch_error_detection(self) -> None:
        res = execute_command(["/nonexistent/binary/path_xyz"], "", cpu_limit_s=1.0)
        self.assertEqual(res.status, "LAUNCH_ERROR")


class TestProblemRunnerControlInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = ProblemRunner()

    def test_problem4_first_submission_input(self) -> None:
        # Control input from team_plan.md: 4-correct -> 2, 4-1 -> 1 (WA)
        inp = "2 1\n1 1\n1 2\n"
        ev = self.runner.evaluate_input("4", inp, input_name="4-1.in")
        self.assertEqual(ev.reference.verdict, "OK")
        self.assertEqual(ev.reference.stdout_preview, "2")
        by_id = {v.version_id: v for v in ev.versions}
        self.assertEqual(by_id["4-1"].verdict, "WA")
        self.assertEqual(by_id["4-1"].stdout_preview, "1")
        self.assertTrue(by_id["4-1"].is_hack)

    @unittest.skipUnless(CXX_AVAILABLE, "C++ compiler required")
    def test_problem2_cpp_compilation_and_caching(self) -> None:
        # Problem 2 includes 2-4.cpp which uses #include <bits/stdc++.h>
        comp1 = self.runner.compile_problem("2")
        for vid, res in comp1.items():
            self.assertTrue(res.ok, f"Failed to compile {vid}: {res.stderr}")
        comp2 = self.runner.compile_problem("2")
        for vid, res in comp2.items():
            self.assertTrue(res.cached, f"Expected cached binary for {vid}")

        # Sample input 12, 14 -> gcd = 2
        ev = self.runner.evaluate_input("2", "12\n14\n", input_name="sample")
        self.assertEqual(ev.reference.verdict, "OK")
        self.assertEqual(ev.reference.stdout_preview, "2")

    @unittest.skipUnless(CXX_AVAILABLE, "C++ compiler required")
    def test_problem3_accepts_alternative_and_catches_3_1_bug(self) -> None:
        # On sample 3-3.in, 3-1 outputs a valid alternative optimal route -> must be OK!
        sample = "6\na\nb\nc\nd\ne\nf\n4\n4 3 1 6\n"
        ev_sample = self.runner.evaluate_input("3", sample, input_name="3-3.in")
        self.assertEqual(ev_sample.reference.verdict, "OK")
        self.assertEqual(ev_sample.cpu_limit_s, 0.5)
        by_id = {v.version_id: v for v in ev_sample.versions}
        self.assertEqual(by_id["3-1"].verdict, "OK")

        # Brief control input: a..aaaaaaaa with targets 5 5 1 8 -> 3-1 must be WA!
        bug_in = "8\na\naa\naaa\naaaa\naaaaa\naaaaaa\naaaaaaa\naaaaaaaa\n4\n5 5 1 8\n"
        ev_bug = self.runner.evaluate_input("3", bug_in, input_name="brief-3-1")
        self.assertEqual(ev_bug.reference.verdict, "OK")
        by_id_bug = {v.version_id: v for v in ev_bug.versions}
        self.assertEqual(by_id_bug["3-1"].verdict, "WA")
        self.assertTrue(by_id_bug["3-1"].is_hack)

    @unittest.skipUnless(CXX_AVAILABLE, "C++ compiler required")
    def test_problem7_accepts_valid_tables_on_samples(self) -> None:
        ev = self.runner.evaluate_input("7", "4\n3 3 3 3\n", input_name="sample2")
        self.assertEqual(ev.reference.verdict, "OK")
        self.assertTrue(ev.versions)
        for v in ev.versions:
            self.assertIn(v.verdict, ("OK", "WA", "RE", "TLE"))

    def test_compile_error_reported_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "problems" / "99"
            pdir.mkdir(parents=True)
            (pdir / "99-correct.py").write_text("print(1)\n", encoding="utf-8")
            (pdir / "99-1.cpp").write_text("int main() { broken syntax }\n", encoding="utf-8")
            r = ProblemRunner(problems_dir=Path(tmp) / "problems", cache_dir=Path(tmp) / "cache")
            ev = r.evaluate_input("99", "", input_name="empty")
            self.assertEqual(ev.reference.verdict, "OK")
            self.assertEqual(ev.versions[0].verdict, "COMPILE_ERROR")
            self.assertFalse(ev.versions[0].is_hack)


if __name__ == "__main__":
    unittest.main()
