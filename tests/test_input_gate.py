"""Controls for contest input validation and local resource calibration."""

import json
import signal
import sys
import tempfile
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

from check_answers import validate_input
from harness.checkers import CheckResult
from harness.cli import main as cli_main
from harness.input_gate import InputBudgetExceeded, eligible_result, validate_candidate, validate_contest_candidate
from harness.runner import ProblemRunner, RunResult, execute_command
from harness.strategies import generate_valid_tournaments, run_parametric_sweep, run_semantic_boundaries
from search_wa import review_case
from seed_cases import polygons


class InputGateTests(unittest.TestCase):
    def test_gate_rejects_incomplete_input(self):
        def validate(data):
            if len(data.split()) != 2:
                raise ValueError("expected two numbers")

        validate_candidate(b"1 2\n", validate=validate, max_input_bytes=64)
        with self.assertRaisesRegex(ValueError, "expected two numbers"):
            validate_candidate(b"1\n", validate=validate, max_input_bytes=64)

    def test_tle_requires_margin(self):
        common = dict(reference_cpu=0.15, cpu_limit=0.5, wall_timeout_seconds=None)
        self.assertFalse(eligible_result("TLE", candidate_cpu=0.6, **common))
        self.assertTrue(eligible_result("TLE", candidate_cpu=0.91, **common))


    def test_empty_and_byte_limit_skip_validator(self):
        validate = Mock()
        for data in (b" ", b"1 2\n"):
            with self.assertRaises(ValueError):
                validate_candidate(data, validate=validate, max_input_bytes=3)
        validate.assert_not_called()

    def test_accepts_examples_from_all_contest_statements(self):
        for task in range(1, 11):
            statement = Path(f"problems/{task}/statement.md").read_bytes()
            first_input = statement.split("**Ввод**".encode(), 1)[1].split(b"```")[1].strip()
            with self.subTest(task=task):
                validate_contest_candidate(task, first_input + b"\n")

    def test_rejects_extra_token_missing_field_bad_count_and_range(self):
        for task, data in (
            (2, b"3\n4 5\n"),
            (3, b"2\na\nb\n2\n1\n"),
            (5, b"2\n0 0 0 0\n"),
            (6, b"1000000001\n" + b"1 " * 31),
            (6, b"5\n" + b"1 " * 30),
            (10, b"3 0 0\n0 0\n1 0\n0 10001\n"),
        ):
            with self.subTest(task=task, data=data), self.assertRaises(ValueError):
                validate_contest_candidate(task, data)

    def test_constructive_tournament_and_impossible_scores(self):
        for data in generate_valid_tournaments(sizes=(8, 100), per_size=2, seed=27):
            validate_contest_candidate(7, data.encode())
        with self.assertRaises(ValueError):
            validate_contest_candidate(7, b"4\n6 6 0 0\n")

    def test_graph_connectivity_range_parallel_edges_and_official_size(self):
        validate_contest_candidate(8, b"3 3\n1 2\n1 2\n2 3\n1 3\n")
        for invalid in (b"3 1\n1 2\n1 3\n", b"3 1\n1 4\n1 3\n"):
            with self.assertRaises(ValueError):
                validate_contest_candidate(8, invalid)
        count = 100_000
        rows = "".join(f"{i} {i + 1}\n" for i in range(1, count))
        self.assertEqual(validate_input(8, f"{count} {count - 1}\n{rows}1 {count}\n".encode()),
                         (count, count - 1))

    def test_polygon_families_and_local_budget(self):
        for data in polygons():
            validate_contest_candidate(10, data)
        with self.assertRaises(ValueError):
            validate_contest_candidate(10, b"4 0 0\n0 0\n3 3\n0 2\n2 0\n")
        vertices = b"".join(f"{i} 0\n".encode() for i in range(129))
        vertices += b"".join(f"{i} 1\n".encode() for i in reversed(range(129)))
        with self.assertRaises(InputBudgetExceeded):
            validate_contest_candidate(10, b"258 1 0\n" + vertices)

    def test_invalid_candidates_never_reach_strategy_runner(self):
        runner = Mock()
        runner.evaluate_input.side_effect = AssertionError("invalid input reached runner")
        runner.run.side_effect = AssertionError("invalid input reached runner")
        invalid = "3\n1 2\n"
        with self.assertRaises(ValueError):
            review_case(Path("3"), invalid.encode(), runner, Path("unused"))

        report = run_semantic_boundaries(
            "3", runner, raw_reply={"boundaries": [{"name": "invalid", "input": invalid}]},
        )
        self.assertIn("invalid input", report.evaluated[0]["skipped"])

        runner.discover_solutions.return_value = (None, [SimpleNamespace(version_id="3-1", label="1")])
        report = run_parametric_sweep(
            "3", "3-1", runner, raw_reply={"cases": [{"input": invalid}]},
        )
        self.assertIn("invalid input", report.details[0]["skipped"])
        runner.evaluate_input.assert_not_called()
        runner.run.assert_not_called()

    def test_only_a_reached_wall_timeout_can_supply_the_margin(self):
        common = dict(reference_cpu=0.15, cpu_limit=0.5, candidate_cpu=0.01)
        for wall_timeout in (None, 1.25, 1.24):
            self.assertFalse(eligible_result("TLE", wall_timeout_seconds=wall_timeout, **common))
        self.assertTrue(eligible_result("TLE", wall_timeout_seconds=1.26, **common))
        self.assertFalse(eligible_result(
            "TLE", reference_cpu=0.18, cpu_limit=0.5, candidate_cpu=0.91, wall_timeout_seconds=2,
        ))


class BundledRunnerGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.runner = ProblemRunner(cache_dir=self.directory / "cache")

    def test_evaluate_input_rejects_malformed_bundled_input_before_running(self):
        with patch.object(self.runner, "_run_spec") as execute:
            invalid = self.runner.evaluate_input("2", "12\n14 16\n")
        self.assertEqual(invalid.reference.verdict, "INVALID_INPUT")
        self.assertEqual(invalid.versions, [])
        execute.assert_not_called()

    def test_evaluate_file_rejects_truncated_and_invalid_utf8_before_running(self):
        broken = self.directory / "sample.in"
        with patch.object(self.runner, "_run_spec") as execute:
            for data in (b"3\na\nb\nc\n2\n1\n", b"\xff"):
                broken.write_bytes(data)
                invalid = self.runner.evaluate_file("3", broken)
                self.assertEqual(invalid.reference.verdict, "INVALID_INPUT")
                self.assertEqual(invalid.input_bytes, len(data))
                self.assertEqual(invalid.hacked_versions, [])
        execute.assert_not_called()

    def test_cli_file_and_stdin_use_the_bundled_input_gate(self):
        broken = self.directory / "sample.in"
        broken.write_bytes(b"1\n")
        for args, stdin in (([str(broken)], None), (["-"], BytesIO(b"1\n"))):
            with (
                patch("harness.cli.sys.stdin", SimpleNamespace(buffer=stdin)),
                patch("harness.cli.sys.stdout", new_callable=StringIO) as stdout,
                patch.object(ProblemRunner, "_run_spec") as execute,
            ):
                result = cli_main(["--cache-dir", str(self.directory / "cache"), "run", "2", *args, "--json"])
            self.assertEqual(result, 1)
            self.assertEqual(json.loads(stdout.getvalue())["reference"]["verdict"], "INVALID_INPUT")
            execute.assert_not_called()



class RunnerGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.runner = ProblemRunner(problems_dir=root / "problems", cache_dir=root / "cache")
        self.directory = self.runner.problem_dir("99")
        self.directory.mkdir(parents=True)
        (self.directory / "99-correct.py").write_text("print('1.0')\n")
        (self.directory / "99-1.py").write_text("print('1.00')\n")

    def test_custom_validator_and_unknown_id_compatibility(self):
        previous = self.runner.evaluate_input("99", "")
        self.assertEqual(previous.reference.verdict, "OK")

        candidate = self.directory / "custom.in"
        candidate.write_bytes(b"custom\r\n")
        validate = Mock()
        evaluation = self.runner.evaluate_file("99", candidate, validate=validate)
        validate.assert_called_once_with(b"custom\r\n")
        self.assertEqual(evaluation.reference.verdict, "OK")

        for error, verdict in (
            (ValueError("invalid profile input"), "INVALID_INPUT"),
            (InputBudgetExceeded("geometry limit"), "SKIPPED_BUDGET"),
            (RuntimeError("validator unavailable"), "VALIDATOR_ERROR"),
        ):
            with (
                self.subTest(verdict=verdict),
                patch.object(self.runner, "_run_spec") as execute,
            ):
                rejected = self.runner.evaluate_input("99", b"custom", validate=Mock(side_effect=error))
                self.assertEqual(rejected.reference.verdict, verdict)
                execute.assert_not_called()

    def test_explicit_checker_and_legacy_fallback(self):
        def numeric(input_text, expected, actual):
            ok = float(expected) == float(actual)
            return CheckResult(ok, "OK" if ok else "WA")

        self.assertEqual(self.runner.evaluate_input("99", "sample").hacked_versions, ["99-1"])
        evaluation = self.runner.evaluate_input("99", "sample", checker=numeric)
        self.assertEqual(evaluation.versions[0].verdict, "OK")

    def test_reference_failure_stops_candidate_scoring(self):
        (self.directory / "99-correct.py").write_text("raise SystemExit(1)\n")
        evaluation = self.runner.evaluate_input("99", "sample")
        self.assertEqual(evaluation.reference.verdict, "RE")
        self.assertFalse(evaluation.versions)
        self.assertFalse(evaluation.hacked_versions)

    def test_checker_failure_stops_candidate_scoring(self):
        checker = Mock(side_effect=ValueError("reference output invalid"))
        evaluation = self.runner.evaluate_input("99", "sample", checker=checker)
        self.assertEqual(evaluation.reference.verdict, "CHECKER_ERROR")
        self.assertFalse(evaluation.versions)
        checker.assert_called_once()

    def test_problem7_default_checker_rejects_wrong_table_and_accepts_alternative(self):
        directory = self.runner.problem_dir("7")
        directory.mkdir()
        good = "0 1 1\n1 0 1\n1 1 0"
        alternative = "0 2 0\n0 0 2\n2 0 0"
        reference = directory / "7-correct.py"
        reference.write_text(f"print({good!r})\n")
        (directory / "7-1.py").write_text(f"print({alternative!r})\n")
        (directory / "7-2.py").write_text("print('0')\n")
        data = "3\n2 2 2\n"
        validate_contest_candidate(7, data.encode())
        evaluation = self.runner.evaluate_input("7", data)
        self.assertEqual([v.verdict for v in evaluation.versions], ["OK", "WA"])
        self.assertEqual(evaluation.hacked_versions, ["7-2"])
        reference.write_text("print('0')\n")
        broken = self.runner.evaluate_input("7", data)
        self.assertEqual(broken.reference.verdict, "CHECKER_ERROR")
        self.assertFalse(broken.versions)

    def test_resource_confirmation_repeats_reference_and_candidate_three_times(self):
        healthy = RunResult("OK", 0, 0.03, 0.03, "1\n", "")
        slow = RunResult("TLE", 0, 0.92, 1.5, "1\n", "")
        marginal = RunResult("TLE", 0, 0.60, 1.5, "1\n", "")
        expired = RunResult("SKIPPED_BUDGET", None, 0, 0, "", "")
        memory = RunResult("MLE", 1, 0.03, 0.03, "", "")
        for final, verdict in (
            (slow, "TLE"), (marginal, "TLE_UNCONFIRMED"),
            (expired, "SKIPPED_BUDGET"), (memory, "TLE_UNCONFIRMED"),
        ):
            samples = [healthy, slow, healthy, healthy, slow, final]
            with (
                self.subTest(verdict=verdict),
                patch("harness.runner.runner.sys.platform", "linux"),
                patch.object(self.runner, "_run_spec", side_effect=samples) as run,
            ):
                ev = self.runner.evaluate_input("99", "same input", cpu_limit_s=0.5)
                self.assertEqual(ev.versions[0].verdict, verdict)
                self.assertEqual(bool(ev.hacked_versions), verdict == "TLE")
                self.assertEqual(run.call_count, 6)
                repeats = ev.to_dict()["versions"][0]["resource_repeats"]
                self.assertEqual(len(repeats), 3)
                self.assertEqual(repeats[0]["reference"]["cpu_time_s"], healthy.cpu_time_s)
                self.assertEqual(repeats[-1]["candidate"]["status"], final.status)
                self.assertTrue(all(call.args[1] == b"same input" for call in run.call_args_list))

    def test_memory_calibration_requires_repeat_and_reference_margin(self):
        healthy = RunResult("OK", 0, 0.03, 0.03, "1\n", "", peak_rss_bytes=8 * 1024 * 1024)
        memory = RunResult("MLE", 1, 0.03, 0.03, "", "")
        for final, verdict in ((memory, "MLE"), (healthy, "MLE_UNCONFIRMED")):
            with (
                self.subTest(verdict=verdict),
                patch("harness.runner.runner.sys.platform", "linux"),
                patch.object(self.runner, "_run_spec", side_effect=[
                    healthy, memory, healthy, healthy, memory, final,
                ]),
            ):
                evaluation = self.runner.evaluate_input("99", "same input")
                self.assertEqual(evaluation.versions[0].verdict, verdict)
                self.assertEqual(len(evaluation.versions[0].resource_repeats), 3)
                self.assertEqual(evaluation.hacked_versions, [])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux resource limits")
    def test_linux_limits_distinguish_memory_wall_and_overall_deadline(self):
        memory = execute_command(
            [sys.executable, "-c", "data = bytearray(128 * 1024 * 1024)"],
            b"", memory_limit_mib=64,
        )
        self.assertEqual(memory.status, "MLE")
        self.assertIsNone(memory.wall_timeout_seconds)
        self.assertGreater(memory.peak_rss_bytes, 0)
        wall = execute_command(
            [sys.executable, "-c", "import time; time.sleep(10)"], b"", wall_timeout_s=0.15,
        )
        self.assertEqual(wall.status, "TLE")
        self.assertGreaterEqual(wall.wall_timeout_seconds, 0.15)
        budget = execute_command(
            [sys.executable, "-c", "import time; time.sleep(10)"], b"", deadline=monotonic() + 0.15,
        )
        self.assertEqual(budget.status, "SKIPPED_BUDGET")
        self.assertIsNone(budget.wall_timeout_seconds)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux process-group containment")
    def test_wall_kills_descendants(self):
        marker = self.directory / "descendant-continued"
        child = f"from pathlib import Path; import time; time.sleep(0.6); Path({str(marker)!r}).touch()"
        parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(10)"
        run = execute_command([sys.executable, "-c", parent], b"", wall_timeout_s=0.2)
        self.assertEqual(run.status, "TLE")
        sleep(0.7)
        self.assertFalse(marker.exists())


    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux process-group containment")
    def test_cpu_limit_and_normal_exit_kill_descendants_before_return(self):
        for suffix, expected_status in (("while True: pass", "TLE"), ("", "OK")):
            with self.subTest(status=expected_status):
                marker = self.directory / "descendant-continued"
                child = (
                    "from pathlib import Path; import sys, time; "
                    f"sys.stdin.buffer.read(); time.sleep(0.1); Path({str(marker)!r}).touch()"
                )
                parent = (
                    "import subprocess, sys\n"
                    f"child = subprocess.Popen([sys.executable, '-c', {child!r}], stdin=subprocess.PIPE)\n"
                    f"{suffix}\n"
                )
                run = execute_command([sys.executable, "-c", parent], b"", cpu_limit_s=0.4, wall_timeout_s=4)
                self.assertEqual(run.status, expected_status)
                self.assertIsNone(run.wall_timeout_seconds)
                if expected_status == "TLE":
                    self.assertEqual(run.signal_num, signal.SIGXCPU)
                sleep(0.3)
                self.assertFalse(marker.exists())
