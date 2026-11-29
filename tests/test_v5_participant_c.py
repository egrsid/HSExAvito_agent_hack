import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from countertests import save_candidate
from harness.confirmation import Confirmation, confirm_with_runner
from harness.replay import replay_candidate
from harness.report import run_autonomous_pipeline
from harness.runner import ProblemRunner
from harness.runner.executor import RunResult
from harness.runner.runner import _calibrate_tle
from harness.strategies.qwen_client import call_qwen


def fixture(root: Path, pid: str) -> None:
    task = root / pid
    task.mkdir()
    (task / "statement.md").write_text("**Input**\n```\n2\n```\n**Output**\n```\n2\n```\n", encoding="utf-8")
    (task / "profile.json").write_text(json.dumps({
        "input": {"kind": "integer_tokens", "count": 1, "min": 1, "max": 4},
        "output": {"kind": "exact"},
    }), encoding="utf-8")
    (task / f"{pid}-correct.py").write_text("print(int(input()))\n", encoding="utf-8")
    (task / f"{pid}-1.py").write_text("print(5)\n", encoding="utf-8")


class SchedulingTests(unittest.TestCase):
    def test_standalone_confirmation_only_reports_the_requested_version(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            fixture(problems, "A")
            fixture(problems, "B")
            report = run_autonomous_pipeline(problems, root / "work", seconds=5,
                                             versions=["B-1"], candidate=(b"2\n", "WA"))
            self.assertEqual(set(report["tasks"]), {"B"})
            result = report["tasks"]["B"]["versions"]["B-1"]
            self.assertEqual((result["status"], result["phase"]), ("hacked", "confirmation"))
            self.assertTrue(Path(result["replay_manifest"]).is_file())
            with self.assertRaisesRegex(ValueError, "requires an explicit"):
                run_autonomous_pipeline(problems, root / "mle", seconds=5,
                                        versions=["B-1"], candidate=(b"2\n", "MLE"))

    def test_checkpoint_contains_confirmed_input_and_resumes_it(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            fixture(problems, "F")
            work = root / "work"
            report = run_autonomous_pipeline(problems, work, mode="zero-llm", seconds=5)
            out = report["tasks"]["F"]["versions"]["F-1"]
            self.assertEqual(out["status"], "hacked")
            self.assertGreaterEqual(out["confirmation_attempts"], 2)
            self.assertEqual(out["counters"]["executed"], 1)
            self.assertTrue(Path(out["replay_manifest"]).is_file())
            self.assertIsNotNone(replay_candidate(Path(out["replay_manifest"]), seconds=5).data)
            resumed = run_autonomous_pipeline(problems, work, mode="zero-llm", seconds=5)
            restored = resumed["tasks"]["F"]["versions"]["F-1"]
            self.assertTrue(restored["resumed"])
            self.assertEqual(restored["counters"], out["counters"])
            self.assertEqual(resumed["tasks"]["F"]["profile_source"], report["tasks"]["F"]["profile_source"])

    def test_confirmation_timeout_does_not_suppress_same_case_in_refinement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            fixture(problems, "F")
            calls = []

            def confirm(runner, profile, data, version, verdict, **kwargs):
                calls.append(data)
                if len(calls) == 1:
                    return Confirmation(None, "Confirmation deadline exceeded", 1)
                return confirm_with_runner(runner, profile, data, version, verdict, **kwargs)

            with patch("harness.report.confirm_with_runner", side_effect=confirm):
                report = run_autonomous_pipeline(problems, root / "work", mode="zero-llm", seconds=6, max_fuzzer_cases=0)
            self.assertEqual(calls, [b"2\n", b"2\n"])
            self.assertEqual(report["tasks"]["F"]["versions"]["F-1"]["status"], "hacked")

    def test_interrupted_candidate_publish_leaves_no_partial_path(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            with patch.object(Path, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                save_candidate(work, "1-1", b"2\n", "WA", "different output")
            self.assertEqual(list((work / "candidates").glob("*/*.in")), [])
            saved = save_candidate(work, "1-1", b"2\n", "WA", "different output")
            self.assertEqual(saved.read_bytes(), b"2\n")

    def test_interrupt_after_one_task_preserves_checkpoint_and_resumes_open_version(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            fixture(problems, "A")
            fixture(problems, "B")
            work = root / "work"
            evaluate = ProblemRunner.evaluate_input

            def interrupt(runner, problem, *args, **kwargs):
                if problem == "B":
                    raise KeyboardInterrupt
                return evaluate(runner, problem, *args, **kwargs)

            with patch.object(ProblemRunner, "evaluate_input", interrupt), self.assertRaises(KeyboardInterrupt):
                run_autonomous_pipeline(problems, work, mode="zero-llm", seconds=8)
            checkpoint = json.loads((work / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["tasks"]["A"]["versions"]["A-1"]["status"], "hacked")
            self.assertEqual(checkpoint["tasks"]["B"]["versions"]["B-1"]["status"], "open")
            resumed = run_autonomous_pipeline(problems, work, mode="zero-llm", seconds=8)
            self.assertTrue(resumed["tasks"]["A"]["versions"]["A-1"]["resumed"])
            self.assertEqual(resumed["tasks"]["B"]["versions"]["B-1"]["status"], "hacked")

    def test_bootstrap_cannot_take_the_next_tasks_local_round(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            problems.mkdir()
            fixture(problems, "A")
            fixture(problems, "B")
            (problems / "A" / "profile.json").unlink()
            with patch.dict("os.environ", {"TEAM_API_KEY": "stub"}), patch(
                "harness.strategies.qwen_client.urlopen", side_effect=lambda *a, **k: sleep(4),
            ):
                t0 = monotonic()
                report = run_autonomous_pipeline(problems, root / "work", seconds=2, max_fuzzer_cases=1)
            self.assertLess(monotonic() - t0, 3.0)
            self.assertEqual(report["tasks"]["B"]["versions"]["B-1"]["status"], "hacked")

    def test_qwen_timeout_bounds_the_whole_request_including_read(self):
        with patch("harness.strategies.qwen_client.urlopen", side_effect=lambda *a, **k: sleep(1)):
            t0 = monotonic()
            with self.assertRaisesRegex(ValueError, "deadline|timed out"):
                call_qwen("test", {}, api_key="stub", timeout=0.06)
            self.assertLess(monotonic() - t0, 0.50)

    def test_calibration_requires_cpu_margin_in_every_pair(self):
        ref = RunResult("OK", 0, 0.1, 0.2, "1", "")
        noisy = RunResult("TLE", -9, 0.5, 7.0, "", "", wall_timeout_seconds=7.0)
        slow = RunResult("TLE", -9, 3.8, 4.0, "", "")
        self.assertEqual(_calibrate_tle([ref] * 3, [slow, noisy, slow], 2)[0], "TLE_UNCONFIRMED")
        self.assertEqual(_calibrate_tle([ref] * 3, [slow] * 3, 2)[0], "TLE")


if __name__ == "__main__":
    unittest.main()
