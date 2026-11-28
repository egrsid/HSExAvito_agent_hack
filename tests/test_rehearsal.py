import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class RehearsalTests(unittest.TestCase):
    def test_cli_reports_new_tasks_without_claiming_unchecked_mismatches(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "problems"
            for pid in ("arith-A", "many-answers", "broken"):
                task = problems / pid
                task.mkdir(parents=True)
                (task / "statement.md").write_text(
                    "**Input**\n\n```\n1\n```\n\n**Output**\n\n```\n1\n```\n",
                    encoding="utf-8",
                )
                if pid != "broken":
                    (task / f"{pid}-correct.py").write_text("print(int(input()))\n", encoding="utf-8")
                    (task / f"{pid}-1.py").write_text("print(1)\n", encoding="utf-8")
                    (task / f"{pid}-2.py").write_text("print(int(input()))\n", encoding="utf-8")
            (problems / "arith-A" / "rehearsal.json").write_text(
                '{"output":"tokens","integer_ranges":[[1,4]]}', encoding="utf-8",
            )
            # A valid alternative has different tokens from both the example and reference.
            (problems / "many-answers" / "many-answers-1.py").write_text("print(2)\n", encoding="utf-8")
            output = root / "result"
            command = [
                sys.executable, "-B", "-m", "harness", "--problems-dir", str(problems),
                "--cache-dir", str(root / "cache"), "rehearse", "--output", str(output),
                "--cases", "3",
            ]
            process = subprocess.run(command, capture_output=True, check=False,
                                     env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=30)
            self.assertEqual(process.returncode, 1, process.stderr.decode("utf-8"))
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report, json.loads(process.stdout))
            self.assertEqual(report["tasks"]["broken"]["status"], "task_error")
            arithmetic = report["tasks"]["arith-A"]
            self.assertEqual(arithmetic["status"], "completed")
            version = arithmetic["versions"]["arith-A-1"]
            self.assertEqual(version["status"], "local_mismatch")
            self.assertEqual((output / version["input"]).read_bytes(), b"4\n")
            self.assertEqual(arithmetic["versions"]["arith-A-2"]["status"], "matched")
            unknown = report["tasks"]["many-answers"]
            self.assertEqual(unknown["status"], "needs_checker")
            self.assertEqual(unknown["versions"]["many-answers-1"]["status"], "needs_review")
            self.assertFalse((output / "many-answers").exists())
