import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harness.checkers.base import check_default_tokens
from harness.input_schema import InputSchema
from harness.runner import ProblemRunner
from harness.report import run_autonomous_pipeline
from harness.strategies.generator_synthesis import run_generator_synthesis
from harness.strategies.signals import analyze_variant
from harness.task_profile import TaskProfile


class V7SearchTest(unittest.TestCase):
    def test_unseen_task_emits_candidates_for_independent_confirmation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "Arbitrary"
            task.mkdir()
            (task / "statement.md").write_text("**Input**\n```\n2\n```\n**Output**\n```\n2\n```\n", encoding="utf-8")
            (task / "profile.json").write_text(json.dumps({
                "input": {"kind": "integer_tokens", "count": 1, "min": 1, "max": 4},
                "output": {"kind": "exact"},
            }), encoding="utf-8")
            (task / "Arbitrary-correct.py").write_text("print(int(input()))\n", encoding="utf-8")
            for number in (1, 2):
                (task / f"Arbitrary-{number}.py").write_text("x=int(input())\nprint(0 if x==4 else x)\n", encoding="utf-8")
            report = run_autonomous_pipeline(task, root / "work", mode="zero-llm", seed=17, seconds=8, max_fuzzer_cases=12)
            task_report = report["tasks"]["Arbitrary"]
            for version in ("Arbitrary-1", "Arbitrary-2"):
                candidate = task_report["versions"][version]["search_candidate"]
                self.assertEqual(candidate["status"], "needs_confirmation")
                self.assertEqual(candidate["variant_id"], version)
                self.assertEqual(candidate["seed"], 17)
                self.assertEqual(candidate["task_fingerprint"], task_report["task_fingerprint"])
                data = Path(candidate["input_path"]).read_bytes()
                self.assertEqual(data, b"4\n")
                self.assertEqual(candidate["input_sha256"], sha256(data).hexdigest())

    def test_same_family_can_change_scale_without_repeating_checked_bytes(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            task = base / "U"
            task.mkdir()
            ref = "print(int(input()))\n"
            code = "x=int(input())\nprint(-1 if x == 3 else x)\n"
            for suffix, source in (("correct", ref), ("1", code), ("2", code)):
                (task / f"U-{suffix}.py").write_text(source, encoding="utf-8")
            schema = InputSchema.from_config({"fields": [{"name": "x", "min": 1, "max": 4}]})
            profile = TaskProfile("U", schema.validate, check_default_tokens, schema=schema)
            runner = ProblemRunner(base, cache_dir=base / "cache")
            result = run_generator_synthesis(
                "U", "U-1", "One integer", ref, code, analyze_variant(ref, code, "py"), profile, runner,
                open_versions=["U-1", "U-2"], max_iterations=2, seed=12,
                raw_replies=[
                    {"family": "boundary", "parameters": {"x": 2}, "cases": ["2\n"]},
                    {"family": "Boundary", "parameters": {"x": 3}, "cases": ["2\n", "3\n"]},
                ],
            )
        self.assertEqual([item.checked_count for item in result.iterations], [1, 1])
        self.assertEqual(result.iterations[1].parameters, {"x": 3})
        self.assertEqual(result.iterations[1].duplicate_count, 1)
        self.assertEqual(set(result.hacked_inputs), {"U-1", "U-2"})
        self.assertEqual(result.provenance["U-2"]["seed"], 13)


if __name__ == "__main__":
    unittest.main()
