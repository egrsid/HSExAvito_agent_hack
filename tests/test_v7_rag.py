import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from harness.rag_bank import build_bank
from harness.report import run_autonomous_pipeline
from harness.strategies.rag import RagIndex
from harness.strategies.signals import analyze_variant
from harness.task_profile import load_declarative_profile


class RagIntegrationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dev = self.root / "dev"
        self.holdout = self.root / "holdout"
        self.source = self.make_task(self.dev, "11", "Add all values in the sequence.", "x for x in a if x < 2")
        self.target = self.make_task(self.holdout, "12", "Count odd entries.", "x % 2 == 1 for x in a if x < 1",
                                     reference="x % 2 == 1 for x in a")
        candidate = self.root / "input.in"
        candidate.write_bytes(b"1\n3\n")
        self.records = [{
            "split": "dev", "task_id": "11", "version_id": "11-1", "id": "comparison",
            "family": "Equal array", "signals": ["COMPARISON_BOUNDARY"],
            "hint": "Check the interval boundary on equal integers.", "recipe": "equal-array",
            "input": str(candidate),
        }]
        self.manifest = {
            "schema": 1,
            "dev": {"11": self.entry(self.source)},
            "dev20_training": {},
            "dev20_holdout": {"12": self.entry(self.target)},
            "open_final": {},
        }

    @staticmethod
    def make_task(root, pid, statement, expression, *, reference="a"):
        task = root / pid
        task.mkdir(parents=True)
        (task / "statement.md").write_text(statement, encoding="utf-8")
        read = "input()\na = list(map(int, input().split()))\n"
        (task / f"{pid}-correct.py").write_text(read + f"print(sum({reference}))\n", encoding="utf-8")
        (task / f"{pid}-1.py").write_text(read + f"print(sum({expression}))\n", encoding="utf-8")
        schema = {"kind": "records", "fields": [
            {"name": "n", "min": 1, "max": 4},
            {"repeat": "n", "fields": [{"name": "x", "min": 0, "max": 3}]},
        ]}
        (task / "profile.json").write_text(json.dumps({"input": schema, "output": {"kind": "exact"}}))
        return task

    @staticmethod
    def entry(task):
        return {
            "versions": [f"{task.name}-1"],
            "sha256": {
                file.name: sha256(file.read_bytes()).hexdigest()
                for file in task.iterdir() if file.name != "profile.json"
            },
        }

    def index(self):
        bank = build_bank(self.manifest, {"dev": self.dev}, self.records, self.root / "cache")
        path = self.root / "bank.json"
        path.write_text(json.dumps(bank), encoding="utf-8")
        return RagIndex.load(path)

    def test_recipe_finds_wa_before_online_generation(self):
        index = self.index()
        with patch("harness.report.synthesize_edge_cases_with_qwen", side_effect=AssertionError("online edge call")):
            report = run_autonomous_pipeline(
                self.holdout, self.root / "work", seconds=30, token_budget=0,
                max_fuzzer_cases=0, rag_mode="recipes", rag_index=index, verify_candidates=True,
            )
        task = report["tasks"]["12"]
        self.assertEqual(task["versions"]["12-1"]["phase"], "phase2_rag_recipe")
        self.assertEqual(task["rag_recipes"][0]["card_ids"], ["comparison"])
        self.assertTrue(report["benchmark"]["repeats"]["12/12-1"]["confirmed"])
        self.assertEqual(report["token_budget"]["calls"], 0)

    def test_cards_reach_prompt_and_tried_family_excludes_them(self):
        index = self.index()
        profile, _ = load_declarative_profile(self.target, "12")
        reference = (self.target / "12-correct.py").read_text()
        source = (self.target / "12-1.py").read_text()
        suspect = analyze_variant(reference, source, "py")
        statement = (self.target / "statement.md").read_text()
        self.assertEqual(index.retrieve(statement, reference, profile.schema, suspect, ["equal_array"]), ())
        self.assertEqual(index.retrieve(statement, reference, None, suspect, []), ())
        original = (self.source / "statement.md").read_text()
        self.assertEqual(index.retrieve(f" {original} \n", reference, profile.schema, suspect, []), ())
        with (
            patch("harness.report.synthesize_edge_cases_with_qwen", return_value=([], None)),
            patch("harness.strategies.generator_synthesis.call_qwen", side_effect=RuntimeError("offline")) as qwen,
        ):
            report = run_autonomous_pipeline(
                self.holdout, self.root / "work", seconds=30, max_fuzzer_cases=0,
                max_synth_iters=1, rag_mode="cards", rag_index=index,
            )
        payload = qwen.call_args.args[1]
        self.assertEqual(payload["rag_cards"][0]["id"], "comparison")
        attempt = report["tasks"]["12"]["synthesis_rounds"]["12-1"][0]
        self.assertEqual(attempt["retrieval"]["card_ids"], ["comparison"])

    def test_bank_rejects_holdout_and_duplicate_source_files(self):
        self.manifest["dev20_holdout"]["11"] = self.entry(self.source)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.index()
        self.records[0]["split"] = "dev20_holdout"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.index()


if __name__ == "__main__":
    unittest.main()
