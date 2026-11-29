import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from harness.evaluation_manifest import build_manifest
from harness.input_schema import InputSchema
from harness.strategies.rag_bank import RagCard
from harness.strategies.rag_recipes import recipe_inputs
from harness.v7_evaluation import ARMS, collect_replies, run_evaluation, verify_split


def archive(path, count, prefix, duplicate=None):
    with ZipFile(path, "w") as bundle:
        for i in range(1, count + 1):
            if duplicate is not None and i == 1:
                token = duplicate
            else:
                token = f"{prefix}-{i}"
            bundle.writestr(f"set/{i}/statement.md", f"# {token}\nOne integer from 1 to 3.\n\n**Input**\n```\n1\n```\n**Output**\n```\n{token}\n```\n")
            bundle.writestr(f"set/{i}/{i}-correct.py", f"print({token!r})\n")
            for version in range(1, 6):
                bundle.writestr(f"set/{i}/{i}-{version}.py", f"print({token!r}, {version})\n")


class EvaluationTest(unittest.TestCase):
    def test_array_recipe_fits_count_and_bounds(self):
        schema = InputSchema.from_config({"fields": [
            {"name": "n", "min": 1, "max": 4},
            {"repeat": "n", "fields": [{"name": "x", "min": -1, "max": 2}]},
        ]})
        card = RagCard.from_dict({"card_id": "synthetic", "input_shape": "array", "verdict": "TLE"})
        data = list(recipe_inputs(card, schema))
        self.assertIn(b"4\n2 1 0 -1\n", data)
        for case in data:
            schema.validate(case)

    def test_same_statement_and_reference_in_different_sets_stays_out_of_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev, dev20, final = [root / f"{name}.zip" for name in ("dev", "dev20", "final")]
            archive(dev, 10, "dev")
            archive(dev20, 20, "extended", duplicate="final-1")
            archive(final, 5, "final")
            for seed in range(8):
                manifest = build_manifest(dev, dev20, final, seed)
                self.assertNotIn("1", manifest["dev20_holdout"])
                self.assertNotIn("1", manifest["dev20_training"])
                self.assertIn("1", manifest["dev20_excluded"])
                self.assertEqual(len(manifest["dev20_holdout"]), 7)
            duplicate = next(iter(manifest["dev20_holdout"]))
            manifest["dev20_training"][duplicate] = manifest["dev20_holdout"][duplicate]
            with self.assertRaisesRegex(ValueError, "disjoint"):
                verify_split(manifest, {str(i) for i in range(1, 21)})

    def test_live_trace_can_become_an_offline_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "qwen-responses.jsonl"
            events = [{"phase": "bootstrap", "response": {"a": 1}},
                      {"phase": "edge", "response": {"b": 2}},
                      {"phase": "synth", "target_version": "7-2", "response": {"c": 3}}]
            trace.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
            result = {}
            collect_replies(trace, "7", result)
        self.assertEqual(result, {"bootstrap_replies": {"7": [{"a": 1}]},
                                  "edge_case_replies": {"7": {"b": 2}},
                                  "synth_replies": {"7-2": [{"c": 3}]}})

    def test_three_arms_use_frozen_data_and_confirm_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev, dev20, final = [root / f"{name}.zip" for name in ("dev", "dev20", "final")]
            archive(dev, 10, "dev")
            archive(dev20, 20, "extended")
            archive(final, 5, "final")
            manifest = build_manifest(dev, dev20, final, 27)
            pid = next(iter(manifest["dev20_holdout"]))
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            index = root / "bank.json"
            index.write_text(json.dumps({"schema_version": 1, "bank_version": "unit", "cards": []}), encoding="utf-8")
            recorded = root / "replies.json"
            reply = {"answer_kind": "exact", "input_schema": {"kind": "records", "fields": [{"name": "x", "min": 1, "max": 3}]},
                     "invalid_inputs": ["0\n", "4\n"]}
            recorded.write_text(json.dumps({arm: {"bootstrap_replies": {pid: [reply]}} for arm in ARMS}), encoding="utf-8")
            report = run_evaluation(dev20, manifest_path, index, root / "run", seconds=10, token_budget=500,
                                    seed=27, replies_path=recorded, task_ids=[pid], max_runner_launches=60)
            self.assertEqual(report["mode"], "offline_replay")
            self.assertEqual(set(report["tasks"][pid]), set(ARMS))
            for arm, result in report["summary"].items():
                with self.subTest(arm=arm):
                    self.assertGreater(result["confirmed_versions"], 0)
                    self.assertEqual(result["qwen_requests"], 0)
                    self.assertLessEqual(result["runner_launches"], 60)
