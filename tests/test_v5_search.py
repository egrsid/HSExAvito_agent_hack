from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harness.checkers.base import check_default_tokens
from harness.input_schema import InputSchema
from harness.runner import ProblemRunner
from harness.strategies import final_search
from harness.strategies.generator_synthesis import run_generator_synthesis
from harness.strategies.signals import analyze_variant
from harness.strategies.universal_fuzzer import generate_universal_cases
from harness.task_profile import TaskProfile


class StructuredSearchTest(unittest.TestCase):
    def test_counted_records_are_generated_without_statement_samples(self):
        schema = InputSchema.from_config({"fields": [
            {"name": "n", "min": 1, "max": 4},
            {"repeat": "n", "fields": [{"name": "x", "min": -2, "max": 2}]},
        ]})
        cases = list(generate_universal_cases(
            "A counted list", [], schema.validate, schema=schema, seed=17,
            max_input_bytes=100, max_cases=64,
        ))
        rows = [tuple(map(int, case.split())) for case in cases]
        self.assertTrue({(1, -2), (1, 0), (1, 2), (2, -2, 2)} <= set(rows))
        self.assertTrue(all(row[0] == len(row) - 1 for row in rows))
        self.assertEqual(len(rows), len(set(rows)))

    def test_nested_records_keep_both_counts_and_local_bounds(self):
        schema = InputSchema.from_config({"fields": [
            {"name": "t", "min": 1, "max": 2},
            {"repeat": "t", "sum_max": {"n": 4}, "fields": [
                {"name": "n", "min": 1, "max": 3},
                {"repeat": "n", "fields": [{"name": "x", "min": 1, "max": "n"}]},
            ]},
        ]})
        def series(label):
            return list(generate_universal_cases(
                label, [], schema.validate, schema=schema, seed=27,
                max_input_bytes=100, max_cases=35,
            ))
        cases = series("Task W")
        self.assertEqual(cases, series("Task 106"))
        self.assertTrue(any(case.split()[0] == b"2" for case in cases))
        for case in cases:
            schema.validate(case)

    def test_small_literal_in_changed_comparison_is_a_boundary(self):
        card = analyze_variant("if x <= 2:\n    print(x)", "if x < -2:\n    print(x)", "py")
        self.assertIn(-2, card.suspect_constants)
        self.assertIn("COMPARISON_BOUNDARY", {signal.code for signal in card.signals})


class SynthesisFeedbackTest(unittest.TestCase):
    def test_next_round_receives_rejection_and_actual_target_observation(self):
        def reply(hypothesis, cases):
            return {"choices": [{"message": {"content": json.dumps({
                "family": "integer boundary", "hypothesis": hypothesis, "cases": cases,
            })}}]}

        checked_messages = []
        tried_seen = []
        def next_reply(_prompt, payload, **kwargs):
            checked_messages.extend(payload["previous_attempts"])
            tried_seen.extend(payload.get("tried_families", []))
            return reply("equal to three", ["3\n"])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "X"
            directory.mkdir()
            ref, var = "print(int(input()))\n", "n=int(input())\nprint(22 if n == 3 else n)\n"
            for name, source in (("correct", ref), ("1", var), ("2", var)):
                (directory / f"X-{name}.py").write_text(source, encoding="utf-8")
            runner = ProblemRunner(root, cache_dir=root / "cache")
            schema = InputSchema.from_config({"fields": [{"name": "x", "min": 1, "max": 3}]})
            profile = TaskProfile("X", schema.validate, check_default_tokens, schema=schema)
            card = analyze_variant(ref, var, "py")
            target = ("X", "X-1", "Single integer", ref, var, card, profile, runner)
            first = run_generator_synthesis(
                *target, open_versions=["X-1", "X-2"], max_iterations=1,
                raw_replies=[reply("near two", ["20\n", "2\n", "2\n"])],
            )
            with patch("harness.strategies.generator_synthesis.call_qwen", side_effect=next_reply):
                second = run_generator_synthesis(
                    *target, open_versions=["X-1", "X-2"], max_iterations=1,
                    previous_iterations=first.iterations,
                )
            replay = run_generator_synthesis(
                *target, open_versions=["X-1", "X-2"], max_iterations=2,
                raw_replies=[reply("near two", ["20\n", "2\n", "2\n"]), reply("equal to three", ["3\n"])],
            )

        self.assertEqual(set(second.hacked_inputs), {"X-1", "X-2"})
        self.assertEqual(replay.hacked_inputs, second.hacked_inputs)
        self.assertEqual(first.iterations[0].to_dict()["checked_count"], 1)
        self.assertIn("20", checked_messages[0]["validation_errors"][0])
        self.assertEqual(checked_messages[0]["target_observations"][0]["verdict"], "OK")
        self.assertEqual(tried_seen, ["integer boundary"])
        self.assertEqual(second.iterations[0].iteration, 2)

    def test_repeated_family_triggers_switch_feedback(self):
        def reply(cases):
            return {"choices": [{"message": {"content": json.dumps({
                "family": "same boundary", "hypothesis": "repeat", "cases": cases,
            })}}]}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "X"
            directory.mkdir()
            ref, var = "print(int(input()))\n", "n=int(input())\nprint(22 if n == 3 else n)\n"
            for name, source in (("correct", ref), ("1", var)):
                (directory / f"X-{name}.py").write_text(source, encoding="utf-8")
            runner = ProblemRunner(root, cache_dir=root / "cache")
            schema = InputSchema.from_config({"fields": [{"name": "x", "min": 1, "max": 3}]})
            profile = TaskProfile("X", schema.validate, check_default_tokens, schema=schema)
            card = analyze_variant(ref, var, "py")
            res = run_generator_synthesis(
                "X", "X-1", "Single integer", ref, var, card, profile, runner,
                open_versions=["X-1"], max_iterations=2,
                raw_replies=[reply(["1\n"]), reply(["2\n"])],
            )
        self.assertIn("already tested", res.iterations[1].feedback)


class OpenFinalSearchTest(unittest.TestCase):
    def test_tree_generation_preserves_structure_with_permuted_ids(self):
        cases = list(final_search.generate_final_cases("3", seed=27, limit=40))
        self.assertTrue(any(case.data == b"0\n" for case in cases))
        permuted = False
        for case in cases:
            tokens = case.data.split()
            n = int(tokens[0])
            if not n:
                self.assertEqual(len(tokens), 1)
                continue
            root = tokens[1]
            self.assertEqual(len(tokens), 2 + 5 * n)
            nodes = {tokens[i]: tokens[i + 2:i + 4] for i in range(2, len(tokens), 5)}
            self.assertEqual(set(nodes), {str(v).encode() for v in range(1, n + 1)})
            pending, seen = [root], set()
            while pending:
                node = pending.pop()
                self.assertNotIn(node, seen)
                seen.add(node)
                pending.extend(child for child in nodes[node] if child != b"null")
            self.assertEqual(len(seen), n)
            permuted |= root != b"1"
        self.assertTrue(permuted)

    def test_small_final_run_keeps_credited_and_finds_two_versions_on_one_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "final" / "1"
            task.mkdir(parents=True)
            (task / "statement.md").write_text("# Сортировка слиянием\n", encoding="utf-8")
            versions = {
                "correct": "input()\nprint(*sorted(map(int, input().split())))\n",
                "1": "print(0)\n", "2": "print(1)\n", "3": "print(2)\n",
            }
            for name, source in versions.items():
                (task / f"1-{name}.py").write_text(source, encoding="utf-8")
            report = final_search.run_final_search(task.parent, root / "run", credited={"1-3"}, limit=2)
            results = report["tasks"]["1"]["versions"]
            self.assertEqual(results["1-3"]["status"], "credited")
            for vid in ("1-1", "1-2"):
                self.assertEqual(results[vid]["verdict"], "WA")
                self.assertEqual(Path(results[vid]["candidate"]).read_bytes(), b"0\n\n")
            self.assertEqual(results["1-1"]["sha256"], results["1-2"]["sha256"])

    def test_open_final_generators_cover_extended_wa_boundaries_within_default_limit(self):
        merge = list(final_search.generate_final_cases("1", seed=27, limit=12))
        self.assertTrue(any(c.data.startswith(b"7\n") for c in merge))
        self.assertTrue(any(c.data.startswith(b"4\n2 1 3 4") for c in merge))

        radio = list(final_search.generate_final_cases("2", seed=27, limit=32))
        radio_families = [c.family for c in radio]
        self.assertIn("odd cycle", radio_families)
        self.assertIn("full-range diagonal optimum", radio_families)
        self.assertLess(radio_families.index("odd cycle"), radio_families.index("full-range diagonal optimum"))

        seg = list(final_search.generate_final_cases("5", seed=27, limit=16))
        seg_families = {c.family for c in seg}
        self.assertIn("long-range mask cancellation", seg_families)
        self.assertIn("prefix-xor bucket eviction", seg_families)

    def test_next_hypothesis_skips_already_tried_families(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "final" / "1"
            task.mkdir(parents=True)
            (task / "statement.md").write_text("# Сортировка слиянием\n", encoding="utf-8")
            ref = "n = int(input())\nif n: print(*sorted(map(int, input().split())))\n"
            for name in ("correct", "1"):
                (task / f"1-{name}.py").write_text(ref, encoding="utf-8")
            report = final_search.run_final_search(task.parent, root / "run", limit=2)
            v1 = report["tasks"]["1"]["versions"]["1-1"]
            self.assertEqual(v1["status"], "open")
            self.assertNotIn(v1["next_hypothesis"], v1["tried_families"])


if __name__ == "__main__":
    unittest.main()
