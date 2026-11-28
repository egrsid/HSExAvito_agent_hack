"""Tests for Strategies 3, 4, 5, 7, and 10 from concepts_brief.md."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from harness.runner import ProblemRunner
from harness.strategies import (
    QwenUsage,
    StrategyHistory,
    apply_mutations,
    expand_parametric_values,
    generate_valid_tournaments,
    plan_next_allocations,
    run_parametric_sweep,
    run_semantic_boundaries,
)

CXX_AVAILABLE = any(shutil.which(name) for name in ("g++", "clang++", "c++"))

class TestStrategy7Mutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = ProblemRunner()

    @unittest.skipUnless(CXX_AVAILABLE, "C++ compiler required")
    def test_problem8_swap_s_t_finds_8_1(self) -> None:
        # Chain 1-2-3 with S=1, T=3 -> 8-1 passes; swapping S and T -> S=3, T=1 hacks 8-1!
        base = "3 2\n1 2\n2 3\n1 3\n"
        muts = {m.name: m.input_text for m in apply_mutations("8", base)}
        self.assertIn("swap_s_t", muts)
        self.assertIn("flip_edges", muts)
        self.assertIn("reverse_vertex_ids", muts)

        ev = self.runner.evaluate_input("8", muts["swap_s_t"], input_name="swap_s_t")
        self.assertEqual(ev.reference.verdict, "OK")
        self.assertIn("8-1", ev.hacked_versions)

    def test_problem5_circular_shift_preserves_reference_answer(self) -> None:
        base = "2\n9 0 17 0\n10 30 18 15\n"
        ref_base = self.runner.evaluate_input("5", base).reference.stdout_preview
        muts = apply_mutations("5", base)
        self.assertGreaterEqual(len(muts), 3)
        for m in muts:
            ev = self.runner.evaluate_input("5", m.input_text, input_name=m.name)
            self.assertEqual(ev.reference.verdict, "OK")
            self.assertEqual(ev.reference.stdout_preview, ref_base, f"Shift {m.name} changed answer")

    @unittest.skipUnless(CXX_AVAILABLE, "C++ compiler required")
    def test_problem10_mutations_preserve_reference_answer(self) -> None:
        base = "4 1 1\n0 0\n6 0\n6 6\n0 6\n"
        ref_base = self.runner.evaluate_input("10", base).reference.stdout_preview
        muts = apply_mutations("10", base)
        self.assertGreaterEqual(len(muts), 4)
        for m in muts:
            ev = self.runner.evaluate_input("10", m.input_text, input_name=m.name)
            self.assertEqual(ev.reference.verdict, "OK")
            self.assertEqual(ev.reference.stdout_preview, ref_base)


class TestStrategy5ConstructiveTournaments(unittest.TestCase):
    def test_generated_tournaments_are_valid_and_pass_reference(self) -> None:
        runner = ProblemRunner()
        cases = generate_valid_tournaments(sizes=(5, 6), per_size=5, seed=7)
        self.assertEqual(len(cases), 10)
        for idx, inp in enumerate(cases[:4]):
            ev = runner.evaluate_input("7", inp, input_name=f"gen7_{idx}")
            self.assertEqual(ev.reference.verdict, "OK")


class TestStrategy3SemanticBoundaries(unittest.TestCase):
    def test_semantic_boundaries_catches_problem5_variants(self) -> None:
        runner = ProblemRunner()
        fake_qwen = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "boundaries": [
                                    {
                                        "name": "equal_open_close_24h",
                                        "input": "1\n0 0 0 0",
                                        "why": "24-hour open cashier",
                                    },
                                    {
                                        "name": "midnight_wrap",
                                        "input": "1\n23 0 2 0",
                                        "why": "interval crosses midnight",
                                    },
                                ]
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620},
        }
        rep = run_semantic_boundaries("5", runner, raw_reply=fake_qwen)
        self.assertEqual(rep.usage.prompt_tokens, 500)
        self.assertEqual(rep.boundaries_received, 2)
        self.assertIn("5-1", rep.hacked_versions)


class TestStrategy4ParametricSweep(unittest.TestCase):
    def test_expand_neighbors(self) -> None:
        vals = expand_parametric_values([300], add_neighbors=True)
        self.assertEqual(vals, ["299", "300", "301"])

    def test_parametric_sweep_catches_problem1_threshold_300(self) -> None:
        runner = ProblemRunner()
        fake_qwen = {
            "assumption": "1-2 hardcodes z=300 loop bound",
            "parameter": "k1",
            "template": "{param} 1 {param} 1 1",
            "values": [300],
            "explanation": "Sweep around z=300 threshold",
        }
        rep = run_parametric_sweep("1", "1-2", runner, raw_reply=fake_qwen, add_neighbors=True)
        self.assertEqual(rep.values_tested, ["299", "300", "301"])
        self.assertIn("1-2", rep.hacked_versions)


class TestStrategy10AdaptiveScheduler(unittest.TestCase):
    def test_skips_solved_problems_and_preserves_exploration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist = StrategyHistory(Path(tmp) / "history.json")
            # Problems 1, 4, 5 are fully solved (5/5)
            solved = {f"{p}-{k}" for p in (1, 4, 5) for k in range(1, 6)}
            # Simulate 3 attempts on problem 8 already
            for i in range(3):
                hist.record_run(
                    problem_id="8",
                    strategy="parametric_sweep",
                    family_note=f"fam_{i}",
                    usage=QwenUsage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
                    new_hacks=["8-1"] if i == 0 else [],
                )
            plan = plan_next_allocations(solved, hist, budget=6)
            pids = [p for p, _ in plan]
            # Never schedules fully solved problems 1, 4, 5
            for solved_p in ("1", "4", "5"):
                self.assertNotIn(solved_p, pids)
            # Untouched problems with open versions get scheduled before repeating problem 8
            self.assertIn("3", pids)
            self.assertIn("2", pids)
            # Metrics track tokens and hacks per 10k input tokens
            metrics = hist.metrics()
            self.assertEqual(metrics["usage"]["prompt_tokens"], 3000)
            self.assertEqual(metrics["total_new_hacks"], 1)
            self.assertGreater(metrics["new_hacks_per_10k_input_tokens"], 0.0)


if __name__ == "__main__":
    unittest.main()
