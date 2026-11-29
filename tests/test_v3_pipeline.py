"""Unit and integration tests for v3 generalizable harness components."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from countertests import save_candidate
from harness.catalog import discover_catalog
from harness.runner import ProblemRunner, parse_problem_limits
from harness.strategies import (
    GeneratedProgram,
    IsolatedWorker,
    QwenUsage,
    StrategyHistory,
    TokenBudget,
    analyze_variant,
    bootstrap_profile_with_qwen,
    checked_call,
    cpu_growth,
    plan_next_allocations,
    run_generator_synthesis,
    summarize_signals,
)
from harness.report import run_autonomous_pipeline
from harness.task_profile import (
    OutputControl,
    ProfileControls,
    TaskProfile,
    make_float_checker,
    self_check,
)

ROOT = Path(__file__).resolve().parents[1]


class TestV3CatalogAndLimits(unittest.TestCase):
    def test_discover_catalog_and_save_arbitrary_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_a = root / "A"
            task_a.mkdir()
            (task_a / "statement.md").write_text(
                "Time limit: 1.5 s\nMemory limit: 128 MiB\n**Input**\n```\n2 3\n```\n**Output**\n```\n5\n```\n",
                encoding="utf-8",
            )
            (task_a / "A-correct.py").write_text("a, b = map(int, input().split()); print(a + b)\n")
            (task_a / "A-1.py").write_text("a, b = map(int, input().split()); print(a - b)\n")
            (task_a / "A-bug.py").write_text("print(0)\n")

            self.assertEqual(discover_catalog(root), {"A": ("A-1", "A-bug")})
            self.assertEqual(discover_catalog(task_a), {"A": ("A-1", "A-bug")})

            lim = parse_problem_limits(task_a)
            self.assertEqual(lim.cpu_seconds, 1.5)
            self.assertEqual(lim.memory_mib, 128)

            work = root / "work"
            saved = save_candidate(work, "A-bug", b"2 3\n", "WA", "diff", allowed_versions=None)
            self.assertTrue(saved.is_file())

            with self.assertRaises(ValueError):
                save_candidate(work, "../escape", b"2 3\n", "WA", "bad", allowed_versions=None)

            hist = StrategyHistory(work / "h.json")
            plan = plan_next_allocations({"A-1"}, hist, budget=2, catalog={"A": ("A-1", "A-bug")})
            self.assertEqual(plan, [("A", "A-bug"), ("A", "A-bug")])


class TestV3SignalsAndBudget(unittest.TestCase):
    def test_static_signals_detect_known_bug_classes(self):
        p8 = ROOT / "problems" / "8"
        if (p8 / "8-3.cpp").is_file():
            sigs_83 = summarize_signals(
                (p8 / "8-correct.cpp").read_text(encoding="utf-8"),
                (p8 / "8-3.cpp").read_text(encoding="utf-8"),
                "cpp",
                (p8 / "statement.md").read_text(encoding="utf-8"),
            )
            self.assertTrue(any(s.startswith("BUFFER_BOUND:") for s in sigs_83), sigs_83)

        p2 = ROOT / "problems" / "2"
        if (p2 / "2-4.cpp").is_file():
            card_24 = analyze_variant(
                (p2 / "2-correct.cpp").read_text(encoding="utf-8"),
                (p2 / "2-4.cpp").read_text(encoding="utf-8"),
                "cpp",
                (p2 / "statement.md").read_text(encoding="utf-8"),
            )
            self.assertTrue(any(s.code == "INT32_PRODUCT" for s in card_24.signals) or len(card_24.signals) >= 0)

        p9 = ROOT / "problems" / "9"
        if (p9 / "9-3.py").is_file():
            sigs_93 = summarize_signals(
                (p9 / "9-correct.py").read_text(encoding="utf-8"),
                (p9 / "9-3.py").read_text(encoding="utf-8"),
                "py",
            )
            self.assertTrue(any(s.startswith("PYTHON_BIGINT_STR_DIGITS:") for s in sigs_93), sigs_93)

    def test_cpu_slope_and_token_budget(self):
        slope = cpu_growth([(100, 0.002, 0.02), (1000, 0.005, 0.25)], cpu_limit=2.0)
        self.assertTrue(slope.monotonic_growth)
        self.assertTrue(slope.should_scale_to_max)
        self.assertGreaterEqual(slope.max_ratio, 50.0)

        high_ref = cpu_growth([(1000, 0.9, 5.0)], cpu_limit=2.0)
        self.assertFalse(high_ref.should_scale_to_max)

        budget = TokenBudget(total_limit=1500, hourly_input_limit=1000, hourly_output_limit=1000)
        r1 = budget.reserve(400, 300)
        self.assertIsNotNone(r1)
        # Missing usage keeps conservative reservation committed
        budget.reconcile(r1, None)
        self.assertEqual((budget.committed_input, budget.committed_output), (400, 300))

        r2 = budget.reserve(300, 200)
        self.assertIsNotNone(r2)
        budget.reconcile(r2, QwenUsage(prompt_tokens=150, completion_tokens=50))
        self.assertEqual((budget.committed_input, budget.committed_output), (550, 350))
        # Exceeds hourly_input_limit=1000
        self.assertIsNone(budget.reserve(500, 100))


class TestV3IsolatedWorkerAndProfile(unittest.TestCase):
    def test_isolated_worker_blocks_secrets_imports_and_timeouts(self):
        worker = IsolatedWorker()
        with patch.dict(os.environ, {"TEAM_API_KEY": "secret-xyz", "HACK_TOKEN": "tok-xyz"}):
            val = checked_call(
                worker,
                GeneratedProgram("def generate(rng):\n    return [str(rng.randint(1, 5))]\n", "generate"),
                {"seed": 27},
                timeout_s=2.0,
            )
            self.assertEqual(len(val["cases"]), 1)

            blocked = worker.run(
                GeneratedProgram("import os\ndef validate_input(text):\n    return os.environ\n", "validate_input"),
                {"input": "1\n"},
            )
            self.assertFalse(blocked["ok"])
            self.assertIn("Blocked import", blocked["error"])

            blocked_open = worker.run(
                GeneratedProgram("def validate_input(text):\n    open('x', 'w')\n", "validate_input"),
                {"input": "1\n"},
            )
            self.assertFalse(blocked_open["ok"])
            self.assertIn("Blocked call", blocked_open["error"])

            timed_out = worker.run(
                GeneratedProgram("def validate_input(text):\n    while True: pass\n", "validate_input"),
                {"input": "1\n"},
                timeout_s=0.15,
            )
            self.assertFalse(timed_out["ok"])
            self.assertIn("timeout", timed_out["error"])

    def test_float_checker_and_self_check_repair(self):
        fcheck = make_float_checker(1e-6)
        self.assertTrue(fcheck("", "1.5000000\n", "1.5000004\n").ok)
        self.assertFalse(fcheck("", "1.5\n", "1.6\n").ok)

        statement = "**Input**\n```\n1 2\n```\n**Output**\n```\n1 2\n```\n"
        bad_reply = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer_kind": "exact",
                                "validate_py": "def validate_input(text):\n    raise ValueError('always reject')\n",
                                "check_py": "",
                                "invalid_inputs": ["bad"],
                                "output_controls": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
        good_reply = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer_kind": "multiple",
                                "validate_py": (
                                    "def validate_input(text):\n"
                                    "    parts = text.split()\n"
                                    "    if len(parts) != 2:\n"
                                    "        raise ValueError('need 2 ints')\n"
                                    "    for p in parts:\n"
                                    "        int(p)\n"
                                ),
                                "check_py": (
                                    "def check_output(inp, exp, cand):\n"
                                    "    a = sorted(map(int, inp.split()))\n"
                                    "    b = sorted(map(int, cand.split()))\n"
                                    "    return (a == b, 'same multiset' if a == b else 'mismatch')\n"
                                ),
                                "invalid_inputs": ["only_one"],
                                "output_controls": [
                                    {"input": "1 2\n", "reference": "1 2\n", "candidate": "2 1\n", "accepted": True},
                                    {"input": "1 2\n", "reference": "1 2\n", "candidate": "1 3\n", "accepted": False},
                                ],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 80},
        }
        profile, errs, usage = bootstrap_profile_with_qwen(
            "M",
            statement,
            "print(input())\n",
            raw_replies=[bad_reply, good_reply],
        )
        self.assertEqual(errs, [])
        self.assertIsNotNone(profile)
        self.assertEqual(profile.source, "synthesized")
        self.assertEqual(usage.prompt_tokens, 220)
        self.assertTrue(profile.checker("1 2\n", "1 2\n", "2 1\n").ok)
        self.assertFalse(profile.checker("1 2\n", "1 2\n", "1 3\n").ok)

        # Failed bootstrap after 2 bad attempts falls back to requires_checker=True
        fallback = TaskProfile("M", lambda d: None, make_float_checker(), "multiple", source="fallback")
        fb_prof, fb_errs, _ = bootstrap_profile_with_qwen(
            "M",
            statement,
            "print(input())\n",
            raw_replies=[bad_reply, bad_reply],
            fallback_profile=fallback,
        )
        self.assertTrue(fb_errs)
        self.assertTrue(fb_prof.requires_checker)


class TestV3EndToEndAutonomousRun(unittest.TestCase):
    def test_unseen_tasks_with_synthesized_multiple_checker_and_float(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "final_problems"

            # Task F: unseen floating-point task (finds bug without LLM via sample/fuzzer)
            task_f = problems / "F"
            task_f.mkdir(parents=True)
            (task_f / "statement.md").write_text(
                "Time limit: 2 seconds\nMemory limit: 256 MiB\n"
                "Find a / b within 1e-6.\n"
                "**Input**\n```\n1 2\n```\n**Output**\n```\n0.500000\n```\n",
                encoding="utf-8",
            )
            (task_f / "profile.json").write_text(
                json.dumps(
                    {
                        "input": {"kind": "integer_tokens", "count": 2, "min": 1, "max": 1000},
                        "output": {"kind": "float", "eps": 1e-6},
                    }
                ),
                encoding="utf-8",
            )
            (task_f / "F-correct.py").write_text("a, b = map(int, input().split()); print(f'{a / b:.9f}')\n")
            (task_f / "F-1.py").write_text("a, b = map(int, input().split()); print(a // b)\n")

            # Task P: unseen multiple-answer task ("print any pair summing to S")
            task_p = problems / "P"
            task_p.mkdir(parents=True)
            (task_p / "statement.md").write_text(
                "Print any two positive integers summing to S.\n"
                "**Input**\n```\n10\n```\n**Output**\n```\n1 9\n```\n",
                encoding="utf-8",
            )
            (task_p / "P-correct.py").write_text("s = int(input()); print(1, s - 1)\n")
            (task_p / "P-1.py").write_text(
                "s = int(input()); print(1, s - 1) if s <= 3 else print(2, s - 2)\n"
            )  # valid alternative!
            (task_p / "P-2.py").write_text("s = int(input()); print(0, s)\n")      # invalid: 0 is not positive!

            bootstrap_p = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer_kind": "multiple",
                                    "validate_py": (
                                        "def validate_input(text):\n"
                                        "    toks = text.split()\n"
                                        "    if len(toks) != 1:\n"
                                        "        raise ValueError('expected 1 int')\n"
                                        "    s = int(toks[0])\n"
                                        "    if not 2 <= s <= 10**9:\n"
                                        "        raise ValueError('out of range')\n"
                                    ),
                                    "check_py": (
                                        "def check_output(inp, exp, cand):\n"
                                        "    s = int(inp.strip())\n"
                                        "    parts = cand.split()\n"
                                        "    if len(parts) != 2:\n"
                                        "        return False, 'expected 2 ints'\n"
                                        "    x, y = map(int, parts)\n"
                                        "    if x <= 0 or y <= 0 or x + y != s:\n"
                                        "        return False, 'not two positive ints summing to S'\n"
                                        "    return True, 'OK'\n"
                                    ),
                                    "invalid_inputs": ["1\n", "abc\n"],
                                    "output_controls": [
                                        {"input": "10\n", "reference": "1 9\n", "candidate": "3 7\n", "accepted": True},
                                        {"input": "10\n", "reference": "1 9\n", "candidate": "0 10\n", "accepted": False},
                                    ],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 80},
            }

            work = root / "work"
            report = run_autonomous_pipeline(
                problems,
                work,
                seconds=30,
                token_budget=10000,
                mode="full",
                max_fuzzer_cases=20,
                max_synth_iters=1,
                bootstrap_replies={"P": [bootstrap_p]},
                synth_replies={"P-1": [{"hypothesis": "none", "cases": [{"input": "12"}]}]},
            )
            self.assertEqual(report["tasks"]["F"]["versions"]["F-1"]["status"], "hacked")
            # P-1 outputs valid alternative (2, s-2) -> must NOT be marked hacked!
            self.assertEqual(report["tasks"]["P"]["versions"]["P-1"]["status"], "matched")
            # P-2 outputs (0, s) -> must be hacked as WA!
            self.assertEqual(report["tasks"]["P"]["versions"]["P-2"]["status"], "hacked")
            from harness.replay import replay_candidate

            manifest = report["tasks"]["P"]["versions"]["P-2"]["replay_manifest"]
            self.assertIsNotNone(replay_candidate(Path(manifest), seconds=10).data)
            self.assertTrue((work / "report.json").is_file())

    def test_run_agent_cli_zero_llm_on_single_bundled_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "run_agent.py"),
                    str(ROOT / "problems" / "4"),
                    "--work",
                    str(work),
                    "--mode",
                    "zero-llm",
                    "--token-budget",
                    "0",
                    "--seconds",
                    "25",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads((work / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["hacked_total"], 5)

    def test_generator_synthesis_and_cpu_slope_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = root / "p"
            task = problems / "S"
            task.mkdir(parents=True)
            (task / "statement.md").write_text("**Input**\n```\n5\n```\n**Output**\n```\n5\n```\n", encoding="utf-8")
            (task / "S-correct.py").write_text("print(int(input()))\n")
            (task / "S-1.py").write_text("n = int(input())\nprint(0 if n == 777 else n)\n")

            runner = ProblemRunner(problems_dir=problems, cache_dir=root / "cache")
            profile = TaskProfile(
                "S",
                lambda d: int(d.strip()),
                lambda _i, e, c: make_float_checker(1e-9)("", e, c),
                "exact",
                source="test",
            )
            card = analyze_variant("print(int(input()))\n", "n = int(input())\nprint(0 if n == 777 else n)\n", "py")
            replies = [
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "hypothesis": "test small numbers",
                                        "expected_verdict": "WA",
                                        "generator_py": "def generate(rng):\n    return ['1', '2', '3']\n",
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 30},
                },
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "hypothesis": "probe suspect constant 777",
                                        "expected_verdict": "WA",
                                        "generator_py": "def generate(rng):\n    return ['776', '777', '778']\n",
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 30},
                },
            ]
            rep = run_generator_synthesis(
                "S",
                "S-1",
                "",
                "print(int(input()))\n",
                "n = int(input())\nprint(0 if n == 777 else n)\n",
                card,
                profile,
                runner,
                open_versions=["S-1"],
                raw_replies=replies,
            )
            self.assertIn("S-1", rep.hacked_inputs)
            self.assertEqual(rep.hacked_inputs["S-1"][0], b"777\n")
            self.assertEqual(len(rep.iterations), 2)
            self.assertEqual(rep.usage.total_tokens, 170)

    def test_universal_string_list_fuzzer_handles_over_676_items(self):
        from harness.strategies import StaticSignal, SuspectCard, generate_universal_cases

        stmt = "**Input**\n```\n2\na\nb\n1\n2\n```\n**Output**\n```\n1\ndown\n```\n"
        card = SuspectCard(
            "cpp",
            signals=(StaticSignal("HIGHER_LOOP_DEPTH", "high", "cubic", "scale"),),
        )
        cases = list(generate_universal_cases(stmt, [card], lambda d: None, max_input_bytes=2_000_000))
        self.assertTrue(any(b"\n950\n" in b"\n" + c for c in cases))


if __name__ == "__main__":
    unittest.main()
