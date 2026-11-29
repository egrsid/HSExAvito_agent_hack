"""Tests for v4 objective unseen-task generalization upgrades."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from harness.strategies.generated_profile import bootstrap_profile_with_qwen
from harness.strategies.isolated_worker import GeneratedProgram, IsolatedWorker, checked_call
from harness.strategies.universal_fuzzer import generate_universal_cases
from harness.task_profile import (
    TaskProfile,
    build_fallback_profile,
    make_header_witness_checker,
    restrict_profile,
)


class TestV4Generalization(unittest.TestCase):
    def test_worker_assertion_error_is_rejected_input_and_batch_works(self) -> None:
        worker = IsolatedWorker()
        src = (
            "def validate_input(text):\n"
            "    n = int(text.strip())\n"
            "    assert 1 <= n <= 10, 'n out of range'\n"
        )
        res_bad = checked_call(worker, GeneratedProgram(src, "validate_input"), {"input": "0\n"})
        self.assertIs(res_bad["valid"], False)
        self.assertIn("n out of range", res_bad["reason"])

        batch = checked_call(
            worker,
            GeneratedProgram(src, "validate_batch"),
            {"inputs": ["5\n", "0\n", "11\n", "abc\n"]},
        )
        self.assertEqual([r["valid"] for r in batch["results"]], [True, False, False, False])

    def test_exact_fallback_does_not_require_witness_checker(self) -> None:
        prof, _ = build_fallback_profile(Path("/nonexistent/unseen"), "U")
        self.assertEqual(prof.answer_kind, "exact")
        self.assertFalse(prof.requires_checker)

        restricted = restrict_profile(prof, ["some error"])
        self.assertFalse(restricted.requires_checker)

    def test_tier1_header_witness_checker_zero_false_positives(self) -> None:
        # Multi-answer YES/NO + optimal integer count (like block cover)
        chk_mult = make_header_witness_checker("multiple")
        self.assertTrue(chk_mult("", "YES\n2\n1 3\n", "YES\n2\n2 4\n").ok)  # valid alternative witness -> OK!
        r_no = chk_mult("", "YES\n2\n1 3\n", "NO\n")
        self.assertFalse(r_no.ok)
        self.assertTrue(r_no.details.get("tier1_objective"))
        r_cnt = chk_mult("", "YES\n1\n1\n", "YES\n2\n1 2\n")
        self.assertFalse(r_cnt.ok)
        self.assertTrue(r_cnt.details.get("tier1_objective"))

        # Float witness (like optimal radius R + coloring)
        chk_fw = make_header_witness_checker("float_witness", eps=1e-6, tolerance="absolute")
        # Different valid coloring with same R -> MUST be OK (no false positive!)
        self.assertTrue(chk_fw("", "0.70710678\n1 2 2 1\n", "0.70710678\n2 1 1 2\n").ok)
        # Wrong R -> MUST be WA with tier1_objective=True!
        r_bad = chk_fw("", "0.70710678\n1 2 2 1\n", "0.50000000\n1 2 2 1\n")
        self.assertFalse(r_bad.ok)
        self.assertTrue(r_bad.details.get("tier1_objective"))

    def test_bootstrap_keeps_validator_when_unchecked_or_witness_fails(self) -> None:
        stmt = (
            "## Формат вывода\nВыведите YES. Во второй строке выведите минимальное число элементов. "
            "Затем выведите любой подходящий набор номеров.\n"
            "**Ввод**\n```\n1\n10\n```\n**Вывод**\n```\nYES\n1\n1\n```\n"
        )
        reply = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer_kind": "multiple",
                                "validate_py": (
                                    "def validate_input(text):\n"
                                    "    toks = text.split()\n"
                                    "    assert len(toks) == 2\n"
                                    "    n, x = map(int, toks)\n"
                                    "    assert 1 <= n <= 100 and 1 <= x <= 1000\n"
                                ),
                                "check_py": "",
                                "unchecked_constraints": ["non-intersection for large N"],
                                "invalid_inputs": ["0 10\n", "1 9999\n"],
                                "output_controls": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 60},
        }
        prof, errs, _ = bootstrap_profile_with_qwen("X", stmt, "print('YES\\n1\\n1')\n", raw_replies=[reply])
        self.assertEqual(errs, [])
        self.assertIsNotNone(prof)
        self.assertEqual(prof.source, "synthesized")
        self.assertEqual(prof.input_trust, "self_checked")
        self.assertIsNotNone(prof.validate_batch)
        # Tier-1 checker catches YES vs NO and wrong optimal count without false positives!
        self.assertTrue(prof.checker("1\n10\n", "YES\n1\n1\n", "YES\n1\n2\n").ok)
        self.assertFalse(prof.checker("1\n10\n", "YES\n1\n1\n", "YES\n2\n1 2\n").ok)

    def test_universal_fuzzer_handles_single_array_and_multitest(self) -> None:
        stmt_arr = "**Ввод**\n```\n5\n1 5 2 4 3\n```\n**Вывод**\n```\n1 2 3 4 5\n```\n"
        cases_arr = list(generate_universal_cases(stmt_arr, [], lambda d: None, max_input_bytes=2_000_000, max_cases=30))
        self.assertIn(b"0\n", cases_arr)
        self.assertTrue(any(c.startswith(b"2\n2 1\n") for c in cases_arr))

        stmt_multi = (
            "**Ввод**\n```\n2\n3\n1 2 3\n2\n5 4\n```\n"
            "**Вывод**\n```\n3\n5\n```\n"
        )
        cases_multi = list(generate_universal_cases(stmt_multi, [], lambda d: None, max_input_bytes=2_000_000, max_cases=30))
        self.assertTrue(any(c.startswith(b"1\n2\n") for c in cases_multi))
        self.assertTrue(any(c.startswith(b"6\n") for c in cases_multi))


if __name__ == "__main__":
    unittest.main()
