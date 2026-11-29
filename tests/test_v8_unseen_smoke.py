from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from harness.strategies.generated_profile import bootstrap_profile_with_qwen
from harness.strategies.mutations import mutate_multitest_duplicate
from harness.strategies.signals import analyze_variant
from harness.strategies.universal_fuzzer import generate_universal_cases


class V8StaticSignalsTest(unittest.TestCase):
    def test_detects_setprecision_without_fixed_and_missing_global_reset(self):
        ref = "#include <iomanip>\nint main(){ int t; cin>>t; while(t--){ vector<int> a; a.clear(); cout<<fixed<<setprecision(9)<<1.5; } }\n"
        var = "#include <iomanip>\nvector<int> g;\nint main(){ int t; cin>>t; while(t--){ g.push_back(1); cout<<setprecision(8)<<1.5; } }\n"
        card = analyze_variant(ref, var, "cpp")
        codes = {s.code for s in card.signals}
        self.assertIn("FLOAT_PRECISION_NO_FIXED", codes)
        self.assertIn("MISSING_GLOBAL_RESET", codes)

    def test_detects_python_insort_2d_alloc_and_recursion_risk(self):
        ref = "import sys\nsys.setrecursionlimit(200000)\ndef dfs(u): return u\n"
        var = (
            "import bisect\n"
            "grid = [[0] * l for _ in range(w)]\n"
            "events = []\n"
            "bisect.insort(events, 1)\n"
            "def dfs(u):\n"
            "    return dfs(u - 1) if u > 0 else 0\n"
        )
        card = analyze_variant(ref, var, "py")
        codes = {s.code for s in card.signals}
        self.assertIn("QUADRATIC_INSORT_OR_INSERT", codes)
        self.assertIn("LARGE_2D_ALLOC_MLE", codes)
        self.assertIn("RECURSION_DEPTH_RISK", codes)


class V8FuzzerAndMutationsTest(unittest.TestCase):
    def test_multitest_duplicate_doubles_t_and_body(self):
        muts = mutate_multitest_duplicate("1\n3\n1 2 3\n")
        names = {m.name: m.input_text for m in muts}
        self.assertIn("multitest_duplicate", names)
        self.assertEqual(names["multitest_duplicate"], "2\n3\n1 2 3\n3\n1 2 3\n")

    def test_fuzzer_prioritizes_in_range_graph_indices_before_large_traps(self):
        stmt = "**Input**\n```\n4 2\n1 2\n2 3\n```\n**Output**\n```\n1\n```\n"

        def validate_graph(data: bytes) -> None:
            toks = list(map(int, data.split()))
            if len(toks) < 2:
                raise ValueError("too short")
            n, m = toks[0], toks[1]
            if not (1 <= n <= 10 and 0 <= m <= 20):
                raise ValueError("bad header")
            if len(toks) != 2 + 2 * m:
                raise ValueError("bad length")
            for u, v in zip(toks[2::2], toks[3::2]):
                if not (1 <= u <= n and 1 <= v <= n):
                    raise ValueError(f"edge {u}-{v} out of 1..{n}")

        card = analyze_variant("print(1)\n", "print(1)\n", "py")
        cases = list(generate_universal_cases(stmt, [card], validate_graph, max_input_bytes=4096, max_cases=20, seed=27))
        self.assertTrue(len(cases) >= 3)
        for case in cases:
            validate_graph(case)


class V8ProfileRepairTest(unittest.TestCase):
    def test_bootstrap_passes_previous_validate_py_on_repair_attempt(self):
        seen_payloads: list[dict] = []

        def fake_request(_prompt, payload, _deadline):
            seen_payloads.append(dict(payload))
            if len(seen_payloads) == 1:
                return {"choices": [{"message": {"content": json.dumps({
                    "answer_kind": "exact",
                    "validate_py": "def validate_input(text):\n    raise ValueError('always reject')\n",
                    "invalid_inputs": ["bad\n"],
                })}}]}
            return {"choices": [{"message": {"content": json.dumps({
                "answer_kind": "exact",
                "validate_py": "def validate_input(text):\n    toks = text.split()\n    if len(toks) != 1 or not toks[0].isdigit(): raise ValueError('bad')\n",
                "invalid_inputs": ["bad\n"],
            })}}]}

        stmt = "**Input**\n```\n5\n```\n**Output**\n```\n5\n```\n"
        profile, errors, _ = bootstrap_profile_with_qwen(
            "X", stmt, "print(int(input()))\n", request=fake_request,
        )
        self.assertIsNotNone(profile)
        self.assertEqual(errors, [])
        self.assertEqual(len(seen_payloads), 2)
        self.assertIn("previous_validate_py", seen_payloads[1])
        self.assertIn("repair_instruction", seen_payloads[1])


if __name__ == "__main__":
    unittest.main()
