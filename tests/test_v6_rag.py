from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harness.checkers.base import check_default_tokens
from harness.input_schema import InputSchema
from harness.runner import ProblemRunner
from harness.strategies.generator_synthesis import run_generator_synthesis
from harness.strategies.rag_bank import (
    RagBank,
    RagCard,
    build_rag_bank,
    make_card_id,
    statement_fingerprint,
)
from harness.strategies.rag_eval import ArmMetrics, decide_rag_adoption, run_ab_evaluation
from harness.strategies.rag_retriever import format_retrieved_cards, retrieve_cards
from harness.strategies.signals import analyze_variant
from harness.strategies.token_budget import TokenBudget, estimate_tokens
from harness.task_profile import TaskProfile


def _make_card(
    *,
    problem_id: str,
    version_id: str,
    statement_text: str,
    input_shape: str = "array",
    structure_tags: tuple[str, ...] = ("array", "sorting"),
    signal_codes: tuple[str, ...] = ("COMPARISON_BOUNDARY",),
    diff_keywords: tuple[str, ...] = ("op:<", "op:<=", "sort"),
    hypothesis: str = "Off-by-one comparison skips boundary element.",
    family: str = "boundary-off-by-one",
    construction: str = "Construct small sorted array with equal adjacent boundary values.",
    verdict: str = "WA",
    language: str = "py",
    parameters: tuple[str, ...] = ("size=small",),
    reverified: bool = True,
) -> RagCard:
    st_hash = statement_fingerprint(statement_text)
    cid = make_card_id(input_shape, verdict, family, hypothesis, f"{problem_id}-{version_id}")
    return RagCard(
        card_id=cid,
        input_shape=input_shape,
        structure_tags=structure_tags,
        signal_codes=signal_codes,
        diff_signal="Changed <= to < on boundary check",
        diff_keywords=diff_keywords,
        hypothesis=hypothesis,
        family=family,
        construction=construction,
        verdict=verdict,
        language=language,
        parameters=parameters,
        verification={
            "source_dataset": "problems_dev",
            "problem_id": problem_id,
            "version_id": version_id,
            "statement_sha256": st_hash,
            "input_sha256": "deadbeef" * 8,
            "input_bytes": 16,
            "confirmed_verdict": verdict,
            "confirm_reason": "Reproduced WA",
            "confirm_attempts": 2,
            "reverified": reverified,
        },
    )


class RagBankTest(unittest.TestCase):
    def test_bank_filters_unverified_excluded_and_near_duplicates(self):
        holdout_stmt = "Holdout geometry problem about towers"
        final_stmt = "Open final problem about segments"
        good_a = _make_card(
            problem_id="1", version_id="1-1", statement_text="Dev array sorting task",
            family="boundary-off-by-one", hypothesis="Off-by-one skips last element.",
        )
        near_dup = _make_card(
            problem_id="2", version_id="2-1", statement_text="Another dev array sorting task",
            family="boundary-off-by-one", hypothesis="Off-by-one skips last element!",
        )
        unverified = _make_card(
            problem_id="3", version_id="3-1", statement_text="Unverified tree task",
            input_shape="tree", family="empty-tree", reverified=False,
        )
        holdout = _make_card(
            problem_id="15", version_id="15-1", statement_text=holdout_stmt,
            input_shape="geometry", family="collinear-points",
        )
        open_final = _make_card(
            problem_id="5", version_id="5-4", statement_text=final_stmt,
            input_shape="intervals", family="long-range-gap",
        )

        bank, stats = build_rag_bank(
            [good_a, near_dup, unverified, holdout, open_final],
            created_from=["problems_dev"],
            excluded_statement_sha256=[
                statement_fingerprint(holdout_stmt),
                statement_fingerprint(final_stmt),
            ],
        )
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["rejected_unverified"], 1)
        self.assertEqual(stats["rejected_excluded_hash"], 2)
        self.assertEqual(stats["rejected_near_duplicate"], 1)
        self.assertEqual([c.card_id for c in bank.cards], [good_a.card_id])
        self.assertTrue(bank.bank_version.startswith("v6-rag-"))

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.json"
            bank.save(path)
            reloaded = RagBank.load(path)
            self.assertEqual(reloaded.bank_version, bank.bank_version)
            self.assertEqual(len(reloaded.cards), 1)


class RagRetrieverTest(unittest.TestCase):
    def _build_synthetic_bank(self) -> RagBank:
        cards = [
            _make_card(
                problem_id="1", version_id="1-2", statement_text="Dev task 1 array sort",
                input_shape="array", structure_tags=("array", "sorting"),
                signal_codes=("COMPARISON_BOUNDARY",), diff_keywords=("op:<", "op:<=", "sort"),
                family="equal-adjacent-boundary",
                hypothesis="Strict < drops boundary element on equal keys.",
                construction="Use minimal array with duplicate boundary values at split.",
                parameters=("size=small", "duplicates"),
            ),
            _make_card(
                problem_id="2", version_id="2-2", statement_text="Dev task 2 array sort 2",
                input_shape="array", structure_tags=("array", "sorting"),
                signal_codes=("COMPARISON_BOUNDARY",), diff_keywords=("op:<", "sort"),
                family="negative-reverse-order",
                hypothesis="Boundary sign flip breaks descending negative values.",
                construction="Use small descending negative array crossing zero.",
                parameters=("size=small", "negative_values"),
            ),
            _make_card(
                problem_id="3", version_id="3-1", statement_text="Dev task 3 array sort 3",
                input_shape="array", structure_tags=("array", "sorting"),
                signal_codes=("COMPARISON_BOUNDARY",), diff_keywords=("op:<", "op:<="),
                family="max-int-threshold",
                hypothesis="Threshold constant overflows or clips large array elements.",
                construction="Put values right around threshold constant in array.",
                parameters=("size=medium", "max_value"),
            ),
            _make_card(
                problem_id="9", version_id="9-5", statement_text="Dev task 9 graph shortest path",
                input_shape="graph", structure_tags=("graph",),
                signal_codes=("LOOP_DEPTH_INCREASE",), diff_keywords=("dijkstra", "queue"),
                family="dense-graph-tle",
                hypothesis="Quadratic relaxation blows up CPU on dense graph.",
                construction="Build dense graph with max vertices and decreasing edge weights.",
                verdict="TLE", language="cpp", parameters=("size=large",),
            ),
        ]
        bank, _ = build_rag_bank(cards, created_from=["synthetic"])
        return bank

    def test_ranking_respects_max_cards_token_budget_and_anti_leakage(self):
        bank = self._build_synthetic_bank()
        ref = "arr = sorted(map(int, input().split()))\nif arr[0] <= 2:\n    print(arr[0])\n"
        var = "arr = sorted(map(int, input().split()))\nif arr[0] < 2:\n    print(arr[0])\n"
        suspect = analyze_variant(ref, var, "py")

        # Exclude problem_id="1" -> should still retrieve up to 2 other matching array cards, NOT problem 1
        retrieved = retrieve_cards(
            bank,
            statement="Given an array of integers, sort the array.",
            reference_src=ref,
            variant_src=var,
            suspect_card=suspect,
            exclude_problem_id="1",
            max_cards=2,
            max_tokens=300,
            min_score=0.35,
        )
        self.assertEqual(len(retrieved), 2)
        self.assertTrue(all(r.card.verification["problem_id"] != "1" for r in retrieved))
        self.assertTrue(all(r.card.input_shape == "array" for r in retrieved))
        formatted = format_retrieved_cards(retrieved, max_tokens=300)
        self.assertLessEqual(estimate_tokens(formatted), 300)

    def test_tried_family_excluded_unless_new_parameter_exists(self):
        bank = self._build_synthetic_bank()
        ref = "arr = sorted(map(int, input().split()))\nif arr[0] <= 2:\n    print(arr[0])\n"
        var = "arr = sorted(map(int, input().split()))\nif arr[0] < 2:\n    print(arr[0])\n"
        suspect = analyze_variant(ref, var, "py")

        # When both family AND its parameters were already tried -> card 1-2 is excluded
        res_excluded = retrieve_cards(
            bank,
            statement="Sort an array of elements.",
            reference_src=ref,
            variant_src=var,
            suspect_card=suspect,
            tried_families=["equal-adjacent-boundary size=small duplicates"],
            max_cards=2,
            max_tokens=300,
        )
        self.assertTrue(all(r.card.family != "equal-adjacent-boundary" for r in res_excluded))

        # When only family was tried without 'duplicates' -> allowed with explicit new_parameter_note
        res_annotated = retrieve_cards(
            bank,
            statement="Sort an array of elements.",
            reference_src=ref,
            variant_src=var,
            suspect_card=suspect,
            tried_families=["equal-adjacent-boundary"],
            max_cards=2,
            max_tokens=300,
        )
        matched = [r for r in res_annotated if r.card.family == "equal-adjacent-boundary"]
        self.assertEqual(len(matched), 1)
        self.assertIsNotNone(matched[0].new_parameter_note)
        self.assertIn("new parameter", matched[0].new_parameter_note.lower())

    def test_weak_match_leaves_query_without_cards(self):
        bank = self._build_synthetic_bank()
        ref = "s = input()\nprint(s[::-1])\n"
        var = "s = input()\nprint(s)\n"
        suspect = analyze_variant(ref, var, "py")

        retrieved = retrieve_cards(
            bank,
            statement="Given a palindrome string over lowercase alphabet, reverse it.",
            reference_src=ref,
            variant_src=var,
            suspect_card=suspect,
            max_cards=2,
            max_tokens=300,
            min_score=0.45,
        )
        self.assertEqual(retrieved, [])


class RagSynthesisIntegrationTest(unittest.TestCase):
    def test_synthesis_without_index_matches_v5_and_with_index_injects_before_budget(self):
        bank, _ = build_rag_bank(
            [
                _make_card(
                    problem_id="99",
                    version_id="99-1",
                    statement_text="Other array task",
                    input_shape="array",
                    structure_tags=("array",),
                    signal_codes=("COMPARISON_BOUNDARY",),
                    diff_keywords=("op:<=", "op:<"),
                    family="boundary-threshold-3",
                    hypothesis="Strict < fails at boundary x == 3.",
                    construction="Test x=3 and x=2 directly.",
                )
            ],
            created_from=["synthetic"],
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank_path = root / "rag-bank.json"
            bank.save(bank_path)

            pdir = root / "T"
            pdir.mkdir()
            ref = "x = int(input())\nprint(x if x <= 3 else 0)\n"
            var = "x = int(input())\nprint(x if x < 3 else 0)\n"
            for name, src in (("correct", ref), ("1", var)):
                (pdir / f"T-{name}.py").write_text(src, encoding="utf-8")

            runner = ProblemRunner(root, cache_dir=root / "cache")
            schema = InputSchema.from_config({"fields": [{"name": "x", "min": 1, "max": 5}]})
            profile = TaskProfile("T", schema.validate, check_default_tokens, schema=schema)
            card = analyze_variant(ref, var, "py")
            stmt = "Given an array element x, print x if x <= 3 else 0."

            payloads: dict[str, dict] = {}

            def fake_call(label: str):
                def _call(_prompt, payload, **kwargs):
                    payloads[label] = dict(payload)
                    return {
                        "choices": [{"message": {"content": json.dumps({
                            "family": "threshold-check", "hypothesis": "check 3", "cases": ["3\n"],
                        })}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                    }
                return _call

            budget_no_rag = TokenBudget(total_limit=50_000)
            with patch("harness.strategies.generator_synthesis.call_qwen", side_effect=fake_call("v5")):
                res_v5 = run_generator_synthesis(
                    "T", "T-1", stmt, ref, var, card, profile, runner,
                    open_versions=["T-1"], budget=budget_no_rag, max_iterations=1,
                )

            budget_rag = TokenBudget(total_limit=50_000)
            with patch("harness.strategies.generator_synthesis.call_qwen", side_effect=fake_call("rag")):
                res_rag = run_generator_synthesis(
                    "T", "T-1", stmt, ref, var, card, profile, runner,
                    open_versions=["T-1"], budget=budget_rag, max_iterations=1,
                    rag_index_path=bank_path,
                )

        self.assertNotIn("rag_cards", payloads["v5"])
        self.assertEqual(res_v5.iterations[0].rag_card_ids, [])
        self.assertIn("rag_cards", payloads["rag"])
        self.assertEqual(len(payloads["rag"]["rag_cards"]), 1)
        self.assertEqual(res_rag.iterations[0].rag_card_ids, [bank.cards[0].card_id])
        self.assertLessEqual(estimate_tokens(payloads["rag"]["rag_cards"]), 300)
        self.assertIn("T-1", res_rag.hacked_inputs)


class RagEvalDecisionTest(unittest.TestCase):
    def test_adoption_gate_requires_gain_without_extra_false_positives(self):
        base = ArmMetrics(arm="base", versions_checked=10, confirmed_hacks=4, false_positives=0, total_tokens=1000)
        better = ArmMetrics(arm="rag", versions_checked=10, confirmed_hacks=6, false_positives=0, rounds_total=10, rounds_with_rag=6, total_tokens=1200)
        tied = ArmMetrics(arm="rag", versions_checked=10, confirmed_hacks=4, false_positives=0, rounds_total=10, rounds_with_rag=2, total_tokens=1200)
        noisy = ArmMetrics(arm="rag", versions_checked=10, confirmed_hacks=6, false_positives=1, rounds_total=10, rounds_with_rag=6, total_tokens=1200)

        self.assertTrue(decide_rag_adoption(base, better)["enable_by_default"])
        self.assertFalse(decide_rag_adoption(base, tied)["enable_by_default"])
        self.assertFalse(decide_rag_adoption(base, noisy)["enable_by_default"])

    def test_ab_evaluation_runs_end_to_end_on_holdout_fixture(self):
        bank, _ = build_rag_bank(
            [
                _make_card(
                    problem_id="1", version_id="1-1", statement_text="Training array task",
                    input_shape="array", signal_codes=("COMPARISON_BOUNDARY",),
                    diff_keywords=("op:<=", "op:<"), family="exact-boundary",
                    hypothesis="Check exact boundary value.", construction="Test boundary x=3.",
                )
            ],
            created_from=["synthetic"],
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank_path = root / "bank.json"
            bank.save(bank_path)

            pdir = root / "H"
            pdir.mkdir()
            (pdir / "statement.md").write_text("Holdout array task: print x if x <= 3 else 0.\n", encoding="utf-8")
            (pdir / "H-correct.py").write_text("x = int(input())\nprint(x if x <= 3 else 0)\n", encoding="utf-8")
            (pdir / "H-1.py").write_text("x = int(input())\nprint(x if x < 3 else 0)\n", encoding="utf-8")

            def provider(_pid: str, _vid: str, use_rag: bool):
                # Baseline tries non-failing x=2; RAG arm receives boundary card and tries x=3
                val = "3\n" if use_rag else "2\n"
                return [{
                    "choices": [{"message": {"content": json.dumps({
                        "family": "probe", "hypothesis": "test value", "cases": [val],
                    })}}],
                    "usage": {"prompt_tokens": 120 if use_rag else 90, "completion_tokens": 25, "total_tokens": 145 if use_rag else 115},
                }]

            report = run_ab_evaluation(
                root,
                ["H"],
                root / "ab-work",
                rag_index_path=bank_path,
                max_iterations=1,
                raw_replies_provider=provider,
            )

        self.assertEqual(report["baseline"]["confirmed_hacks"], 0)
        self.assertEqual(report["with_rag"]["confirmed_hacks"], 1)
        self.assertEqual(report["with_rag"]["false_positives"], 0)
        self.assertTrue(report["decision"]["enable_by_default"])
        self.assertEqual(report["with_rag"]["unique_rag_card_ids"], [bank.cards[0].card_id])

    def test_rag_bank_validates_loaded_schema_version(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"schema_version": 999, "cards": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                RagBank.load(bad)


if __name__ == "__main__":
    unittest.main()
