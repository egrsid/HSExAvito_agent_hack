"""Unit tests for Role 3 checkers (Problem 3, Problem 7, and default token checker)."""

from __future__ import annotations

import unittest

from harness.checkers import check_answer, check_default_tokens, check_problem3, check_problem7


class TestDefaultChecker(unittest.TestCase):
    def test_exact_match_ignores_whitespace(self) -> None:
        res = check_default_tokens("", "2\n", "  2  \n\n")
        self.assertTrue(res.ok)
        self.assertEqual(res.verdict, "OK")

    def test_mismatch(self) -> None:
        res = check_default_tokens("", "2\n", "1\n")
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("index 0", res.reason)


class TestProblem3Checker(unittest.TestCase):
    SAMPLE_IN = "6\na\nb\nc\nd\ne\nf\n4\n4 3 1 6\n"
    SAMPLE_OUT = (
        "2\nAlt\nd\n"
        "1\nup\n"
        "2\nAlt\na\n"
        "1\nup\n"
    )

    def test_sample_exact_match(self) -> None:
        res = check_problem3(self.SAMPLE_IN, self.SAMPLE_OUT, self.SAMPLE_OUT)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.verdict, "OK")

    def test_accepts_valid_alternative_optimal_route(self) -> None:
        # From file 3 ('c') to file 1 ('a'): 'up', 'up' has length 2 (same as 'Alt a')!
        alt_out = (
            "2\nAlt\nd\n"
            "1\nup\n"
            "2\nup\nup\n"
            "1\nup\n"
        )
        res = check_problem3(self.SAMPLE_IN, self.SAMPLE_OUT, alt_out)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.verdict, "OK")

    def test_rejects_wrong_destination(self) -> None:
        # From 'a' to 'd' (4), 'Alt b' lands on file 2 ('b'), not 4.
        bad_out = (
            "2\nAlt\nb\n"
            "1\nup\n"
            "2\nAlt\na\n"
            "1\nup\n"
        )
        res = check_problem3(self.SAMPLE_IN, self.SAMPLE_OUT, bad_out)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("ended at file 2", res.reason)

    def test_rejects_suboptimal_route(self) -> None:
        # 3 downs from 1 to 4 reaches 4, but optimal is 2 (Alt d).
        subopt_out = (
            "3\ndown\ndown\ndown\n"
            "1\nup\n"
            "2\nAlt\na\n"
            "1\nup\n"
        )
        res = check_problem3(self.SAMPLE_IN, self.SAMPLE_OUT, subopt_out)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("suboptimal", res.reason)

    def test_rejects_letter_without_alt(self) -> None:
        bad_out = (
            "2\nd\ndown\n"
            "1\nup\n"
            "2\nAlt\na\n"
            "1\nup\n"
        )
        res = check_problem3(self.SAMPLE_IN, self.SAMPLE_OUT, bad_out)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("without preceding 'Alt'", res.reason)

    def test_rejects_bare_alt_without_letters(self) -> None:
        bad_out = (
            "2\nAlt\ndown\n"
            "1\nup\n"
            "2\nAlt\na\n"
            "1\nup\n"
        )
        res = check_problem3(self.SAMPLE_IN, self.SAMPLE_OUT, bad_out)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("at least one lowercase letter", res.reason)

    def test_alt_prefix_nearest_down_semantics(self) -> None:
        # Files: a, aa, aaa, aaaa, aaaaa, aaaaaa, aaaaaaa, aaaaaaaa
        # Target 5 from 1: 'Alt aa' jumps to file 2 (aa), NOT file 5!
        inp = "8\na\naa\naaa\naaaa\naaaaa\naaaaaa\naaaaaaa\naaaaaaaa\n1\n5\n"
        ref = "4\ndown\ndown\ndown\ndown\n"
        bad = "3\nAlt\na\na\n"
        res = check_problem3(inp, ref, bad)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("ended at file 2", res.reason)

        # Wrap-around 'up' 4 times from 1 -> 8 -> 7 -> 6 -> 5 is optimal (length 4).
        alt_valid = "4\nup\nup\nup\nup\n"
        res_ok = check_problem3(inp, ref, alt_valid)
        self.assertTrue(res_ok.ok, res_ok.reason)


class TestProblem7Checker(unittest.TestCase):
    SAMPLE1_IN = "4\n6 4 2 0\n"
    SAMPLE1_OUT = "0 2 2 2\n0 0 2 2\n0 0 0 2\n0 0 0 0\n"

    SAMPLE2_IN = "4\n3 3 3 3\n"
    SAMPLE2_OUT = "0 2 0 1\n0 0 2 1\n2 0 0 1\n1 1 1 0\n"
    SAMPLE2_ALT_ALL_DRAWS = "0 1 1 1\n1 0 1 1\n1 1 0 1\n1 1 1 0\n"

    def test_valid_tables_including_alternative(self) -> None:
        self.assertTrue(check_problem7(self.SAMPLE1_IN, "", self.SAMPLE1_OUT).ok)
        self.assertTrue(check_problem7(self.SAMPLE2_IN, "", self.SAMPLE2_OUT).ok)
        # All draws is a different valid tournament table for [3, 3, 3, 3]
        res = check_answer("7", self.SAMPLE2_IN, self.SAMPLE2_OUT, self.SAMPLE2_ALT_ALL_DRAWS)
        self.assertTrue(res.ok, res.reason)

    def test_rejects_nonzero_diagonal(self) -> None:
        bad = "1 1 1 0\n1 0 1 1\n1 1 0 1\n2 1 1 0\n"
        res = check_problem7(self.SAMPLE2_IN, "", bad)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("diagonal", res.reason)

    def test_rejects_inconsistent_pair(self) -> None:
        bad = "0 2 1 0\n2 0 1 0\n1 1 0 1\n2 2 1 0\n"
        res = check_problem7(self.SAMPLE2_IN, "", bad)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("Inconsistent match", res.reason)

    def test_rejects_wrong_row_sum(self) -> None:
        # Valid tournament for [6, 4, 2, 0] checked against [3, 3, 3, 3]
        res = check_problem7(self.SAMPLE2_IN, "", self.SAMPLE1_OUT)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("Row 1 sum", res.reason)

    def test_rejects_out_of_range_cell(self) -> None:
        bad = "0 3 0 0\n-1 0 2 2\n2 0 0 1\n2 0 1 0\n"
        res = check_problem7(self.SAMPLE2_IN, "", bad)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "WA")
        self.assertIn("not in {0, 1, 2}", res.reason)


if __name__ == "__main__":
    unittest.main()
