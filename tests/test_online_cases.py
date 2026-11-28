import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from countertests import ROOT, Result, Runner, database, save_candidate
from harness.input_gate import validate_contest_candidate
from harness.judge_state import store_credited
from harness.strategies.online_cases import GENERATOR_VERSION, generate_cases
from search_wa import review_case
from seed_cases import parallel_edge_overflow, problem8_backup_cases, seed
from submit_tests import pack

CXX_AVAILABLE = any(shutil.which(name) for name in ("g++", "clang++", "c++"))


class OnlineCaseTests(unittest.TestCase):
    def test_families_are_reproducible_and_valid(self):
        checks = {
            "2": self.check_gcd,
            "3": self.check_files,
            "6": self.check_cards,
            "7": self.check_tournament,
            "8": self.check_graph,
            "10": self.check_polygon,
        }
        for problem, check in checks.items():
            with self.subTest(problem=problem):
                cases = list(generate_cases(problem, seed=27, limit=20))
                self.assertEqual(cases, list(generate_cases(problem, seed=27, limit=20)))
                self.assertEqual(cases[:5], list(generate_cases(problem, seed=27, limit=5)))
                self.assertNotEqual(cases, list(generate_cases(problem, seed=28, limit=20)))
                self.assertEqual(len(cases), 20)
                self.assertGreater(len(set(cases)), 10)
                for data in cases:
                    validate_contest_candidate(problem, data)
                    check(data)

    def test_series_are_bounded(self):
        self.assertEqual(list(generate_cases("7", seed=27, limit=0)), [])
        with self.assertRaises(ValueError):
            list(generate_cases("4", seed=27, limit=1))
        with self.assertRaises(ValueError):
            list(generate_cases("7", seed=27, limit=-1))

    def check_gcd(self, data):
        first, second = data.splitlines()
        for value in (first, second):
            self.assertTrue(value.isdigit())
            self.assertTrue(1 <= int(value) <= 10**9)

    def check_files(self, data):
        first, *names, k, targets = data.splitlines()
        self.assertEqual(int(first), len(set(names)))
        self.assertTrue(all(re.fullmatch(rb"[a-z]{1,2000}", name) for name in names))
        indexes = list(map(int, targets.split()))
        self.assertEqual(len(indexes), int(k))
        self.assertTrue(all(1 <= i <= len(names) for i in indexes))

    def check_cards(self, data):
        seconds, rates = data.splitlines()
        values = list(map(int, rates.split()))
        self.assertEqual(len(values), 31)
        self.assertTrue(all(1 <= n <= 10**9 for n in [int(seconds), *values]))

    def check_tournament(self, data):
        k, *scores = map(int, data.split())
        self.assertEqual(len(scores), k)
        self.assertEqual(sum(scores), k * (k - 1))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def check_graph(self, data):
        header, *edges, endpoints = (tuple(map(int, row.split())) for row in data.splitlines())
        count, edge_count = header
        self.assertEqual(edge_count, len(edges))
        self.assertNotEqual(*endpoints)
        components = [{v} for v in range(1, count + 1)]
        for a, b in edges:
            self.assertNotEqual(a, b)
            first = next(group for group in components if a in group)
            second = next(group for group in components if b in group)
            if first is not second:
                first.update(second)
                components.remove(second)
        self.assertEqual(len(components), 1)

    def check_polygon(self, data):
        header, *vertices = (tuple(map(int, row.split())) for row in data.splitlines())
        count, x, y = header
        self.assertEqual(count, len(set(vertices)))
        self.assertIn(count, (4, 6))
        self.assertTrue(all(-10000 <= a <= 10000 for a in (x, y)))
        edges = list(zip(vertices, vertices[1:] + vertices[:1]))
        self.assertTrue(all((a == c) != (b == d) for (a, b), (c, d) in edges))
        directions = [(c - a, d - b) for (a, b), (c, d) in edges]
        turns = [
            a * d - b * c
            for (a, b), (c, d) in zip(directions, directions[1:] + directions[:1])
        ]
        self.assertEqual(sum(1 for turn in turns if turn > 0) in (0, count), count == 4)


class SeedIntegrationTests(unittest.TestCase):
    def test_judge_credits_are_authoritative_and_reference_runs_once_per_case(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            versions = {f"{task}-{number}" for task in range(1, 11) for number in range(1, 6)}
            store_credited(work, versions - {"2-4", "2-5"})
            save_candidate(work, "2-4", b"999999999\n999999999\n", "WA", "prior")
            with (
                patch("search_wa.solution", side_effect=lambda _directory, version: version),
                patch("seed_cases.Runner") as runner,
            ):
                runner.return_value.run.side_effect = lambda name, _: Result(
                    stdout=b"1\n" if name == "2-correct" else b"2\n", code=0,
                )
                report = seed(Path("problems"), work, seed_value=27, limit=2)
            calls = [entry.args for entry in runner.return_value.run.call_args_list]
            self.assertEqual(len(calls), 3 * report[2]["checked"])
            self.assertTrue(calls)
            for i in range(0, len(calls), 3):
                batch = calls[i:i + 3]
                self.assertEqual([version for version, _ in batch], ["2-correct", "2-4", "2-5"])
                self.assertEqual(len({data for _, data in batch}), 1)
            self.assertEqual(report[2]["found"], ["2-4", "2-5"])
            self.assertEqual(report[2]["generator"], {"version": GENERATOR_VERSION, "seed": 27, "limit": 2})
            self.assertEqual(report[2]["without_new_wa"], [])
            self.assertEqual(report[4]["checked"], 0)

    def test_pack_selects_smallest_unblocked_candidate_per_version(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            save_candidate(work, "2-4", b"longest\n", "WA", "evidence")
            shortest = save_candidate(work, "2-4", b"1\n", "WA", "evidence")
            with database(work) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 2)
            output = work / "batch.zip"
            pack(work, output, [], 1)
            from zipfile import ZipFile

            with ZipFile(output) as archive:
                self.assertEqual(archive.read("2-4.in"), shortest.read_bytes())

    def test_review_case_and_seed_save_re_candidates(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            versions = {f"{task}-{number}" for task in range(1, 11) for number in range(1, 6)}
            store_credited(work, versions - {"8-3"})
            with (
                patch("search_wa.solution", side_effect=lambda _directory, version: version),
                patch("seed_cases.Runner") as runner,
            ):
                runner.return_value.run.side_effect = lambda name, data: Result(
                    stdout=b"0\n" if name == "8-correct" or b"2 100000" not in data else b"",
                    code=0 if name == "8-correct" or b"2 100000" not in data else -11,
                )
                report = seed(Path("problems"), work, seed_value=27, limit=0)
            self.assertEqual(report[8]["found"], ["8-3"])
            self.assertEqual(report[8]["without_new_wa"], [])
            with database(work) as db:
                rows = db.execute("SELECT version, kind FROM candidates").fetchall()
                self.assertEqual([(row["version"], row["kind"]) for row in rows], [("8-3", "RE")])

    def test_problem8_overflow_cases_are_valid(self):
        cases = {"parallel": parallel_edge_overflow(), **problem8_backup_cases()}
        for name, data in cases.items():
            with self.subTest(case=name):
                validate_contest_candidate(8, data)

    @unittest.skipUnless(CXX_AVAILABLE, "C++ compiler required")
    def test_problem8_3_fails_on_parallel_edge_overflow(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            data = parallel_edge_overflow()
            observations = review_case(ROOT / "problems" / "8", data, Runner(work), work, versions=[3])
            self.assertTrue(observations["8-3"].startswith(("WA, ", "RE, ")), observations["8-3"])


if __name__ == "__main__":
    unittest.main()
