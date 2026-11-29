from itertools import islice, pairwise
from random import Random
import unittest

from harness.final_profiles import _validate_blocks, _points, _SEGMENTS
from harness.strategies.final_stress import FAMILIES, VERSIONS, _cpp_priorities, _shortlist


class ResourceFamiliesTest(unittest.TestCase):
    def test_all_resource_targets_have_at_least_three_sizes(self) -> None:
        self.assertEqual(set(VERSIONS), {"2-5", "4-4", "4-5", "5-1", "5-2", "5-3"})
        validators = {"2": _points, "4": _validate_blocks, "5": _SEGMENTS.validate}
        for family in FAMILIES:
            with self.subTest(family=family.name):
                self.assertGreaterEqual(len(set(family.sizes)), 3)
                validators[family.problem](family.generate(family.sizes[-1], Random(27)))

    def test_radio_seeds_are_deterministic(self) -> None:
        radio = next(family for family in FAMILIES if family.name == "uniform-points")
        data = radio.generate(1200, Random(27))
        self.assertEqual(data, radio.generate(1200, Random(27)))
        self.assertNotEqual(data, radio.generate(1200, Random(28)))
        self.assertEqual(len(set(_points(data))), 1200)

    def test_priority_ties_follow_cpp_and_pick_boundary_peaks(self) -> None:
        self.assertEqual(list(islice(_cpp_priorities(777), 4)), [655685735, -1518486737, 1298611771, 862112678])
        for family in (f for f in FAMILIES if f.name.startswith("priority-peaks")):
            _, size, *values = map(int, family.generate(512, Random(27)).split())
            priorities = list(islice(_cpp_priorities(777), size))
            ordered = [p for p, v in zip(priorities, values) if v == (1 << 18) - 1]
            self.assertGreater(len(ordered), 1)
            if family.name.endswith("left"):
                self.assertTrue(all(a > b for a, b in pairwise(ordered)))
            else:
                self.assertTrue(all(a < b for a, b in pairwise(ordered)))

    def test_paired_prefix_and_sparse_mask_families_cannot_reach_input_maximum(self) -> None:
        for family in (f for f in FAMILIES if "peaks" in f.name or "sparse-mask" in f.name):
            with self.subTest(family=family.name):
                _, size, *values = map(int, family.generate(40, Random(27)).split())
                best = 0
                for start in range(size):
                    xor = maximum = 0
                    for end, value in enumerate(values[start:], start):
                        xor ^= value
                        maximum = max(maximum, value)
                        if end != start:
                            best = max(best, xor & maximum)
                self.assertLess(best, max(values))

    def test_shortlist_requires_reference_ok_and_distinct_families(self) -> None:
        def row(family, size, reference, verdict, confirmed):
            return {
                "input": f"{family}-{size}.in", "family": family, "size": size, "bytes": size, "sha256": str(size),
                "evaluation": {
                    "reference": {"verdict": reference, "cpu_time_s": 0.05},
                    "versions": [{
                        "version_id": "4-5", "verdict": verdict, "is_hack": confirmed, "reason": "",
                        "cpu_time_s": 4,
                    }],
                },
            }

        rows = [
            row("reverse", 1, "WA", "TLE", True),
            row("reverse", 10, "OK", "TLE_UNCONFIRMED", False),
            row("reverse", 30, "OK", "TLE", True),
            row("reverse", 60, "OK", "TLE", True),
            row("alternating", 100, "OK", "TLE", True),
        ]
        selected = _shortlist(rows, ("4-5",))["4-5"]
        self.assertEqual([r["size"] for r in selected], [30, 100])


if __name__ == "__main__":
    unittest.main()
