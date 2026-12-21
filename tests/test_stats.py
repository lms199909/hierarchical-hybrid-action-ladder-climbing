"""统计模块单元测试（stdlib only，可在任何 Python 3.7+ 上跑）。

    python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complete import stats  # noqa: E402


class TestWilson(unittest.TestCase):
    def test_known_value(self):
        lo, hi = stats.wilson_ci(63, 100)
        self.assertTrue(0.53 < lo < 0.55, lo)
        self.assertTrue(0.71 < hi < 0.73, hi)

    def test_contains_point_estimate(self):
        for k, n in [(0, 10), (1, 10), (5, 10), (10, 10), (63, 100)]:
            lo, hi = stats.wilson_ci(k, n)
            self.assertLessEqual(lo, k / n)
            self.assertGreaterEqual(hi, k / n)

    def test_bounds(self):
        lo, hi = stats.wilson_ci(0, 10)
        self.assertEqual(lo, 0.0)
        lo, hi = stats.wilson_ci(10, 10)
        self.assertEqual(hi, 1.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            stats.wilson_ci(11, 10)


class TestMcNemar(unittest.TestCase):
    def test_strong_disagreement(self):
        p = stats.mcnemar_exact(10, 2)
        self.assertLess(p, 0.05)

    def test_no_disagreement(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)

    def test_symmetry(self):
        self.assertAlmostEqual(stats.mcnemar_exact(7, 3), stats.mcnemar_exact(3, 7))


class TestAggregate(unittest.TestCase):
    def test_three_seeds(self):
        recs = [
            {"method": "m", "stage": "catch", "seed": 0, "episodes": 100, "successes": 60},
            {"method": "m", "stage": "catch", "seed": 1, "episodes": 100, "successes": 64},
            {"method": "m", "stage": "catch", "seed": 2, "episodes": 100, "successes": 68},
        ]
        rows = stats.aggregate(recs)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["runs"], 3)
        self.assertAlmostEqual(row["mean"], 0.64)
        self.assertAlmostEqual(row["pooled"], 0.64)
        self.assertGreater(row["std"], 0)
        self.assertLess(row["ci_low"], row["ci_high"])

    def test_grouping(self):
        recs = [
            {"method": "a", "stage": "catch", "seed": 0, "episodes": 10, "successes": 5},
            {"method": "b", "stage": "catch", "seed": 0, "episodes": 10, "successes": 8},
        ]
        rows = stats.aggregate(recs)
        self.assertEqual(len(rows), 2)


class TestTable(unittest.TestCase):
    def test_markdown(self):
        rows = [
            {"method": "m", "stage": "catch", "runs": 3, "seeds": [0, 1, 2],
             "episodes_total": 300, "successes_total": 192, "mean": 0.64, "std": 0.04,
             "ci_low": 0.58, "ci_high": 0.69, "pooled": 0.64}
        ]
        text = stats.format_markdown_table(rows)
        self.assertIn("| m | catch |", text)
        self.assertIn("Wilson", text)


class TestFullClimb(unittest.TestCase):
    def test_summary(self):
        cycles = [
            {"success": True, "rungs": 8},
            {"success": False, "rungs": 5, "failed_stage": "catch"},
            {"success": False, "rungs": 2, "failed_stage": "tai"},
            {"success": False, "rungs": 3, "failed_stage": "catch"},
        ]
        s = stats.summarise_full_climb(cycles)
        self.assertEqual(s["cycles"], 4)
        self.assertEqual(s["successes"], 1)
        self.assertEqual(s["max_rungs"], 8)
        self.assertAlmostEqual(s["max_height_m"], 8 * 0.07)
        self.assertEqual(s["failure_distribution"]["catch"], 2)


if __name__ == "__main__":
    unittest.main()
