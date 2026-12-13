import math
import unittest

from clinical_nonparam_cli.friedman import (
    conover_posthoc,
    friedman,
    nemenyi_posthoc,
    studentized_range_cdf,
)

M = [
    [9, 7, 5, 6],
    [8, 6, 4, 5],
    [7, 5, 3, 4],
    [8, 7, 5, 5],
    [9, 8, 6, 7],
]
NAMES = ["baseline", "week4", "week8", "week12"]


class TestFriedman(unittest.TestCase):
    def setUp(self):
        self.res = friedman(M, condition_names=NAMES)

    def test_statistic(self):
        self.assertAlmostEqual(self.res["statistic"], 14.755102040816327, places=13)

    def test_df(self):
        self.assertEqual(self.res["df"], 3)

    def test_p_value(self):
        self.assertAlmostEqual(self.res["p_value"], 0.0020383539187018122, places=13)

    def test_blocks_and_conditions(self):
        self.assertEqual(self.res["n_blocks"], 5)
        self.assertEqual(self.res["k"], 4)

    def test_rank_sums(self):
        self.assertEqual(self.res["rank_sums"], [20.0, 15.0, 5.5, 9.5])

    def test_mean_ranks(self):
        self.assertEqual(self.res["mean_ranks"], [4.0, 3.0, 1.1, 1.9])

    def test_kendall_w(self):
        self.assertAlmostEqual(self.res["effect_sizes"]["kendalls_w"],
                               0.9836734693877551, places=13)

    def test_ties(self):
        self.assertTrue(self.res["ties"])

    def test_posthoc_pairs(self):
        self.assertEqual(len(self.res["posthoc"]), 6)

    def test_conover_known_t(self):
        first = self.res["posthoc"][0]
        self.assertEqual(first["group_a"], "baseline")
        self.assertEqual(first["group_b"], "week4")
        self.assertAlmostEqual(first["t_statistic"], 8.660254037844387, places=12)

    def test_adjusted_ge_raw(self):
        for p in self.res["posthoc"]:
            self.assertGreaterEqual(p["p_adjusted"], p["p_value"] - 1e-15)

    def test_nemenyi(self):
        res = friedman(M, condition_names=NAMES, posthoc_method="nemenyi")
        self.assertEqual(res["posthoc_method"], "nemenyi")
        self.assertEqual(len(res["posthoc"]), 6)
        for p in res["posthoc"]:
            self.assertGreaterEqual(p["p_value"], 0.0)
            self.assertLessEqual(p["p_value"], 1.0)

    def test_no_posthoc(self):
        res = friedman(M, posthoc=None)
        self.assertNotIn("posthoc", res)

    def test_error_ragged(self):
        with self.assertRaises(ValueError):
            friedman([[1, 2, 3], [1, 2]])

    def test_error_single_block(self):
        with self.assertRaises(ValueError):
            friedman([[1, 2, 3]])

    def test_error_single_condition(self):
        with self.assertRaises(ValueError):
            friedman([[1], [2]])

    def test_error_missing(self):
        with self.assertRaises(ValueError):
            friedman([[1.0, float("nan")], [2.0, 3.0]])

    def test_no_ties(self):
        res = friedman([[1, 2, 3], [2, 3, 1], [3, 1, 2]])
        self.assertFalse(res["ties"])

    def test_all_tied_within_blocks(self):
        res = friedman([[5, 5, 5], [7, 7, 7], [1, 1, 1]])
        self.assertAlmostEqual(res["statistic"], 0.0, places=14)
        self.assertAlmostEqual(res["p_value"], 1.0, places=14)


class TestStudentizedRange(unittest.TestCase):
    def test_critical_value_k3(self):
        self.assertAlmostEqual(studentized_range_cdf(3.314, 3), 0.95, places=4)

    def test_critical_value_k2(self):
        # For k=2 the studentized range is sqrt(2) * |Z|; q=2.772 -> 0.95.
        self.assertAlmostEqual(studentized_range_cdf(2.772, 2), 0.95, places=4)

    def test_monotone(self):
        values = [studentized_range_cdf(q, 4) for q in (1, 2, 3, 4, 5)]
        self.assertEqual(values, sorted(values))

    def test_zero(self):
        self.assertEqual(studentized_range_cdf(0.0, 3), 0.0)


class TestPosthocHelpers(unittest.TestCase):
    def test_conover_count(self):
        ranks = [[1.0, 2.0, 3.0, 4.0]] * 5
        pairs = conover_posthoc(NAMES, ranks, 5, 4)
        self.assertEqual(len(pairs), 6)

    def test_nemenyi_count(self):
        pairs = nemenyi_posthoc(NAMES, [20.0, 15.0, 5.5, 9.5], 5, 4)
        self.assertEqual(len(pairs), 6)

    def test_nemenyi_symmetry(self):
        pairs = nemenyi_posthoc(NAMES, [20.0, 15.0, 5.5, 9.5], 5, 4, adjust_method="none")
        for p in pairs:
            self.assertAlmostEqual(p["q_statistic"], abs(p["rank_difference"])
                                   / math.sqrt(4 * 5 / 30.0), places=12)


if __name__ == "__main__":
    unittest.main()
