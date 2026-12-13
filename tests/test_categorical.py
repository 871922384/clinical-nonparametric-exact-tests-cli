import math
import unittest

from clinical_nonparam_cli import categorical


class TestFisher2x2(unittest.TestCase):
    def setUp(self):
        self.res = categorical.fisher_2x2([[8, 2], [3, 9]])

    def test_p_value(self):
        self.assertAlmostEqual(self.res["p_value"], 0.029973122852379779, places=14)

    def test_mid_p(self):
        self.assertAlmostEqual(self.res["mid_p_value"], 0.008922192358724938, places=13)
        self.assertLess(self.res["mid_p_value"], self.res["p_value"])

    def test_sample_odds_ratio(self):
        self.assertAlmostEqual(self.res["odds_ratio"], 12.0, places=15)

    def test_conditional_mle(self):
        self.assertAlmostEqual(self.res["conditional_mle_odds_ratio"],
                               10.402998984674966, places=10)

    def test_conf_int_contains_estimate(self):
        lo, hi = self.res["conf_int"]
        self.assertLess(lo, 12.0)
        self.assertGreater(hi, 12.0)

    def test_conf_int_close_to_r(self):
        lo, hi = self.res["conf_int"]
        self.assertAlmostEqual(lo, 1.1896802750100168, delta=1e-2)
        self.assertAlmostEqual(hi, 157.52660354202311, delta=1.0)

    def test_one_sided(self):
        less = categorical.fisher_2x2([[8, 2], [3, 9]], alternative="less")
        greater = categorical.fisher_2x2([[8, 2], [3, 9]], alternative="greater")
        self.assertAlmostEqual(less["p_value"], 0.9990473922362486, places=13)
        self.assertAlmostEqual(greater["p_value"], 0.014986561426190002, places=13)
        self.assertLess(greater["p_value"], 0.05)

    def test_table_order_invariance(self):
        a = categorical.fisher_2x2([[8, 2], [3, 9]])
        b = categorical.fisher_2x2([[2, 8], [9, 3]])
        self.assertAlmostEqual(a["p_value"], b["p_value"], places=15)

    def test_transpose_invariance(self):
        a = categorical.fisher_2x2([[8, 2], [3, 9]])
        b = categorical.fisher_2x2([[8, 3], [2, 9]])
        self.assertAlmostEqual(a["p_value"], b["p_value"], places=15)

    def test_symmetric_table(self):
        res = categorical.fisher_2x2([[5, 5], [5, 5]])
        self.assertAlmostEqual(res["p_value"], 1.0, places=13)
        self.assertAlmostEqual(res["conditional_mle_odds_ratio"], 1.0, places=10)

    def test_zero_cell(self):
        res = categorical.fisher_2x2([[10, 0], [0, 10]])
        self.assertLess(res["p_value"], 0.001)
        self.assertTrue(math.isinf(res["odds_ratio"]))

    def test_expected_counts(self):
        expected = self.res["expected_counts"]
        self.assertAlmostEqual(sum(expected[0]) + sum(expected[1]), 22.0, places=12)

    def test_invalid_table(self):
        with self.assertRaises(ValueError):
            categorical.fisher_2x2([[1, 2, 3], [4, 5, 6]])

    def test_negative_counts(self):
        with self.assertRaises(ValueError):
            categorical.fisher_2x2([[-1, 2], [3, 4]])


class TestFreemanHalton(unittest.TestCase):
    def test_known_p(self):
        res = categorical.fisher_freeman_halton([[3, 2, 1], [1, 4, 2]])
        self.assertAlmostEqual(res["p_value"], 0.49300699300699313, places=13)

    def test_known_p2(self):
        res = categorical.fisher_freeman_halton([[5, 0, 3], [1, 4, 2]])
        self.assertAlmostEqual(res["p_value"], 0.04972804972804986, places=13)

    def test_three_by_three(self):
        res = categorical.fisher_freeman_halton([[3, 5, 0], [2, 1, 4], [6, 2, 2]])
        self.assertAlmostEqual(res["p_value"], 0.071211007326230896, places=12)

    def test_simulated_deterministic(self):
        table = [[10, 5, 3], [4, 9, 2], [1, 2, 8]]
        a = categorical.fisher_freeman_halton(table, simulate=True, n_sim=500, seed=7)
        b = categorical.fisher_freeman_halton(table, simulate=True, n_sim=500, seed=7)
        self.assertEqual(a["p_value"], b["p_value"])
        self.assertTrue(a["simulated"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            categorical.fisher_freeman_halton([[1, 2, 3]])


class TestTrend(unittest.TestCase):
    def test_known(self):
        res = categorical.cochran_armitage([3, 6, 9, 12], [20, 20, 20, 20])
        self.assertAlmostEqual(res["statistic"], 9.6, places=13)
        self.assertAlmostEqual(res["p_value"], 0.0019457736937391493, places=13)

    def test_z_squared(self):
        res = categorical.cochran_armitage([3, 6, 9, 12], [20, 20, 20, 20])
        self.assertAlmostEqual(res["z_statistic"] ** 2, res["statistic"], places=14)

    def test_custom_scores(self):
        res = categorical.cochran_armitage([3, 6, 9, 12], [20, 20, 20, 20],
                                           scores=[0, 1, 2, 3])
        self.assertAlmostEqual(res["statistic"], 9.6, places=13)

    def test_no_trend(self):
        res = categorical.cochran_armitage([5, 5, 5], [20, 20, 20])
        self.assertAlmostEqual(res["statistic"], 0.0, places=13)
        self.assertAlmostEqual(res["p_value"], 1.0, places=13)

    def test_exact_permutation(self):
        res = categorical.cochran_armitage([1, 2, 3], [5, 5, 5], exact=True)
        self.assertTrue(res["exact"])
        self.assertGreaterEqual(res["p_value"], 0.0)
        self.assertLessEqual(res["p_value"], 1.0)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            categorical.cochran_armitage([5], [4])


class TestCochranQ(unittest.TestCase):
    def test_known(self):
        m = [[1, 0, 1, 1], [0, 0, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0],
             [1, 1, 1, 0], [1, 0, 1, 1], [0, 0, 0, 1], [1, 1, 1, 1]]
        res = categorical.cochran_q(m)
        self.assertAlmostEqual(res["statistic"], 1.3333333333333333, places=14)
        self.assertAlmostEqual(res["p_value"], 0.7212333746277604, places=13)
        self.assertEqual(res["df"], 3)

    def test_all_agree(self):
        res = categorical.cochran_q([[1, 1, 1], [0, 0, 0], [1, 1, 1]])
        self.assertAlmostEqual(res["statistic"], 0.0, places=14)
        self.assertAlmostEqual(res["p_value"], 1.0, places=14)

    def test_binary_validation(self):
        with self.assertRaises(ValueError):
            categorical.cochran_q([[1, 2], [0, 1]])


class TestExactBinomial(unittest.TestCase):
    def test_known(self):
        res = categorical.exact_binomial(8, 10)
        self.assertAlmostEqual(res["p_value"], 0.109375, places=13)
        self.assertAlmostEqual(res["proportion"], 0.8, places=15)

    def test_clopper_pearson(self):
        res = categorical.exact_binomial(8, 10)
        lo, hi = res["conf_int"]
        self.assertAlmostEqual(lo, 0.44390453769235855, places=12)
        self.assertAlmostEqual(hi, 0.97478927367316659, places=12)

    def test_one_sided(self):
        greater = categorical.exact_binomial(8, 10, alternative="greater")
        self.assertAlmostEqual(greater["p_value"], 0.0546875, places=13)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            categorical.exact_binomial(11, 10)


class TestCorrelation(unittest.TestCase):
    def setUp(self):
        self.x = [1.2, 1.9, 2.4, 2.8, 3.1, 3.6, 4.2, 4.7, 5.3, 5.9, 6.4, 7.1]
        self.y = [21, 11, 18, 15, 23, 14, 27, 28, 26, 22, 17, 31]

    def test_spearman(self):
        res = categorical.spearman(self.x, self.y)
        self.assertAlmostEqual(res["estimate"], 0.5384615384615384, places=14)
        self.assertAlmostEqual(res["statistic"], 132.0, places=13)
        self.assertAlmostEqual(res["p_value"], 0.07495189160119715, places=13)

    def test_spearman_perfect(self):
        res = categorical.spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        self.assertAlmostEqual(res["estimate"], 1.0, places=14)
        self.assertAlmostEqual(res["statistic"], 0.0, places=14)

    def test_spearman_ties(self):
        res = categorical.spearman([1, 2, 2, 3, 4], [2, 3, 3, 5, 6])
        self.assertFalse(res["exact"])
        self.assertTrue(res["ties"])

    def test_spearman_one_sided(self):
        less = categorical.spearman(self.x, self.y, alternative="less")
        greater = categorical.spearman(self.x, self.y, alternative="greater")
        self.assertGreater(less["p_value"], greater["p_value"])
        self.assertAlmostEqual(greater["p_value"], 0.03747594580059858, places=13)
        two = categorical.spearman(self.x, self.y)
        self.assertAlmostEqual(two["p_value"], 2 * greater["p_value"], places=14)

    def test_kendall(self):
        res = categorical.kendall(self.x, self.y)
        self.assertAlmostEqual(res["estimate"], 0.36363636363636365, places=14)
        self.assertEqual(res["statistic"], 45.0)
        self.assertAlmostEqual(res["p_value"], 0.11595087782587776, places=13)

    def test_kendall_perfect(self):
        res = categorical.kendall([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertAlmostEqual(res["estimate"], 1.0, places=14)
        self.assertEqual(res["concordant"], 6)
        self.assertEqual(res["discordant"], 0)

    def test_kendall_ties(self):
        res = categorical.kendall([1, 2, 2, 3], [1, 2, 3, 4])
        self.assertFalse(res["exact"])
        self.assertTrue(res["ties"])
        self.assertLess(res["estimate"], 1.0)

    def test_kendall_counts(self):
        res = categorical.kendall([1, 2, 3, 4], [4, 3, 2, 1])
        self.assertEqual(res["discordant"], 6)
        self.assertAlmostEqual(res["estimate"], -1.0, places=14)

    def test_spearman_conf_int(self):
        res = categorical.spearman(self.x, self.y)
        lo, hi = res["conf_int"]
        self.assertLessEqual(lo, res["estimate"])
        self.assertGreaterEqual(hi, res["estimate"])
        self.assertGreaterEqual(lo, -1.0)
        self.assertLessEqual(hi, 1.0)

    def test_kendall_conf_int(self):
        res = categorical.kendall(self.x, self.y)
        lo, hi = res["conf_int"]
        self.assertLessEqual(lo, res["estimate"])
        self.assertGreaterEqual(hi, res["estimate"])

    def test_perfect_correlation_ci(self):
        res = categorical.spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        self.assertEqual(res["conf_int"], [1.0, 1.0])

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            categorical.spearman([1, 2], [1])

    def test_constant_input(self):
        res = categorical.spearman([1, 1, 1, 1], [1, 2, 3, 4])
        self.assertTrue(math.isnan(res["estimate"]))
        self.assertEqual(res["p_value"], 1.0)

    def test_kendall_constant_input(self):
        res = categorical.kendall([1, 1, 1, 1], [1, 2, 3, 4])
        self.assertTrue(math.isnan(res["estimate"]))
        self.assertEqual(res["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
