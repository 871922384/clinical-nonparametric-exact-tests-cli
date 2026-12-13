import math
import unittest

from clinical_nonparam_cli.mannwhitney import mann_whitney

X = [1.2, 2.4, 2.9, 3.5, 4.1, 4.8]
Y = [2.0, 2.6, 3.1, 3.9, 5.2, 5.6, 6.1]


class TestMannWhitneyExact(unittest.TestCase):
    def setUp(self):
        self.res = mann_whitney(X, Y, exact=True)

    def test_u_statistic(self):
        self.assertEqual(self.res["u_statistic"], 14.0)

    def test_wilcoxon_w(self):
        self.assertEqual(self.res["wilcoxon_w"], 35.0)

    def test_p_value(self):
        self.assertAlmostEqual(self.res["p_value"], 0.36596736596736595, places=15)

    def test_estimate(self):
        self.assertAlmostEqual(self.res["estimate"], -0.9, places=15)

    def test_conf_int(self):
        lo, hi = self.res["conf_int"]
        self.assertAlmostEqual(lo, -2.8, places=14)
        self.assertAlmostEqual(hi, 1.0, places=14)

    def test_exact_flag(self):
        self.assertTrue(self.res["exact"])
        self.assertFalse(self.res["ties"])

    def test_effect_sizes(self):
        eff = self.res["effect_sizes"]
        self.assertAlmostEqual(eff["vargha_delaney_a"], 14 / 42, places=15)
        self.assertAlmostEqual(eff["cliffs_delta"], 2 * 14 / 42 - 1, places=15)
        self.assertAlmostEqual(eff["rank_biserial"], eff["cliffs_delta"], places=15)

    def test_ci_contains_estimate(self):
        lo, hi = self.res["conf_int"]
        self.assertLessEqual(lo, self.res["estimate"])
        self.assertGreaterEqual(hi, self.res["estimate"])

    def test_medians(self):
        self.assertAlmostEqual(self.res["median_x"], 3.2, places=15)
        self.assertAlmostEqual(self.res["median_y"], 3.9, places=15)


class TestMannWhitneyAsymptotic(unittest.TestCase):
    def test_no_correction(self):
        res = mann_whitney(X, Y, exact=False, correct=False)
        self.assertAlmostEqual(res["z_statistic"], -1.0, places=14)
        self.assertAlmostEqual(res["p_value"], 0.3173105078629141, places=14)

    def test_continuity_correction(self):
        res = mann_whitney(X, Y, exact=False, correct=True)
        self.assertAlmostEqual(res["z_statistic"], -0.9285714285714286, places=14)
        self.assertAlmostEqual(res["p_value"], 0.35311123450600557, places=14)

    def test_correction_reduces_z(self):
        plain = mann_whitney(X, Y, exact=False, correct=False)
        corrected = mann_whitney(X, Y, exact=False, correct=True)
        self.assertLess(abs(corrected["z_statistic"]), abs(plain["z_statistic"]))

    def test_estimate_is_hl_median(self):
        res = mann_whitney(X, Y, exact=False)
        self.assertAlmostEqual(res["estimate"], -0.9, places=15)

    def test_ci_contains_estimate(self):
        res = mann_whitney(X, Y, exact=False)
        lo, hi = res["conf_int"]
        self.assertLessEqual(lo, res["estimate"])
        self.assertGreaterEqual(hi, res["estimate"])


class TestMannWhitneyProperties(unittest.TestCase):
    def test_swap_symmetry(self):
        a = mann_whitney(X, Y, exact=True)
        b = mann_whitney(Y, X, exact=True)
        self.assertAlmostEqual(a["p_value"], b["p_value"], places=15)
        self.assertAlmostEqual(a["estimate"], -b["estimate"], places=14)
        self.assertAlmostEqual(a["conf_int"][0], -b["conf_int"][1], places=13)
        self.assertAlmostEqual(a["conf_int"][1], -b["conf_int"][0], places=13)

    def test_one_sided_sum(self):
        less = mann_whitney(X, Y, exact=False, alternative="less")
        greater = mann_whitney(X, Y, exact=False, alternative="greater")
        self.assertAlmostEqual(less["p_value"] + greater["p_value"], 1.0, places=14)

    def test_one_sided_exact(self):
        less = mann_whitney(X, Y, exact=True, alternative="less")
        greater = mann_whitney(X, Y, exact=True, alternative="greater")
        self.assertAlmostEqual(less["p_value"], 0.18298368298368298, places=14)
        self.assertAlmostEqual(greater["p_value"], 0.8525641025641025, places=14)
        self.assertGreater(greater["p_value"], less["p_value"])

    def test_complete_separation(self):
        res = mann_whitney([1, 2, 3], [10, 11, 12], exact=True)
        self.assertAlmostEqual(res["effect_sizes"]["vargha_delaney_a"], 0.0, places=15)
        self.assertAlmostEqual(res["effect_sizes"]["cliffs_delta"], -1.0, places=15)
        self.assertLess(res["p_value"], 0.15)

    def test_ties_fall_back(self):
        res = mann_whitney([1, 2, 2, 3], [2, 3, 3, 4], exact=True)
        self.assertFalse(res["exact"])
        self.assertTrue(res["ties"])
        self.assertTrue(any("ties" in n for n in res["notes"]))

    def test_all_equal(self):
        res = mann_whitney([1, 1], [1, 1], exact=False)
        self.assertAlmostEqual(res["p_value"], 1.0, places=14)
        self.assertAlmostEqual(res["effect_sizes"]["cliffs_delta"], 0.0, places=14)

    def test_single_observation(self):
        res = mann_whitney([1.0], [2.0, 3.0, 4.0], exact=True)
        self.assertEqual(res["u_statistic"], 0.0)
        self.assertAlmostEqual(res["p_value"], 0.5, places=14)

    def test_default_exact_for_small(self):
        res = mann_whitney([1, 2, 3], [4, 5, 6])
        self.assertTrue(res["exact"])

    def test_default_asymptotic_for_large(self):
        x = list(range(1, 16))
        y = list(range(20, 35))
        res = mann_whitney(x, y)
        self.assertFalse(res["exact"])

    def test_alternative_validation(self):
        with self.assertRaises(ValueError):
            mann_whitney(X, Y, alternative="up")

    def test_empty_sample(self):
        with self.assertRaises(ValueError):
            mann_whitney([], Y)

    def test_conf_level(self):
        res = mann_whitney(X, Y, exact=True, conf_level=0.90)
        self.assertEqual(res["conf_level"], 0.90)
        wide = mann_whitney(X, Y, exact=True, conf_level=0.99)
        self.assertLessEqual(wide["conf_int"][0], res["conf_int"][0])
        self.assertGreaterEqual(wide["conf_int"][1], res["conf_int"][1])

    def test_example_dataset(self):
        x = [1.2, 1.9, 2.4, 2.8, 3.1, 3.6, 4.2, 4.7, 5.3, 5.9, 6.4, 7.1]
        y = [2.6, 3.3, 3.9, 4.4, 5.0, 5.6, 6.2, 6.9, 7.5, 8.1, 8.8, 9.6]
        res = mann_whitney(x, y, exact=True)
        self.assertEqual(res["u_statistic"], 37.0)
        self.assertAlmostEqual(res["p_value"], 0.0449019952990878, places=13)
        self.assertAlmostEqual(res["estimate"], -2.0, places=13)

    def test_effect_size_range(self):
        res = mann_whitney(X, Y)
        eff = res["effect_sizes"]
        for key in ("vargha_delaney_a", "common_language", "probability_superiority"):
            self.assertGreaterEqual(eff[key], 0.0)
            self.assertLessEqual(eff[key], 1.0)
        for key in ("cliffs_delta", "rank_biserial"):
            self.assertGreaterEqual(eff[key], -1.0)
            self.assertLessEqual(eff[key], 1.0)


if __name__ == "__main__":
    unittest.main()
