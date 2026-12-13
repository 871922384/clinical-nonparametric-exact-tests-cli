import unittest

from clinical_nonparam_cli.wilcoxon import (
    walsh_averages,
    wilcoxon_paired_columns,
    wilcoxon_signed_rank,
)

D = [0.8, -0.3, 1.7, 2.2, 0.1, 0.6, -1.2, 2.9, 0.4, 1.1, -0.7, 3.4, 0.9, 1.5, 2.0]


class TestSignedRankExact(unittest.TestCase):
    def setUp(self):
        self.res = wilcoxon_signed_rank(D, exact=True)

    def test_v_statistic(self):
        self.assertEqual(self.res["v_statistic"], 104.0)

    def test_p_value(self):
        self.assertAlmostEqual(self.res["p_value"], 0.01025390625, places=15)

    def test_estimate(self):
        self.assertAlmostEqual(self.res["estimate"], 1.025, places=14)

    def test_conf_int(self):
        lo, hi = self.res["conf_int"]
        self.assertAlmostEqual(lo, 0.25, places=14)
        self.assertAlmostEqual(hi, 1.75, places=14)

    def test_exact(self):
        self.assertTrue(self.res["exact"])
        self.assertFalse(self.res["ties"])

    def test_rank_biserial(self):
        self.assertAlmostEqual(self.res["effect_sizes"]["rank_biserial"], 0.7333333333333333,
                               places=14)

    def test_ci_contains_estimate(self):
        lo, hi = self.res["conf_int"]
        self.assertLessEqual(lo, self.res["estimate"])
        self.assertGreaterEqual(hi, self.res["estimate"])


class TestSignedRankAsymptotic(unittest.TestCase):
    def test_z_and_p(self):
        res = wilcoxon_signed_rank(D, exact=False, correct=True)
        self.assertAlmostEqual(res["z_statistic"], 2.470633978974732, places=13)
        self.assertAlmostEqual(res["p_value"], 0.013487378597561894, places=13)

    def test_no_correction(self):
        a = wilcoxon_signed_rank(D, exact=False, correct=False)
        b = wilcoxon_signed_rank(D, exact=False, correct=True)
        self.assertGreater(a["z_statistic"], b["z_statistic"])

    def test_estimate_is_walsh_median(self):
        res = wilcoxon_signed_rank(D, exact=False)
        self.assertAlmostEqual(res["estimate"], 1.025, places=14)


class TestSignedRankProperties(unittest.TestCase):
    def test_walsh_averages_count(self):
        n = 6
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        self.assertEqual(len(walsh_averages(values)), n * (n + 1) // 2)

    def test_walsh_averages_sorted(self):
        values = [3.0, 1.0, 2.0]
        av = walsh_averages(values)
        self.assertEqual(av, sorted(av))

    def test_zero_differences_dropped(self):
        res = wilcoxon_signed_rank([1.0, 0.0, -2.0, 0.0, 3.0], exact=True)
        self.assertEqual(res["n_nonzero"], 3)
        self.assertEqual(res["n_zero"], 2)

    def test_all_zero(self):
        res = wilcoxon_signed_rank([0.0, 0.0, 0.0])
        self.assertEqual(res["p_value"], 1.0)
        self.assertEqual(res["estimate"], 0.0)
        self.assertEqual(res["conf_int"], [0.0, 0.0])
        self.assertEqual(res["n_nonzero"], 0)

    def test_all_positive(self):
        res = wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0], exact=True)
        self.assertAlmostEqual(res["effect_sizes"]["rank_biserial"], 1.0, places=14)
        self.assertEqual(res["v_statistic"], 10.0)

    def test_ties_fall_back(self):
        res = wilcoxon_signed_rank([1.0, -1.0, 2.0, 2.0, 3.0], exact=True)
        self.assertFalse(res["exact"])
        self.assertTrue(res["ties"])
        self.assertTrue(any("ties" in n for n in res["notes"]))

    def test_sign_flip_symmetry(self):
        a = wilcoxon_signed_rank(D, exact=True)
        b = wilcoxon_signed_rank([-v for v in D], exact=True)
        self.assertAlmostEqual(a["p_value"], b["p_value"], places=15)
        self.assertAlmostEqual(a["estimate"], -b["estimate"], places=13)
        self.assertAlmostEqual(a["v_statistic"] + b["v_statistic"], 120.0, places=14)

    def test_one_sided(self):
        less = wilcoxon_signed_rank(D, exact=True, alternative="less")
        greater = wilcoxon_signed_rank(D, exact=True, alternative="greater")
        self.assertGreater(less["p_value"], greater["p_value"])
        self.assertAlmostEqual(greater["p_value"], 0.005126953125, places=15)
        two = wilcoxon_signed_rank(D, exact=True)
        self.assertAlmostEqual(two["p_value"], 2 * greater["p_value"], places=14)

    def test_median_difference(self):
        res = wilcoxon_signed_rank([1.0, 2.0, 3.0, 10.0])
        self.assertAlmostEqual(res["median_difference"], 2.5, places=14)

    def test_paired_columns(self):
        before = [10.0, 12.0, 9.0, 15.0, 11.0]
        after = [8.0, 11.0, 7.0, 14.0, 9.0]
        res = wilcoxon_paired_columns(before, after, exact=True)
        self.assertEqual(res["n_pairs"], 5)
        self.assertEqual(res["v_statistic"], 15.0)

    def test_paired_length_mismatch(self):
        with self.assertRaises(ValueError):
            wilcoxon_paired_columns([1.0, 2.0], [1.0])

    def test_empty(self):
        with self.assertRaises(ValueError):
            wilcoxon_signed_rank([])

    def test_conf_level_widens(self):
        narrow = wilcoxon_signed_rank(D, exact=True, conf_level=0.90)
        wide = wilcoxon_signed_rank(D, exact=True, conf_level=0.99)
        self.assertLessEqual(wide["conf_int"][0], narrow["conf_int"][0])
        self.assertGreaterEqual(wide["conf_int"][1], narrow["conf_int"][1])

    def test_example_dataset(self):
        before = [142, 138, 151, 147, 133, 156, 149, 144, 139, 152, 146, 141, 137, 154, 148]
        after = [135, 130, 145, 137, 122, 151, 140, 132, 135, 139, 143, 127, 135, 139, 147]
        diffs = [b - a for b, a in zip(before, after)]
        res = wilcoxon_signed_rank(diffs, exact=True)
        self.assertEqual(res["v_statistic"], 120.0)
        self.assertAlmostEqual(res["p_value"], 6.103515625e-05, places=17)
        self.assertAlmostEqual(res["estimate"], 8.0, places=14)


if __name__ == "__main__":
    unittest.main()
