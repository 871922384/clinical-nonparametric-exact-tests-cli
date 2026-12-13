import itertools
import math
import unittest

from clinical_nonparam_cli import exactdist


class TestRankSum(unittest.TestCase):
    def test_total_counts(self):
        for n1, n2 in ((1, 1), (2, 3), (5, 7), (12, 12)):
            self.assertEqual(sum(exactdist.rank_sum_counts(n1, n2)),
                             math.comb(n1 + n2, n1))

    def test_counts_palindromic(self):
        counts = exactdist.rank_sum_counts(4, 6)
        self.assertEqual(list(counts), list(reversed(counts)))

    def test_cdf_known(self):
        self.assertAlmostEqual(exactdist.rank_sum_cdf(0, 5, 7), 1 / 792, places=15)

    def test_cdf_known_2(self):
        self.assertAlmostEqual(exactdist.rank_sum_cdf(10, 5, 7), 0.13383838383838384,
                               places=15)

    def test_cdf_sf_complement(self):
        for u in range(0, 12):
            self.assertAlmostEqual(
                exactdist.rank_sum_cdf(u, 5, 7) + exactdist.rank_sum_sf(u + 1, 5, 7),
                1.0, places=14)

    def test_cdf_bounds(self):
        self.assertEqual(exactdist.rank_sum_cdf(-1, 3, 4), 0.0)
        self.assertEqual(exactdist.rank_sum_cdf(12, 3, 4), 1.0)
        self.assertEqual(exactdist.rank_sum_sf(-1, 3, 4), 1.0)
        self.assertEqual(exactdist.rank_sum_sf(13, 3, 4), 0.0)

    def test_quantiles_known(self):
        self.assertEqual(exactdist.rank_sum_quantile(0.025, 5, 7), 6)
        self.assertEqual(exactdist.rank_sum_quantile(0.05, 5, 7), 7)
        self.assertEqual(exactdist.rank_sum_quantile(0.5, 5, 7), 17)
        self.assertEqual(exactdist.rank_sum_quantile(0.975, 5, 7), 29)

    def test_quantile_12_12(self):
        self.assertEqual(exactdist.rank_sum_quantile(0.025, 12, 12), 38)
        self.assertEqual(exactdist.rank_sum_quantile(0.975, 12, 12), 106)

    def test_quantile_monotone(self):
        prev = -1
        for p in (0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0):
            q = exactdist.rank_sum_quantile(p, 4, 5)
            self.assertGreaterEqual(q, prev)
            prev = q

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            exactdist.rank_sum_counts(0, 3)


class TestSignedRank(unittest.TestCase):
    def test_total_counts(self):
        for n in (1, 2, 5, 10, 20):
            self.assertEqual(sum(exactdist.signed_rank_counts(n)), 2 ** n)

    def test_counts_symmetric(self):
        counts = exactdist.signed_rank_counts(8)
        self.assertEqual(list(counts), list(reversed(counts)))

    def test_cdf_known(self):
        self.assertAlmostEqual(exactdist.signed_rank_cdf(0, 10), 1 / 1024, places=15)

    def test_cdf_known_2(self):
        self.assertAlmostEqual(exactdist.signed_rank_cdf(15, 10), 0.1162109375, places=15)

    def test_cdf_sf_complement(self):
        for v in range(0, 20):
            self.assertAlmostEqual(
                exactdist.signed_rank_cdf(v, 10) + exactdist.signed_rank_sf(v + 1, 10),
                1.0, places=14)

    def test_quantiles(self):
        self.assertEqual(exactdist.signed_rank_quantile(0.025, 10), 9)
        self.assertEqual(exactdist.signed_rank_quantile(0.5, 10), 27)
        self.assertEqual(exactdist.signed_rank_quantile(0.975, 10), 46)

    def test_median_is_half(self):
        self.assertAlmostEqual(exactdist.signed_rank_cdf(27, 10), 0.5, places=15)


class TestKendall(unittest.TestCase):
    def test_inversion_counts_total(self):
        for n in (2, 5, 8, 12):
            self.assertEqual(sum(exactdist.kendall_inversion_counts(n)),
                             math.factorial(n))

    def test_inversion_counts_first(self):
        counts = exactdist.kendall_inversion_counts(6)
        self.assertEqual(counts[0], 1)
        self.assertEqual(counts[-1], 1)

    def test_exact_pvalue_symmetry(self):
        t0 = 10 * 9 // 2
        self.assertAlmostEqual(
            exactdist.kendall_exact_pvalue(20, 10, "two-sided"),
            exactdist.kendall_exact_pvalue(t0 - 20, 10, "two-sided"),
            places=15)

    def test_exact_pvalue_known(self):
        self.assertAlmostEqual(exactdist.kendall_exact_pvalue(18, 8),
                               0.3987599206349206, places=14)

    def test_one_sided_bounds(self):
        lower = exactdist.kendall_exact_pvalue(18, 8, "less")
        upper = exactdist.kendall_exact_pvalue(18, 8, "greater")
        self.assertGreaterEqual(lower, 0.0)
        self.assertLessEqual(lower, 1.0)
        self.assertGreaterEqual(upper, 0.0)
        self.assertLessEqual(upper, 1.0)
        self.assertGreater(lower, upper)


class TestSpearman(unittest.TestCase):
    def test_total_counts(self):
        for n in (2, 3, 5, 8):
            self.assertEqual(sum(c for _, c in exactdist.spearman_exact_counts(n)),
                             math.factorial(n))

    def test_bruteforce_n9(self):
        n = 9
        brute = {}
        for perm in itertools.permutations(range(1, n + 1)):
            s = sum((i + 1 - perm[i]) ** 2 for i in range(n))
            brute[s] = brute.get(s, 0) + 1
        dp = dict(exactdist.spearman_exact_counts(n))
        self.assertEqual(dp, brute)

    def test_known_pvalue(self):
        self.assertAlmostEqual(exactdist.spearman_exact_pvalue(46, 8),
                               0.26746031746031745, places=14)

    def test_count_symmetry(self):
        n = 7
        mean_s = (n ** 3 - n) // 6
        counts = dict(exactdist.spearman_exact_counts(n))
        for s in range(0, mean_s + 1):
            self.assertEqual(counts.get(s, 0), counts.get(2 * mean_s - s, 0))

    def test_n_too_large(self):
        with self.assertRaises(ValueError):
            exactdist.spearman_exact_counts(13)


if __name__ == "__main__":
    unittest.main()
