import math
import unittest

from clinical_nonparam_cli import dist


class TestNormal(unittest.TestCase):
    def test_cdf_at_zero(self):
        self.assertAlmostEqual(dist.norm_cdf(0.0), 0.5, places=15)

    def test_cdf_symmetry(self):
        for z in (0.1, 0.7, 1.3, 2.5, 4.0):
            self.assertAlmostEqual(dist.norm_cdf(-z), 1.0 - dist.norm_cdf(z), places=15)

    def test_sf_complement(self):
        for z in (-2.0, 0.0, 1.5, 3.0):
            self.assertAlmostEqual(dist.norm_cdf(z) + dist.norm_sf(z), 1.0, places=15)

    def test_975_quantile(self):
        self.assertAlmostEqual(dist.norm_ppf(0.975), 1.959963984540054, places=12)

    def test_025_quantile(self):
        self.assertAlmostEqual(dist.norm_ppf(0.025), -1.959963984540054, places=12)

    def test_ppf_round_trip(self):
        for p in (0.001, 0.01, 0.2, 0.5, 0.8, 0.99, 0.999):
            self.assertAlmostEqual(dist.norm_cdf(dist.norm_ppf(p)), p, places=13)

    def test_ppf_extremes(self):
        self.assertEqual(dist.norm_ppf(0.0), -math.inf)
        self.assertEqual(dist.norm_ppf(1.0), math.inf)

    def test_pdf_integrates(self):
        # Simpson's rule sanity check on the density.
        h = 0.01
        total = 0.0
        x = -8.0
        while x < 8.0:
            total += (dist.norm_pdf(x) + 4 * dist.norm_pdf(x + h) + dist.norm_pdf(x + 2 * h)) * h / 3
            x += 2 * h
        self.assertAlmostEqual(total, 1.0, places=8)


class TestGammaChiSquare(unittest.TestCase):
    def test_chi2_sf_median(self):
        # Median of chi-square(1) is 0.454936423119572.
        self.assertAlmostEqual(dist.chi2_cdf(0.454936423119572, 1), 0.5, places=10)

    def test_chi2_critical(self):
        self.assertAlmostEqual(dist.chi2_sf(3.841458820694124, 1), 0.05, places=12)

    def test_chi2_df2(self):
        # chi-square(2) CDF is 1 - exp(-x/2).
        for x in (0.5, 1.0, 2.0, 5.0):
            self.assertAlmostEqual(dist.chi2_cdf(x, 2), 1.0 - math.exp(-x / 2), places=13)

    def test_chi2_complement(self):
        for x in (0.2, 1.5, 7.0):
            self.assertAlmostEqual(dist.chi2_cdf(x, 3) + dist.chi2_sf(x, 3), 1.0, places=14)

    def test_chi2_ppf_round_trip(self):
        for p in (0.01, 0.25, 0.5, 0.9, 0.99):
            self.assertAlmostEqual(dist.chi2_cdf(dist.chi2_ppf(p, 4), 4), p, places=9)

    def test_gammainc_zero(self):
        self.assertEqual(dist.gammainc_reg_lower(2.0, 0.0), 0.0)
        self.assertEqual(dist.gammainc_reg_upper(2.0, 0.0), 1.0)


class TestBetaT(unittest.TestCase):
    def test_beta_uniform(self):
        # Beta(1,1) is uniform.
        for x in (0.1, 0.4, 0.9):
            self.assertAlmostEqual(dist.betainc_reg(1, 1, x), x, places=14)

    def test_beta_ppf_round_trip(self):
        for p in (0.05, 0.3, 0.7, 0.95):
            x = dist.beta_ppf(p, 2.0, 5.0)
            self.assertAlmostEqual(dist.betainc_reg(2.0, 5.0, x), p, places=10)

    def test_t_quantile(self):
        self.assertAlmostEqual(dist.t_sf(2.2281388519649385, 10), 0.025, places=11)

    def test_t_symmetry(self):
        self.assertAlmostEqual(dist.t_cdf(-1.5, 7), dist.t_sf(1.5, 7), places=14)

    def test_t_ppf_round_trip(self):
        for p in (0.05, 0.5, 0.9):
            self.assertAlmostEqual(dist.t_cdf(dist.t_ppf(p, 9), 9), p, places=8)


class TestBinomialHypergeom(unittest.TestCase):
    def test_binom_pmf_sums(self):
        total = sum(dist.binom_pmf(k, 20, 0.3) for k in range(21))
        self.assertAlmostEqual(total, 1.0, places=13)

    def test_binom_cdf(self):
        self.assertAlmostEqual(dist.binom_cdf(10, 10, 0.4), 1.0, places=15)
        self.assertAlmostEqual(dist.binom_cdf(-1, 10, 0.4), 0.0, places=15)

    def test_binom_ppf(self):
        self.assertEqual(dist.binom_ppf(0.5, 10, 0.5), 5)
        self.assertEqual(dist.binom_ppf(0.0, 10, 0.5), 0)

    def test_hypergeom_sums(self):
        total = sum(dist.hypergeom_pmf(k, 10, 15, 8) for k in range(0, 9))
        self.assertAlmostEqual(total, 1.0, places=13)

    def test_hypergeom_cdf_sf(self):
        for k in range(0, 9):
            self.assertAlmostEqual(
                dist.hypergeom_cdf(k, 10, 15, 8) + dist.hypergeom_sf(k + 1, 10, 15, 8),
                1.0,
                places=13,
            )

    def test_binom_test(self):
        self.assertAlmostEqual(dist.binom_test_two_sided(8, 10, 0.5), 0.109375, places=13)

    def test_clopper_pearson(self):
        lo, hi = dist.clopper_pearson(8, 10)
        self.assertAlmostEqual(lo, 0.44390453769235855, places=12)
        self.assertAlmostEqual(hi, 0.97478927367316659, places=12)

    def test_clopper_pearson_edges(self):
        self.assertEqual(dist.clopper_pearson(0, 10)[0], 0.0)
        self.assertEqual(dist.clopper_pearson(10, 10)[1], 1.0)

    def test_sign_test(self):
        self.assertAlmostEqual(dist.sign_test_pvalue(9, 1), 0.021484375, places=13)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            dist.clopper_pearson(11, 10)
        with self.assertRaises(ValueError):
            dist.binom_test_two_sided(1, 0)


if __name__ == "__main__":
    unittest.main()
