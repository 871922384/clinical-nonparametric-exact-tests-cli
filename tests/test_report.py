import unittest

from clinical_nonparam_cli import report


class TestFormatting(unittest.TestCase):
    def test_rnum_integers(self):
        self.assertEqual(report._rnum(1.0), "1")
        self.assertEqual(report._rnum(-3.0), "-3")

    def test_rnum_float(self):
        self.assertEqual(report._rnum(0.1), "0.1")

    def test_rnum_inf(self):
        self.assertEqual(report._rnum(float("inf")), "Inf")
        self.assertEqual(report._rnum(float("-inf")), "-Inf")

    def test_rnum_nan(self):
        self.assertEqual(report._rnum(float("nan")), "NA_real_")

    def test_rvec(self):
        self.assertEqual(report._rvec([1.0, 2.5]), "c(1, 2.5)")

    def test_rstrvec(self):
        self.assertEqual(report._rstrvec(["a", "b"]), 'c("a", "b")')

    def test_fmt_p(self):
        self.assertEqual(report._fmt_p(0.05), "0.050000")
        self.assertIn("e-05", report._fmt_p(1e-5))

    def test_fmt_float_inf(self):
        self.assertEqual(report._fmt_float(float("inf")), "Inf")
        self.assertEqual(report._fmt_float(float("nan")), "NA")


class TestRCode(unittest.TestCase):
    def test_mann_whitney(self):
        code = report.r_mann_whitney([1.0, 2.0], [3.0, 4.0], True, False,
                                     "two-sided", 0.95)
        self.assertIn("wilcox.test(x, y", code)
        self.assertIn("exact = TRUE", code)

    def test_wilcoxon(self):
        code = report.r_wilcoxon([1.0, -2.0], True, True, "two-sided", 0.95)
        self.assertIn("wilcox.test(d", code)
        self.assertIn("correct = TRUE", code)

    def test_kruskal(self):
        code = report.r_kruskal({"a": [1.0], "b": [2.0]}, "holm")
        self.assertIn("kruskal.test(value, group)", code)
        self.assertIn("p.adjust", code)

    def test_friedman(self):
        code = report.r_friedman([[1.0, 2.0], [2.0, 1.0]], ["a", "b"], "conover")
        self.assertIn("friedman.test(m)", code)

    def test_fisher(self):
        code = report.r_fisher([[1, 2], [3, 4]])
        self.assertIn("fisher.test(tbl)", code)

    def test_trend(self):
        code = report.r_trend([1, 2], [5, 5], [1.0, 2.0])
        self.assertIn("prop.trend.test", code)

    def test_cochran_q(self):
        code = report.r_cochran_q([[1, 0], [0, 1]])
        self.assertIn("pchisq(Q", code)

    def test_binomial(self):
        code = report.r_binomial(8, 10, 0.5, 0.95)
        self.assertIn("binom.test(8, 10", code)

    def test_correlation(self):
        code = report.r_correlation([1.0, 2.0], [2.0, 1.0], "spearman")
        self.assertIn('method = "spearman"', code)


class TestFormatResult(unittest.TestCase):
    def test_mann_whitney(self):
        from clinical_nonparam_cli import mann_whitney
        res = mann_whitney([1.2, 2.4, 2.9], [2.0, 3.1, 3.9], exact=True)
        text = report.format_result(res)
        self.assertIn("Wilcoxon rank-sum", text)
        self.assertIn("Hodges-Lehmann", text)

    def test_engines(self):
        text = report.format_result({
            "engine": "engines",
            "engines": [{"name": "x", "summary": "y"}],
        })
        self.assertIn("x: y", text)

    def test_notes_rendered(self):
        from clinical_nonparam_cli import mann_whitney
        res = mann_whitney([1, 2, 2], [2, 3, 3], exact=True)
        text = report.format_result(res)
        self.assertIn("note:", text)

    def test_plot_result(self):
        text = report.format_result({
            "engine": "plot-comparison", "method": "SVG group comparison",
            "svg_path": "/tmp/x.svg", "bytes": 10, "p_value": 0.5,
        })
        self.assertIn("wrote /tmp/x.svg", text)


if __name__ == "__main__":
    unittest.main()
