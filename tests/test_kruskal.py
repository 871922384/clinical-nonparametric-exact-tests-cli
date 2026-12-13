import unittest

from clinical_nonparam_cli.kruskal import dunn_test, kruskal_wallis
from clinical_nonparam_cli.mannwhitney import mann_whitney

G = {
    "A": [3, 5, 5, 6, 7, 8],
    "B": [1, 2, 3, 4, 4, 9],
    "C": [2, 4, 6, 8, 10, 12],
}


class TestKruskalWallis(unittest.TestCase):
    def setUp(self):
        self.res = kruskal_wallis(G)

    def test_statistic(self):
        self.assertAlmostEqual(self.res["statistic"], 3.3852430555555584, places=14)

    def test_df(self):
        self.assertEqual(self.res["df"], 2)

    def test_p_value(self):
        self.assertAlmostEqual(self.res["p_value"], 0.18403643442832107, places=14)

    def test_sizes(self):
        self.assertEqual(self.res["n"], 18)
        self.assertEqual(self.res["k"], 3)
        self.assertEqual(self.res["group_sizes"], [6, 6, 6])

    def test_mean_ranks(self):
        self.assertAlmostEqual(self.res["group_mean_ranks"][0], 62.5 / 6, places=13)
        self.assertAlmostEqual(self.res["group_mean_ranks"][1], 38.0 / 6, places=13)
        self.assertAlmostEqual(self.res["group_mean_ranks"][2], 70.5 / 6, places=13)

    def test_medians(self):
        self.assertEqual(self.res["group_medians"], [5.5, 3.5, 7.0])

    def test_effect_sizes(self):
        eff = self.res["effect_sizes"]
        self.assertAlmostEqual(eff["epsilon_squared"], 0.1991319444444446, places=13)
        self.assertAlmostEqual(eff["eta_h_squared"], 0.09234953703703723, places=13)

    def test_ties_flag(self):
        self.assertTrue(self.res["ties"])

    def test_posthoc_pairs(self):
        self.assertEqual(len(self.res["posthoc"]), 3)
        pairs = {(p["group_a"], p["group_b"]) for p in self.res["posthoc"]}
        self.assertEqual(pairs, {("A", "B"), ("A", "C"), ("B", "C")})

    def test_posthoc_adjusted_ge_raw(self):
        for p in self.res["posthoc"]:
            self.assertGreaterEqual(p["p_adjusted"], p["p_value"] - 1e-15)

    def test_posthoc_known_z(self):
        ab = next(p for p in self.res["posthoc"] if p["group_a"] == "A" and p["group_b"] == "B")
        self.assertAlmostEqual(ab["z_statistic"], 1.3310038243955407, places=13)

    def test_no_posthoc(self):
        res = kruskal_wallis(G, posthoc=None)
        self.assertNotIn("posthoc", res)

    def test_two_groups_match_mannwhitney(self):
        x = [1.0, 2.0, 3.0]
        y = [4.0, 5.0, 6.0]
        kw = kruskal_wallis({"x": x, "y": y})
        mw = mann_whitney(x, y, exact=False, correct=False)
        self.assertAlmostEqual(kw["statistic"], mw["z_statistic"] ** 2, places=12)

    def test_two_groups_ties_match(self):
        x = [1, 2, 2, 3]
        y = [3, 4, 4, 5]
        kw = kruskal_wallis({"x": x, "y": y})
        mw = mann_whitney(x, y, exact=False, correct=False)
        self.assertAlmostEqual(kw["statistic"], mw["z_statistic"] ** 2, places=12)

    def test_two_groups(self):
        res = kruskal_wallis({"a": [1, 2, 3], "b": [4, 5, 6]})
        self.assertEqual(res["df"], 1)
        self.assertEqual(len(res["posthoc"]), 1)

    def test_error_single_group(self):
        with self.assertRaises(ValueError):
            kruskal_wallis({"a": [1, 2, 3]})

    def test_error_empty_group(self):
        with self.assertRaises(ValueError):
            kruskal_wallis({"a": [1, 2], "b": []})

    def test_no_ties(self):
        res = kruskal_wallis({"a": [1, 2, 3], "b": [4, 5, 6]})
        self.assertFalse(res["ties"])

    def test_all_tied(self):
        res = kruskal_wallis({"a": [5, 5, 5], "b": [5, 5, 5]})
        self.assertAlmostEqual(res["statistic"], 0.0, places=14)
        self.assertAlmostEqual(res["p_value"], 1.0, places=14)


class TestDunn(unittest.TestCase):
    def test_symmetric_z(self):
        pairs = dunn_test(["a", "b", "c"], [5, 5, 5], [6.0, 9.0, 15.0], 15, 0)
        self.assertEqual(len(pairs), 3)
        ab = next(p for p in pairs if p["group_a"] == "a" and p["group_b"] == "b")
        self.assertLess(ab["z_statistic"], 0)

    def test_adjustment_methods(self):
        for method in ("holm", "bonferroni", "bh"):
            res = kruskal_wallis(G, posthoc=method)
            for p in res["posthoc"]:
                self.assertGreaterEqual(p["p_adjusted"], 0.0)
                self.assertLessEqual(p["p_adjusted"], 1.0)

    def test_one_sided_alternative(self):
        res = kruskal_wallis(G, alternative="greater")
        for p in res["posthoc"]:
            self.assertGreaterEqual(p["p_value"], 0.0)
            self.assertLessEqual(p["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
