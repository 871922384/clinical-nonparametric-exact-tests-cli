"""Replay the R 4.6.1 reference values through the Python engines.

The reference JSON is produced by ``examples/r_cross_check.R``.  If it is not
present (for example a source checkout without R), the tests are skipped.
"""

import json
import math
import os
import unittest

from clinical_nonparam_cli import categorical, io, kruskal, mannwhitney, wilcoxon
from clinical_nonparam_cli.friedman import friedman

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_PATH = os.path.join(ROOT, "tests", "r_reference_nonparam.json")
EX = os.path.join(ROOT, "examples")


def _delta(a, b):
    return abs(float(a) - float(b))


@unittest.skipUnless(os.path.exists(REF_PATH), "R reference JSON not generated")
class TestRCrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(REF_PATH, encoding="utf-8") as fh:
            cls.ref = json.load(fh)

        mw = io.read_table(os.path.join(EX, "biomarker_two_group.csv"))
        groups = io.grouped_numeric(mw, "group", "biomarker_ng_ml")
        cls.x = groups["control"]
        cls.y = groups["treatment"]

        paired = io.read_table(os.path.join(EX, "paired_before_after.csv"))
        before, after = io.paired_numeric(paired, "before_bp", "after_bp")
        cls.diffs = [b - a for b, a in zip(before, after)]

        los = io.read_table(os.path.join(EX, "los_three_group.csv"))
        g = io.grouped_numeric(los, "group", "los_days")
        cls.kruskal_groups = {k: g[k] for k in sorted(g)}

        fr = io.read_table(os.path.join(EX, "friedman_long.csv"))
        rows = fr.complete_rows(["subject", "condition", "score"])
        subjects = []
        conditions = []
        index = {}
        for r in rows:
            if r[0] not in subjects:
                subjects.append(r[0])
            if r[1] not in conditions:
                conditions.append(r[1])
            index[(r[0], r[1])] = float(r[2])
        cls.friedman_matrix = [[index[(s, c)] for c in conditions] for s in subjects]
        cls.friedman_conditions = conditions

        cat = io.read_table(os.path.join(EX, "contingency_2x2.csv"))
        cls.fisher_table = io.contingency_from_rows(cat, "arm", "response")[0]

        dose = io.read_table(os.path.join(EX, "dose_trend.csv"))
        rows = dose.complete_rows(["dose_group", "events", "totals"])
        cls.events = [int(float(r[1])) for r in rows]
        cls.totals = [int(float(r[2])) for r in rows]

        cor = io.read_table(os.path.join(EX, "correlation.csv"))
        cls.cor_x, cls.cor_y = io.paired_numeric(cor, "biomarker_ng_ml", "symptom_score")

    def test_r_version(self):
        self.assertIn("4.6.1", self.ref["r_version"])

    def test_mann_whitney_exact(self):
        res = mannwhitney.mann_whitney(self.x, self.y, exact=True)
        ref = self.ref["mann_whitney"]["exact"]
        self.assertLess(_delta(res["u_statistic"], ref["statistic"]), 1e-10)
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)
        self.assertLess(_delta(res["estimate"], ref["estimate"]), 1e-10)
        for a, b in zip(res["conf_int"], ref["conf_int"]):
            self.assertLess(_delta(a, b), 1e-10)

    def test_mann_whitney_asym_correct(self):
        res = mannwhitney.mann_whitney(self.x, self.y, exact=False, correct=True)
        ref = self.ref["mann_whitney"]["asym_correct"]
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)
        for a, b in zip(res["conf_int"], ref["conf_int"]):
            self.assertLess(_delta(a, b), 1e-3)

    def test_mann_whitney_asym_nocorrect(self):
        res = mannwhitney.mann_whitney(self.x, self.y, exact=False, correct=False)
        ref = self.ref["mann_whitney"]["asym_nocorrect"]
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)

    def test_wilcoxon_exact(self):
        res = wilcoxon.wilcoxon_signed_rank(self.diffs, exact=True)
        ref = self.ref["wilcoxon"]["exact"]
        self.assertLess(_delta(res["v_statistic"], ref["statistic"]), 1e-10)
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)
        self.assertLess(_delta(res["estimate"], ref["estimate"]), 1e-10)
        for a, b in zip(res["conf_int"], ref["conf_int"]):
            self.assertLess(_delta(a, b), 1e-10)

    def test_wilcoxon_asym(self):
        res = wilcoxon.wilcoxon_signed_rank(self.diffs, exact=False, correct=True)
        ref = self.ref["wilcoxon"]["asym_correct"]
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)

    def test_kruskal(self):
        res = kruskal.kruskal_wallis(self.kruskal_groups)
        ref = self.ref["kruskal"]
        self.assertLess(_delta(res["statistic"], ref["statistic"]), 1e-10)
        self.assertEqual(res["df"], int(ref["df"]))
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)

    def test_friedman(self):
        res = friedman(self.friedman_matrix, condition_names=self.friedman_conditions)
        ref = self.ref["friedman"]
        self.assertLess(_delta(res["statistic"], ref["statistic"]), 1e-10)
        self.assertEqual(res["df"], int(ref["df"]))
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)

    def test_fisher(self):
        res = categorical.fisher_2x2(self.fisher_table)
        ref = self.ref["fisher"]
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)
        self.assertLess(_delta(res["conditional_mle_odds_ratio"],
                               ref["conditional_mle_hp"]), 1e-10)

    def test_fisher_ci(self):
        res = categorical.fisher_2x2(self.fisher_table)
        ref = self.ref["fisher"]["conf_int"]
        for a, b in zip(res["conf_int"], ref):
            self.assertLess(abs(a - b), 0.01 * max(1.0, abs(b)))

    def test_trend(self):
        res = categorical.cochran_armitage(self.events, self.totals)
        ref = self.ref["trend"]
        self.assertLess(_delta(res["statistic"], ref["statistic"]), 1e-10)
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)

    def test_spearman_estimate(self):
        res = categorical.spearman(self.cor_x, self.cor_y)
        ref = self.ref["spearman"]
        self.assertLess(_delta(res["estimate"], ref["rho"]), 1e-10)
        self.assertLess(_delta(res["statistic"], ref["S"]), 1e-10)

    def test_spearman_pvalue(self):
        # R's AS 89 is approximate (~5e-5 here); our value is the exact
        # permutation probability (validated by brute force in test_exactdist).
        res = categorical.spearman(self.cor_x, self.cor_y)
        self.assertLess(_delta(res["p_value"], self.ref["spearman"]["p_value"]), 1e-4)

    def test_kendall(self):
        res = categorical.kendall(self.cor_x, self.cor_y)
        ref = self.ref["kendall"]
        self.assertLess(_delta(res["estimate"], ref["tau"]), 1e-10)
        self.assertLess(_delta(res["statistic"], ref["T"]), 1e-10)
        self.assertLess(_delta(res["p_value"], ref["p_value"]), 1e-10)

    def test_reference_inputs_match(self):
        ref = self.ref["inputs"]
        self.assertEqual(len(ref["mw_x"]), len(self.x))
        for a, b in zip(ref["mw_x"], self.x):
            self.assertAlmostEqual(a, b, places=12)


if __name__ == "__main__":
    unittest.main()
