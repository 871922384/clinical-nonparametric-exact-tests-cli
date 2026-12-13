import contextlib
import io as stdio
import json
import os
import tempfile
import unittest

from clinical_nonparam_cli.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")


def run(args):
    buf = stdio.StringIO()
    err = stdio.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        code = main(args)
    return code, buf.getvalue()


class TestGlobal(unittest.TestCase):
    def test_version(self):
        with self.assertRaises(SystemExit) as ctx:
            with contextlib.redirect_stdout(stdio.StringIO()):
                main(["--version"])
        self.assertEqual(ctx.exception.code, 0)

    def test_engines_json(self):
        code, out = run(["engines"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["version"], "1.0.0")
        names = {e["name"] for e in data["engines"]}
        self.assertEqual(names, {
            "mann-whitney", "wilcoxon-paired", "kruskal", "friedman",
            "exact-categorical", "plot-comparison", "plot-hl-ci",
        })

    def test_missing_command(self):
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(stdio.StringIO()):
                main([])


class TestMannWhitneyCli(unittest.TestCase):
    def test_json(self):
        code, out = run([
            "mann-whitney", "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group", "--outcome", "biomarker_ng_ml", "--exact", "--json",
        ])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["engine"], "mann-whitney")
        self.assertAlmostEqual(data["p_value"], 0.0449019952990878, places=12)
        self.assertEqual(data["group_x"], "control")

    def test_text(self):
        code, out = run([
            "mann-whitney", "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group", "--outcome", "biomarker_ng_ml",
        ])
        self.assertEqual(code, 0)
        self.assertIn("Wilcoxon rank-sum", out)
        self.assertIn("Hodges-Lehmann", out)

    def test_r_code(self):
        code, out = run([
            "mann-whitney", "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group", "--outcome", "biomarker_ng_ml", "--r-code",
        ])
        self.assertEqual(code, 0)
        self.assertIn("wilcox.test(", out)
        self.assertIn("conf.int = TRUE", out)

    def test_x_y_mode(self):
        path = os.path.join(EX, "correlation.csv")
        code, out = run([
            "mann-whitney", "--input", path, "--x", "biomarker_ng_ml",
            "--y", "symptom_score", "--json",
        ])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["n1"], 12)

    def test_missing_columns(self):
        code, out = run([
            "mann-whitney", "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group",
        ])
        self.assertEqual(code, 2)

    def test_three_groups_rejected(self):
        code, out = run([
            "mann-whitney", "--input", os.path.join(EX, "los_three_group.csv"),
            "--group", "group", "--outcome", "los_days",
        ])
        self.assertEqual(code, 2)

    def test_no_correct_flag(self):
        code, out = run([
            "mann-whitney", "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group", "--outcome", "biomarker_ng_ml",
            "--no-exact", "--correct", "--json",
        ])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["continuity_correction"])


class TestWilcoxonCli(unittest.TestCase):
    def test_paired(self):
        code, out = run([
            "wilcoxon-paired", "--input", os.path.join(EX, "paired_before_after.csv"),
            "--before", "before_bp", "--after", "after_bp", "--json",
        ])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["n_pairs"], 15)
        self.assertAlmostEqual(data["p_value"], 6.103515625e-05, places=14)

    def test_difference_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.csv")
            with open(path, "w") as fh:
                fh.write("d\n1\n2\n3\n4\n")
            code, out = run(["wilcoxon-paired", "--input", path,
                             "--difference", "d", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["n_pairs"], 4)

    def test_missing_mode(self):
        code, out = run(["wilcoxon-paired", "--input",
                         os.path.join(EX, "paired_before_after.csv")])
        self.assertEqual(code, 2)


class TestKruskalCli(unittest.TestCase):
    def test_json(self):
        code, out = run([
            "kruskal", "--input", os.path.join(EX, "los_three_group.csv"),
            "--group", "group", "--outcome", "los_days", "--json",
        ])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["statistic"], 8.00656485069525, places=12)
        self.assertEqual(len(data["posthoc"]), 3)

    def test_no_posthoc(self):
        code, out = run([
            "kruskal", "--input", os.path.join(EX, "los_three_group.csv"),
            "--group", "group", "--outcome", "los_days", "--posthoc", "none",
            "--json",
        ])
        self.assertEqual(code, 0)
        self.assertNotIn("posthoc", json.loads(out))


class TestFriedmanCli(unittest.TestCase):
    def test_long(self):
        code, out = run([
            "friedman", "--input", os.path.join(EX, "friedman_long.csv"),
            "--subject", "subject", "--condition", "condition",
            "--outcome", "score", "--json",
        ])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["statistic"], 14.755102040816327, places=12)
        self.assertEqual(data["conditions"], ["baseline", "week4", "week8", "week12"])

    def test_wide(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "wide.csv")
            with open(path, "w") as fh:
                fh.write("subject,a,b,c\nS1,1,2,3\nS2,2,3,1\nS3,3,1,2\n")
            code, out = run(["friedman", "--input", path, "--wide",
                             "--subject", "subject", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["k"], 3)
        self.assertEqual(data["n_blocks"], 3)

    def test_wide_explicit_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "wide.csv")
            with open(path, "w") as fh:
                fh.write("subject,a,b,c\nS1,1,2,3\nS2,2,3,1\nS3,3,1,2\n")
            code, out = run(["friedman", "--input", path, "--wide",
                             "--conditions", "a,b", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["k"], 2)

    def test_missing_long_args(self):
        code, out = run(["friedman", "--input",
                         os.path.join(EX, "friedman_long.csv")])
        self.assertEqual(code, 2)


class TestExactCategoricalCli(unittest.TestCase):
    def test_fisher(self):
        code, out = run(["exact-categorical", "--test", "fisher",
                         "--table", "8,2;3,9", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["p_value"], 0.029973122852379779, places=12)

    def test_fisher_from_input(self):
        code, out = run(["exact-categorical", "--test", "fisher",
                         "--input", os.path.join(EX, "contingency_2x2.csv"),
                         "--row", "arm", "--col", "response", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["table"], [[2, 8], [9, 3]])

    def test_freeman_halton(self):
        code, out = run(["exact-categorical", "--test", "freeman-halton",
                         "--input", os.path.join(EX, "contingency_rxc.csv"),
                         "--row", "severity", "--col", "response_class", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertFalse(data["simulated"])
        self.assertAlmostEqual(data["p_value"], 0.071211007326230896, places=12)

    def test_trend(self):
        code, out = run(["exact-categorical", "--test", "trend",
                         "--input", os.path.join(EX, "dose_trend.csv"),
                         "--group", "dose_group", "--events", "events",
                         "--totals", "totals", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["statistic"], 9.6, places=12)

    def test_trend_lists(self):
        code, out = run(["exact-categorical", "--test", "trend",
                         "--events", "3,6,9,12", "--totals", "20,20,20,20",
                         "--json"])
        self.assertEqual(code, 0)
        self.assertAlmostEqual(json.loads(out)["statistic"], 9.6, places=12)

    def test_cochran_q_table(self):
        code, out = run(["exact-categorical", "--test", "cochran-q",
                         "--table", "1,0,1;0,0,1;1,1,1", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["n_blocks"], 3)

    def test_cochran_q_wide(self):
        code, out = run(["exact-categorical", "--test", "cochran-q",
                         "--input", os.path.join(EX, "raters_binary.csv"),
                         "--conditions", "rater_a,rater_b,rater_c,rater_d",
                         "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["k"], 4)

    def test_binomial(self):
        code, out = run(["exact-categorical", "--test", "binomial",
                         "--successes", "8", "--trials", "10", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["p_value"], 0.109375, places=13)

    def test_spearman(self):
        code, out = run(["exact-categorical", "--test", "spearman",
                         "--input", os.path.join(EX, "correlation.csv"),
                         "--x", "biomarker_ng_ml", "--y", "symptom_score",
                         "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertAlmostEqual(data["estimate"], 0.5384615384615384, places=13)

    def test_kendall(self):
        code, out = run(["exact-categorical", "--test", "kendall",
                         "--input", os.path.join(EX, "correlation.csv"),
                         "--x", "biomarker_ng_ml", "--y", "symptom_score",
                         "--json"])
        self.assertEqual(code, 0)
        self.assertAlmostEqual(json.loads(out)["estimate"],
                               0.36363636363636365, places=13)

    def test_fisher_missing_input(self):
        code, out = run(["exact-categorical", "--test", "fisher"])
        self.assertEqual(code, 2)

    def test_binomial_missing(self):
        code, out = run(["exact-categorical", "--test", "binomial"])
        self.assertEqual(code, 2)


class TestPlotCli(unittest.TestCase):
    def test_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "c.svg")
            code, out = run([
                "plot-comparison", "--input", os.path.join(EX, "biomarker_two_group.csv"),
                "--group", "group", "--outcome", "biomarker_ng_ml",
                "--out", out_path, "--json",
            ])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertTrue(os.path.exists(out_path))
            self.assertEqual(data["svg_path"], out_path)
            with open(out_path) as fh:
                self.assertIn("<svg", fh.read())

    def test_hl_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "h.svg")
            code, out = run([
                "plot-hl-ci", "--input", os.path.join(EX, "los_three_group.csv"),
                "--group", "group", "--outcome", "los_days",
                "--out", out_path, "--json",
            ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["intervals"], 3)

    def test_comparison_three_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "c.svg")
            code, out = run([
                "plot-comparison", "--input", os.path.join(EX, "los_three_group.csv"),
                "--group", "group", "--outcome", "los_days", "--out", out_path,
            ])
            self.assertEqual(code, 0)
            self.assertIn("wrote", out)


if __name__ == "__main__":
    unittest.main()
