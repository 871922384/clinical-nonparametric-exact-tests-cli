"""Execute the base-R scripts emitted by ``--r-code`` (skipped without R)."""

import contextlib
import io as stdio
import os
import shutil
import subprocess
import tempfile
import unittest

from clinical_nonparam_cli.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
RSCRIPT = shutil.which("Rscript")


def _r_code(args):
    buf = stdio.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(args + ["--r-code"])
    assert code == 0, buf.getvalue()
    return buf.getvalue()


@unittest.skipUnless(RSCRIPT, "Rscript not available")
class TestRCodeExecution(unittest.TestCase):
    def _run(self, args):
        script = _r_code(args)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "check.R")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(script)
            proc = subprocess.run([RSCRIPT, path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr + "\n---\n" + script)

    def test_mann_whitney(self):
        self._run(["mann-whitney", "--input", os.path.join(EX, "biomarker_two_group.csv"),
                   "--group", "group", "--outcome", "biomarker_ng_ml", "--exact"])

    def test_wilcoxon(self):
        self._run(["wilcoxon-paired", "--input", os.path.join(EX, "paired_before_after.csv"),
                   "--before", "before_bp", "--after", "after_bp"])

    def test_kruskal(self):
        self._run(["kruskal", "--input", os.path.join(EX, "los_three_group.csv"),
                   "--group", "group", "--outcome", "los_days"])

    def test_friedman(self):
        self._run(["friedman", "--input", os.path.join(EX, "friedman_long.csv"),
                   "--subject", "subject", "--condition", "condition",
                   "--outcome", "score"])

    def test_fisher(self):
        self._run(["exact-categorical", "--test", "fisher", "--table", "8,2;3,9"])

    def test_trend(self):
        self._run(["exact-categorical", "--test", "trend",
                   "--input", os.path.join(EX, "dose_trend.csv"),
                   "--group", "dose_group", "--events", "events",
                   "--totals", "totals"])

    def test_cochran_q(self):
        self._run(["exact-categorical", "--test", "cochran-q",
                   "--input", os.path.join(EX, "raters_binary.csv"),
                   "--conditions", "rater_a,rater_b,rater_c,rater_d"])

    def test_binomial(self):
        self._run(["exact-categorical", "--test", "binomial",
                   "--successes", "8", "--trials", "10"])

    def test_spearman(self):
        self._run(["exact-categorical", "--test", "spearman",
                   "--input", os.path.join(EX, "correlation.csv"),
                   "--x", "biomarker_ng_ml", "--y", "symptom_score"])

    def test_kendall(self):
        self._run(["exact-categorical", "--test", "kendall",
                   "--input", os.path.join(EX, "correlation.csv"),
                   "--x", "biomarker_ng_ml", "--y", "symptom_score"])


if __name__ == "__main__":
    unittest.main()
