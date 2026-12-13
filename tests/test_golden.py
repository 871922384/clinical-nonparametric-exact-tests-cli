"""Golden-file checks for the deterministic SVG gallery."""

import contextlib
import io as stdio
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

from clinical_nonparam_cli.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
GALLERY = os.path.join(ROOT, "gallery")

EXPECTED = {
    "comparison_biomarker.svg": "Synthetic biomarker by treatment arm",
    "comparison_los.svg": "Synthetic length of stay by arm",
    "hl_ci_biomarker.svg": "Hodges-Lehmann shift: biomarker",
    "hl_ci_los_pairwise.svg": "Pairwise Hodges-Lehmann shifts: length of stay",
}


class TestGallery(unittest.TestCase):
    def test_files_exist(self):
        for name in EXPECTED:
            self.assertTrue(os.path.exists(os.path.join(GALLERY, name)), name)

    def test_xml_valid(self):
        for name in EXPECTED:
            ET.parse(os.path.join(GALLERY, name))

    def test_titles(self):
        for name, title in EXPECTED.items():
            with open(os.path.join(GALLERY, name), encoding="utf-8") as fh:
                self.assertIn(title, fh.read())

    def test_no_negative_zero(self):
        for name in EXPECTED:
            with open(os.path.join(GALLERY, name), encoding="utf-8") as fh:
                self.assertNotIn("-0.00", fh.read())

    def test_no_nan(self):
        for name in EXPECTED:
            with open(os.path.join(GALLERY, name), encoding="utf-8") as fh:
                text = fh.read()
            self.assertNotIn("nan", text.lower())
            self.assertNotIn("inf", text.lower())

    def _regenerate(self, args):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.svg")
            buf = stdio.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(args + ["--out", out])
            self.assertEqual(code, 0, buf.getvalue())
            with open(out, "rb") as fh:
                return fh.read()

    def test_reproduce_comparison_biomarker(self):
        data = self._regenerate([
            "plot-comparison",
            "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group", "--outcome", "biomarker_ng_ml",
            "--title", "Synthetic biomarker by treatment arm",
        ])
        with open(os.path.join(GALLERY, "comparison_biomarker.svg"), "rb") as fh:
            self.assertEqual(data, fh.read())

    def test_reproduce_comparison_los(self):
        data = self._regenerate([
            "plot-comparison",
            "--input", os.path.join(EX, "los_three_group.csv"),
            "--group", "group", "--outcome", "los_days",
            "--title", "Synthetic length of stay by arm",
        ])
        with open(os.path.join(GALLERY, "comparison_los.svg"), "rb") as fh:
            self.assertEqual(data, fh.read())

    def test_reproduce_hl_biomarker(self):
        data = self._regenerate([
            "plot-hl-ci",
            "--input", os.path.join(EX, "biomarker_two_group.csv"),
            "--group", "group", "--outcome", "biomarker_ng_ml",
            "--title", "Hodges-Lehmann shift: biomarker",
        ])
        with open(os.path.join(GALLERY, "hl_ci_biomarker.svg"), "rb") as fh:
            self.assertEqual(data, fh.read())

    def test_reproduce_hl_los(self):
        data = self._regenerate([
            "plot-hl-ci",
            "--input", os.path.join(EX, "los_three_group.csv"),
            "--group", "group", "--outcome", "los_days",
            "--title", "Pairwise Hodges-Lehmann shifts: length of stay",
        ])
        with open(os.path.join(GALLERY, "hl_ci_los_pairwise.svg"), "rb") as fh:
            self.assertEqual(data, fh.read())


if __name__ == "__main__":
    unittest.main()
