"""Compliance checks: synthetic data, licensing, and claim hygiene."""

import csv
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")


class TestSyntheticData(unittest.TestCase):
    def test_every_example_id_is_synthetic(self):
        for name in sorted(os.listdir(EX)):
            if not name.endswith(".csv"):
                continue
            with open(os.path.join(EX, name), newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                id_cols = [c for c in reader.fieldnames if c and c.upper() in ("SYN_ID", "ID")]
                if not id_cols:
                    continue
                for row in reader:
                    value = row[id_cols[0]]
                    self.assertTrue(value.startswith("SYN-"),
                                    f"{name}: non-synthetic id {value!r}")

    def test_no_phi_like_columns(self):
        forbidden = {"name", "mrn", "ssn", "dob", "address", "phone", "email", "patient_name"}
        for name in sorted(os.listdir(EX)):
            if not name.endswith(".csv"):
                continue
            with open(os.path.join(EX, name), newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                header = next(reader)
            lowered = {h.strip().lower() for h in header}
            self.assertFalse(lowered & forbidden, f"{name} has PHI-like columns: {lowered & forbidden}")

    def test_no_phi_patterns(self):
        patterns = [r"\b\d{3}-\d{2}-\d{4}\b", r"\b\d{3}-\d{3}-\d{4}\b", r"[\w.+-]+@[\w-]+\.[\w.]+"]
        for name in sorted(os.listdir(EX)):
            if not name.endswith(".csv"):
                continue
            with open(os.path.join(EX, name), encoding="utf-8") as fh:
                text = fh.read()
            for pat in patterns:
                self.assertIsNone(re.search(pat, text), f"{name} matches {pat}")

    def test_values_are_simple(self):
        # Every cell should be a SYN id, a short label, or a number.
        for name in sorted(os.listdir(EX)):
            if not name.endswith(".csv"):
                continue
            with open(os.path.join(EX, name), newline="", encoding="utf-8") as fh:
                for row in csv.reader(fh):
                    for cell in row:
                        self.assertLessEqual(len(cell), 40)
                        self.assertNotIn(";", cell)


class TestLicensing(unittest.TestCase):
    def test_license_is_mit(self):
        with open(os.path.join(ROOT, "LICENSE"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("MIT License", text)
        self.assertIn("Permission is hereby granted", text)

    def test_pyproject_version(self):
        with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn('version = "1.0.0"', text)
        self.assertIn('build-backend = "setuptools.build_meta"', text)
        self.assertIn('clinical-nonparam = "clinical_nonparam_cli.cli:main"', text)

    def test_citation(self):
        with open(os.path.join(ROOT, "CITATION.cff"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("version: 1.0.0", text)
        self.assertIn("license: MIT", text)


class TestDocumentation(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
            self.readme = fh.read()

    def test_required_links(self):
        for url in (
            "https://jikeyan.cn/en/tools/",
            "https://global.jikeyan.cn/en/mesh/",
            "https://jikeyan.cn/download/",
        ):
            self.assertIn(url, self.readme)

    def test_related_repos(self):
        for repo in (
            "jikeyan-research-mcp",
            "clinical-table1-baseline-cli",
            "clinical-multiple-testing-fdr-cli",
        ):
            self.assertIn(repo, self.readme)

    def test_no_diagnosis_advice(self):
        lowered = self.readme.lower()
        self.assertIn("no clinical diagnosis", lowered)

    def test_no_impact_factor_claims(self):
        lowered = self.readme.lower()
        stripped = lowered.replace(
            "no clarivate jcr / impact factor / cas quartile claims", ""
        )
        self.assertNotIn("impact factor", stripped)
        self.assertNotIn("jcr", stripped.replace("jcr /", ""))

    def test_zero_dependency_statement(self):
        self.assertIn("no third-party runtime", self.readme.lower())


if __name__ == "__main__":
    unittest.main()
