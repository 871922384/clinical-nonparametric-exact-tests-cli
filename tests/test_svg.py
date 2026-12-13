import re
import unittest
import xml.etree.ElementTree as ET

from clinical_nonparam_cli import svg

GROUPS = {
    "control": [1.2, 1.9, 2.4, 2.8, 3.1, 3.6],
    "treatment": [2.6, 3.3, 3.9, 4.4, 5.0, 5.6],
}


class TestQuantile(unittest.TestCase):
    def test_type7(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(svg.quantile(values, 0.5), 3.0, places=14)
        self.assertAlmostEqual(svg.quantile(values, 0.25), 2.0, places=14)
        self.assertAlmostEqual(svg.quantile(values, 0.75), 4.0, places=14)

    def test_interpolation(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(svg.quantile(values, 0.5), 2.5, places=14)

    def test_single(self):
        self.assertEqual(svg.quantile([7.0], 0.3), 7.0)

    def test_empty(self):
        with self.assertRaises(ValueError):
            svg.quantile([], 0.5)


class TestComparisonSvg(unittest.TestCase):
    def setUp(self):
        self.text = svg.comparison_svg(
            GROUPS, "Synthetic title", [("p-value", "0.045"), ("Cliff's delta", "-0.49")]
        )

    def test_xml_valid(self):
        root = ET.fromstring(self.text)
        self.assertTrue(root.tag.endswith("svg"))

    def test_has_namespace(self):
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', self.text)

    def test_deterministic(self):
        again = svg.comparison_svg(
            GROUPS, "Synthetic title", [("p-value", "0.045"), ("Cliff's delta", "-0.49")]
        )
        self.assertEqual(self.text, again)

    def test_two_decimal_coordinates(self):
        coords = re.findall(r'(?:x|y|cx|cy|x1|y1|x2|y2)="(-?\d+\.\d+)"', self.text)
        self.assertTrue(coords)
        for c in coords:
            self.assertEqual(len(c.split(".")[1]), 2, c)

    def test_group_labels(self):
        self.assertIn(">control<", self.text)
        self.assertIn(">treatment<", self.text)

    def test_stat_lines(self):
        self.assertIn("0.045", self.text)
        self.assertIn("-0.49", self.text)

    def test_escaped_title(self):
        text = svg.comparison_svg(GROUPS, "A & B <test>", [("p", "1")])
        ET.fromstring(text)
        self.assertIn("A &amp; B &lt;test&gt;", text)

    def test_empty_groups(self):
        with self.assertRaises(ValueError):
            svg.comparison_svg({}, "x", [])

    def test_single_group(self):
        text = svg.comparison_svg({"a": [1.0, 2.0, 3.0]}, "x", [("p", "1")])
        ET.fromstring(text)

    def test_constant_values(self):
        text = svg.comparison_svg({"a": [1.0, 1.0, 1.0]}, "x", [("p", "1")])
        ET.fromstring(text)


class TestForestSvg(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            {"label": "A - B", "estimate": -2.0, "lower": -3.8, "upper": -0.2},
            {"label": "A - C", "estimate": 0.5, "lower": -0.1, "upper": 1.2},
        ]
        self.text = svg.hl_ci_svg(self.pairs, "HL shifts")

    def test_xml_valid(self):
        ET.fromstring(self.text)

    def test_deterministic(self):
        again = svg.hl_ci_svg(self.pairs, "HL shifts")
        self.assertEqual(self.text, again)

    def test_zero_line(self):
        self.assertIn('stroke-dasharray="5,4"', self.text)

    def test_labels(self):
        self.assertIn("A - B", self.text)
        self.assertIn("A - C", self.text)

    def test_two_decimals(self):
        coords = re.findall(r'(?:x|y|cx|cy|x1|y1|x2|y2)="(-?\d+\.\d+)"', self.text)
        for c in coords:
            self.assertEqual(len(c.split(".")[1]), 2, c)

    def test_infinite_bounds(self):
        pairs = [{"label": "A - B", "estimate": 1.0, "lower": float("-inf"),
                  "upper": float("inf")}]
        text = svg.hl_ci_svg(pairs, "infinite")
        ET.fromstring(text)
        self.assertIn("\u2190", text)
        self.assertIn("\u2192", text)

    def test_empty(self):
        with self.assertRaises(ValueError):
            svg.hl_ci_svg([], "x")

    def test_negative_zero_normalised(self):
        text = svg.hl_ci_svg([{"label": "A", "estimate": 0.0, "lower": -0.0,
                               "upper": 0.0}], "zero")
        self.assertNotIn("-0.00", text)


if __name__ == "__main__":
    unittest.main()
