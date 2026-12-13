import unittest

from clinical_nonparam_cli import adjust


class TestAdjust(unittest.TestCase):
    P = [0.01, 0.04, 0.03, 0.005]

    def test_bonferroni(self):
        out = adjust.bonferroni(self.P)
        expected = [0.04, 0.16, 0.12, 0.02]
        for a, b in zip(out, expected):
            self.assertAlmostEqual(a, b, places=14)

    def test_holm(self):
        out = adjust.holm(self.P)
        expected = [0.03, 0.06, 0.06, 0.02]
        for a, b in zip(out, expected):
            self.assertAlmostEqual(a, b, places=14)

    def test_bh(self):
        out = adjust.bh(self.P)
        expected = [0.02, 0.04, 0.04, 0.02]
        for a, b in zip(out, expected):
            self.assertAlmostEqual(a, b, places=14)

    def test_none(self):
        self.assertEqual(adjust.adjust(self.P, "none"), self.P)

    def test_dispatch(self):
        self.assertEqual(adjust.adjust(self.P, "holm"), adjust.holm(self.P))
        self.assertEqual(adjust.adjust(self.P, "fdr"), adjust.bh(self.P))

    def test_monotone_order(self):
        out = adjust.holm(self.P)
        order = sorted(range(4), key=lambda i: self.P[i])
        values = [out[i] for i in order]
        self.assertEqual(values, sorted(values))

    def test_capped_at_one(self):
        out = adjust.bonferroni([0.5, 0.9])
        self.assertEqual(out, [1.0, 1.0])

    def test_single(self):
        self.assertAlmostEqual(adjust.holm([0.03])[0], 0.03, places=15)

    def test_empty(self):
        self.assertEqual(adjust.holm([]), [])

    def test_invalid_p(self):
        with self.assertRaises(ValueError):
            adjust.holm([1.2])

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            adjust.adjust([0.1], "magic")


if __name__ == "__main__":
    unittest.main()
