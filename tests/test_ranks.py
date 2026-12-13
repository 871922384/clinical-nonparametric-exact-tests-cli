import unittest

from clinical_nonparam_cli.ranks import (
    has_ties,
    rankdata,
    signed_rank_sum,
    tie_groups,
    tie_sum,
)


class TestRankdata(unittest.TestCase):
    def test_no_ties(self):
        self.assertEqual(rankdata([30, 10, 20]), [3.0, 1.0, 2.0])

    def test_average_ties(self):
        self.assertEqual(rankdata([1, 2, 2, 3]), [1.0, 2.5, 2.5, 4.0])

    def test_all_tied(self):
        self.assertEqual(rankdata([5, 5, 5]), [2.0, 2.0, 2.0])

    def test_negative_values(self):
        self.assertEqual(rankdata([-1, -3, -2]), [3.0, 1.0, 2.0])

    def test_single(self):
        self.assertEqual(rankdata([42]), [1.0])

    def test_float_ties(self):
        self.assertEqual(rankdata([0.1, 0.1, 0.2]), [1.5, 1.5, 3.0])


class TestTieHelpers(unittest.TestCase):
    def test_tie_groups(self):
        self.assertEqual(sorted(tie_groups([1, 1, 2, 3, 3, 3])), [2, 3])

    def test_tie_sum(self):
        # (2^3-2) + (3^3-3) = 6 + 24 = 30
        self.assertEqual(tie_sum([1, 1, 2, 3, 3, 3]), 30)

    def test_no_ties(self):
        self.assertEqual(tie_sum([1, 2, 3]), 0)
        self.assertFalse(has_ties([1, 2, 3]))
        self.assertTrue(has_ties([1, 1]))

    def test_signed_rank_sum(self):
        v, n, nonzero, ranks = signed_rank_sum([1.0, -2.0, 0.0, 3.0])
        self.assertEqual(n, 3)
        self.assertEqual(len(nonzero), 3)
        # ranks of |1|,|2|,|3| = 1,2,3; positives 1 and 3 -> V = 4
        self.assertEqual(v, 4.0)
        self.assertEqual(ranks, [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
