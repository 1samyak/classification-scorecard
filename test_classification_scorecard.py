import unittest
from classification_scorecard import scorecard


class ScorecardTests(unittest.TestCase):
    def test_mixed(self):
        r = scorecard([1, 0, 1, 0], [1, 0, 0, 1])
        self.assertEqual([r[x] for x in ("tp", "tn", "fp", "fn")], [1] * 4)
        self.assertEqual(r["f1"], 0.5)
        self.assertEqual(r["mcc"], 0)

    def test_perfect_and_inverse(self):
        self.assertEqual(scorecard([1, 0], [1, 0])["mcc"], 1)
        self.assertEqual(scorecard([1, 0], [0, 1])["mcc"], -1)

    def test_absent_positive_predictions(self):
        r = scorecard([1, 0], [0, 0])
        self.assertIsNone(r["precision"])
        self.assertEqual(r["f1"], 0)

    def test_one_class(self):
        self.assertIsNone(scorecard([0, 0], [0, 0])["balanced_accuracy"])

    def test_bad_labels_and_lengths(self):
        for a, b in [([], []), ([0], [0, 1]), ([2], [1]), ([0.0], [1])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                scorecard(a, b)


if __name__ == "__main__":
    unittest.main()
