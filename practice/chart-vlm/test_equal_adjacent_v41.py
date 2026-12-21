import unittest

from equal_adjacent_v41 import contrast


class EqualGapTests(unittest.TestCase):
    def test_offset_is_not_accuracy(self):
        out = contrast(1, 2, [2, 4, 4])
        self.assertTrue(out["follows_both"] and out["shifted_bias"])
        self.assertFalse(out["all_correct"])
        self.assertEqual(out["correct_count"], 0)

    def test_constant_guess(self):
        out = contrast(1, 2, [3, 3, 3])
        self.assertTrue(out["flat"] and out["both_correct"])
        self.assertFalse(out["follows_both"])
        self.assertEqual(out["correct_count"], 2)

    def test_unknown(self):
        out = contrast(1, 2, [1, None, None])
        self.assertFalse(out["same"])
        self.assertTrue(out["missing"])

    def test_one_perturbation(self):
        out = contrast(2, 5, [2, 7, 8])
        self.assertTrue(out["different"])
        self.assertFalse(out["both_correct"])
        self.assertEqual(out["correct_count"],2)

    def test_both_perturbations(self):
        out = contrast(2, 5, [2, 7, 7])
        self.assertTrue(out["both_correct"] and out["all_correct"] and out["follows_both"])
        self.assertFalse(out["shifted_bias"])


if __name__ == "__main__":
    unittest.main()
