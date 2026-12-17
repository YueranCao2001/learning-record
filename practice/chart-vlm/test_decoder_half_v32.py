import math
import unittest

from decoder_half_v32 import VALUES, calibrate, choose, six


class DecoderTests(unittest.TestCase):
    def test_digit_one_splits_its_mass(self):
        first = list(range(10))
        second = [0.,1.]+[50.]*8
        scores = six([first,second])
        self.assertEqual(scores[:4],[4,5,6,9])
        self.assertAlmostEqual(math.exp(scores[4])+math.exp(scores[5]),math.exp(1))
        self.assertAlmostEqual(scores[5]-scores[4],1.)

    def test_only_training_records_set_the_intercept(self):
        logits = [[0.]*10,[0.]*10]
        logits[0][5] = 7.
        train = [(logits,v) for v in VALUES for _ in range(8)]
        self.assertEqual(choose(logits,[0.]*6),5)
        bias = calibrate(train)
        test = [list(row) for row in logits]
        test[0][4] = 1.
        self.assertEqual(choose(test,bias),4)
        self.assertEqual(calibrate(train),bias)
        with self.assertRaisesRegex(ValueError,"unexpected training labels"):
            calibrate(train[:-1])

    def test_invalid_scores(self):
        with self.assertRaisesRegex(ValueError,"bad logits"):
            six([[0.]*10])
        with self.assertRaisesRegex(ValueError,"bad logits"):
            six([[0.]*10,[float("nan")]*10])


if __name__=="__main__":
    unittest.main()
