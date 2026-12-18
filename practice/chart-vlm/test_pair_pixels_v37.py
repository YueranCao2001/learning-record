"""No model access. Check layout, exact-axis inversion and matched scoring."""
import unittest

from pair_pixels_v37 import position
from score_pixels_v37 import compare


class PairTests(unittest.TestCase):
    def test_ticks_match(self):
        for tick in range(0,401,20):
            self.assertEqual(position(tick,"fine"), position(tick,"coarse"))
        self.assertEqual(position(0,"fine"),680)
        self.assertEqual(position(400,"fine"),120)

    def test_integer_uniqueness(self):
        coarse = [position(i,"coarse") for i in range(401)]
        fine = [position(i,"fine") for i in range(401)]
        self.assertEqual(len(set(coarse)),281)
        self.assertEqual(len(set(fine)),401)
        self.assertEqual(max(abs(l-r) for l,r in zip(coarse,fine)),1)

    def test_bad_arm(self):
        with self.assertRaisesRegex(ValueError,"pixel input"):
            position(17,"unknown")

    def test_swapped_answers_are_counted(self):
        cases, scores = {}, {}
        for i in range(48):
            for j,arm in enumerate(("coarse","fine")):
                k = str(i)+"-"+arm
                cases[k] = dict(arm=arm,original=str(i),task="read" if i<24 else "difference")
                scores[k] = dict(formatted=dict(status="correct" if i==j else "wrong_numeric",
                                                 observed=10 if i==j else 11))
        result = compare(cases,scores)
        self.assertEqual(result["read"]["gained"],["1"])
        self.assertEqual(result["read"]["lost"],["0"])
        self.assertEqual(result["difference"]["changed"],[])

    def test_missing_stratum(self):
        with self.assertRaisesRegex(ValueError,"missing stratum"):
            compare({},{})


if __name__ == "__main__":
    unittest.main()
