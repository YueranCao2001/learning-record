"""A correct direct answer and a difference of correct reads are separate facts."""
import unittest

from review_digit_v27 import ARMS, summarize


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.panel = {str(i):dict(task="difference",value_labels=False,operands=[55,45],
                      expected=10,pair_kind="value_change",color="blue") for i in range(8)}
        self.rows = {m:{} for m in ARMS}
        for m in ARMS:
            for i in self.panel:
                for suffix,answer in (("",10),("-high",55),("-low",45)):
                    self.rows[m][i+suffix] = dict(formatted=dict(unit_correct=True,observed=answer,
                                                               status="correct"))

    def test_probe_disagreement_does_not_rewrite_direct_answer(self):
        self.rows["digit"]["2-high"]["formatted"].update(observed=56,status="wrong_numeric")
        out = summarize(self.panel,self.rows)
        q = out["cases"]["2"]["answers"]["digit"]
        self.assertEqual(q["subtraction"],11)
        self.assertTrue(q["correct"])
        self.assertFalse(q["self_consistent"])
        self.assertFalse(q["both_correct"])

    def test_direct_regression(self):
        self.rows["digit"]["3"]["formatted"].update(observed=9,status="wrong_numeric")
        out = summarize(self.panel,self.rows)
        self.assertEqual(out["changes"]["parent_to_digit"]["lost_ids"],["3"])
        self.assertEqual(out["correct"]["digit"],7)

    def test_reject_wrong_probe_unit(self):
        self.rows["plain"]["1-low"]["formatted"]["unit_correct"] = False
        with self.assertRaises(ValueError):
            summarize(self.panel,self.rows)


if __name__ == "__main__":
    unittest.main()
