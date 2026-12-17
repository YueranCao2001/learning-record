"""Check prefix provenance independently of the GPU measurement."""
import unittest

from boundary_margin_v30 import TOKENS, evaluate


def raw(*winners):
    return {"top":[TOKENS[i] for i in winners],
            "logits":[[float(i==w)*2 for i in range(11)] for w in winners]}


class NumericBoundaryTest(unittest.TestCase):
    def test_zero_and_separator_are_distinct(self):
        row = evaluate(10,10,raw(1,0,10))
        self.assertEqual((row["kind"],row["margins"],row["hinge"]),("correct",[2,2,2],0))
        self.assertEqual(row["checked_prefixes"],3)
        self.assertEqual(evaluate(1,10,raw(1,0))["kind"],"extra_digit")
        short = evaluate(10,1,raw(1,10,0))
        self.assertEqual((short["kind"],short["checked_prefixes"]),("early_end",2))
        self.assertEqual(short["disagreements"],[])

    def test_comparisons_stop_at_first_error(self):
        lead = evaluate(20,0,raw(0,5,6))
        self.assertEqual((lead["kind"],lead["checked_prefixes"],lead["disagreements"]),("leading",1,[]))
        later = evaluate(20,21,raw(2,0,1))
        self.assertEqual((later["kind"],later["first_error"],later["disagreements"]),("later",1,[1]))
        self.assertEqual(later["hinge"],1)

    def test_bad_evidence_rejected(self):
        data = raw(1,10)
        data["top"][0] = TOKENS[0]
        with self.assertRaisesRegex(ValueError,"argmax mismatch"):
            evaluate(1,1,data)
        for bad in (float("nan"),float("inf")):
            data = raw(1,10)
            data["logits"][0][9] = bad
            with self.assertRaisesRegex(ValueError,"invalid logits"):
                evaluate(1,1,data)
        with self.assertRaisesRegex(ValueError,"positive integer"):
            evaluate(0,0,raw(0,10))


if __name__=="__main__":
    unittest.main()
