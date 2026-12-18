"""No-model checks for pairing, batch effects and fused response accounting."""
from copy import deepcopy
import unittest

from fusion_paired_v34 import aggregate, outcome


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.pair = [dict(case_id=k,scene=2,expected=4,unit="x",answer_type="integer",role="diff") for k in "ab"]
        self.good = '{"answer":4,"unit":"x"}'
        self.bad = '{"answer":4,"unit":"y"}'
        self.raw = {k:dict(input_tokens=452,output=self.good) for k in "ab"}
        self.record = dict(ids=["a","b"],context=452,
                           independent=dict(steps=18,seconds=.8,responses=[self.bad,self.good]),
                           pooled=dict(steps=18,seconds=.9,responses=[self.good,self.good]))

    def test_batch_effect(self):
        r = outcome(self.pair,self.record,self.raw,64)
        counts = aggregate([r])
        self.assertEqual((counts["original"],counts["independent"],counts["pooled"]),(2,1,1))
        self.assertEqual(counts["changed_with_batch"],1)
        self.assertEqual(counts["delta_over_independent_in_views"],1)
        self.assertEqual(counts["by_correct_views"]["1"],dict(pairs=1,pooled_right=1))

    def test_no_automatic_credit(self):
        self.record["pooled"]["responses"] = ["4","4"]
        r = outcome(self.pair,self.record,self.raw,64)
        self.assertFalse(r["pooled"]["correct"])
        self.assertEqual(aggregate([r])["delta_over_independent_in_views"],-1)

    def test_invalid_batch(self):
        for where,key,value in ((None,"ids",["b","a"]),(None,"context",453),("pooled","steps",65),
                                ("pooled","responses",[self.good,self.bad]),("independent","seconds",-1)):
            row = deepcopy(self.record)
            (row[where] if where else row)[key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                outcome(self.pair,row,self.raw,64)


if __name__=="__main__":
    unittest.main()
