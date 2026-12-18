"""CPU-only checks on synthetic v39 sequence fixtures."""
from copy import deepcopy
from random import Random
import unittest

import build_sequence_v39 as seq


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A small fixture only. No historical holdout or model outputs are opened.
        cls.empty = tuple(set() for _ in range(7))
        cls.data = seq.generate(391223, set(), set(), set(), set())

    def test_three_heights(self):
        block = seq.make_block("train",1,(100,140,4),("v3-cloth",2,0,[144,56,100,188,201]))
        self.assertEqual([q["expected"] for q in block[::3]],[144,150,156])
        self.assertEqual([q["expected"] for q in block[1::3]],[100]*3)
        self.assertEqual([q["expected"] for q in block[2::3]],[44,50,56])
        self.assertEqual([q["role"] for q in block],["inside","tick","diff"]*3)
        self.assertEqual(len({q["question"] for q in block}),3)
        self.assertEqual(len(seq.cooccurrences(block)),18)

    def test_decreasing_gap(self):
        block = seq.make_block("diagnostic",1,(180,100,7),("v3-shift",2,1,[40,107,180,56,217]))
        self.assertEqual([q["expected"] for q in block[2::3]],[73,70,67])
        self.assertTrue(all(q["indices"]==[2,1] for q in block[2::3]))

    def test_balanced_disjoint_splits(self):
        for k,n in (("train",40),("diagnostic",16)):
            report=seq.validate(self.data[k],k,self.empty)
            self.assertEqual(report["distinct_pairs"],18*n)
            self.assertEqual(report["distinct_targets"],3*n)
        self.assertFalse(seq.cooccurrences(self.data["train"]) & seq.cooccurrences(self.data["diagnostic"]))

    def test_drift_and_order(self):
        panel=deepcopy(self.data["diagnostic"])
        panel[4]["question"]="altered"
        with self.assertRaisesRegex(ValueError,"changed sequence"):
            seq.validate(panel,"diagnostic",self.empty)
        panel=deepcopy(self.data["diagnostic"])
        panel[1],panel[0]=panel[0],panel[1]
        with self.assertRaisesRegex(ValueError,"invalid target"):
            seq.validate(panel,"diagnostic",self.empty)

    def test_no_prior_target_or_protected_incidental_pair(self):
        data=self.data["train"]
        visible=seq.cooccurrences(data)
        target=seq.historical_pairs(data)
        for idx,pair in ((1,min(target)),(2,min(visible-target))):
            old=list(self.empty)
            old[idx]={pair}
            with self.assertRaisesRegex(ValueError,"pair collision"):
                seq.validate(data,"train",old)

    def test_forbid_cross_history_diagnostic(self):
        data=self.data["diagnostic"]
        old=list(self.empty)
        old[0]={min(seq.cooccurrences(data))}
        with self.assertRaisesRegex(ValueError,"exposed diagnostic"):
            seq.validate(data,"diagnostic",old)
        for key,field in ((4,tuple(data[0]["values"])),(6,data[0]["question"])):
            old=list(self.empty)
            old[key]={field}
            with self.assertRaisesRegex(ValueError,"exposed chart or prompt"):
                seq.validate(data,"diagnostic",old)

    def test_no_fallback_when_pairs_exhausted(self):
        with self.assertRaisesRegex(ValueError,"insufficient training"):
            seq.select_train(Random(1),seq.original.all_pairs(range(1,240)))


if __name__ == "__main__":
    unittest.main()
