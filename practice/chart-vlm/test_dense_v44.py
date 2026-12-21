"""Regression checks for counterfactual point reads, sampling and replay."""
from collections import Counter
from copy import deepcopy
import unittest

import build_dense_v44 as data
import score_dense_v44 as train


class DenseReads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = data.DAY/"dense-v44"
        cls.plan,cls.rows,_ = train.inputs(cls.root)
        cls.updates = list(train.schedule(cls.rows,cls.plan))

    def test_split(self):
        self.assertEqual({q["split"] for q in self.rows},{"train"})
        self.assertEqual(len({q["image_sha256"] for q in self.rows}),128)
        self.assertTrue(all(not q["value_labels"] and q["task"]=="read" for q in self.rows))

    def test_counterfactual(self):
        directions=Counter()
        for _,(a,b) in self.updates:
            self.assertEqual(a["labels"],b["labels"])
            self.assertEqual(a["question"],b["question"])
            self.assertEqual([i for i in range(5) if a["values"][i]!=b["values"][i]],[b["point"]])
            for q in (a,b):
                self.assertEqual(q["expected"],q["values"][q["point"]])
                self.assertEqual(q["read_label"],q["labels"][q["point"]])
            directions[a["expected"]>b["expected"]]+=1
        self.assertEqual(directions,{True:32,False:32})

    def test_inverse(self):
        for q in self.rows:
            step=q["tick_step"]
            count=q["top_tick"]//step
            rect=data.DENSE if count==20 else data.PLOT
            scale=(rect[3]-rect[1])/q["top_tick"]
            bins=Counter(round(v*scale) for v in range(q["top_tick"]+1))
            for v in q["values"]:
                self.assertEqual(bins[round(v*scale)],1)

    def test_balanced_prefixes(self):
        for stop in train.STOPS.values():
            buckets=Counter((q["top_tick"],q["tick_step"],q["chart_type"])
                            for _,(q,_) in self.updates[:stop])
            self.assertEqual(len(buckets),8)
            self.assertEqual(set(buckets.values()),{stop//8})
        self.assertEqual(len({q["case_id"] for _,pair in self.updates for q in pair}),128)

    def test_detect_second_movement(self):
        corrupt=deepcopy(self.rows)
        corrupt[0]["values"][(corrupt[0]["point"]+1)%5]+=1
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            list(train.schedule(corrupt,self.plan))

    def test_reject_wrong_prompt(self):
        corrupt=deepcopy(self.rows)
        corrupt[0]["question"]+="?"
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            list(train.schedule(corrupt,self.plan))

    def test_prior_veto(self):
        evidence=data.load(train.PARENT/"scores/transfer.json")
        self.assertFalse(evidence["may_check_reload"])
        self.assertEqual(evidence["adapter"],self.plan["parent"])
        self.assertEqual(evidence["metrics"]["probes"]["formatted"]["correct"],dict(base=50,gap=49))


if __name__=="__main__":
    unittest.main()
