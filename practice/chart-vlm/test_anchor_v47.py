"""Replay the frozen schedule and test teacher alignment and guard rails."""
import unittest
from collections import Counter
from pathlib import Path

import score_anchor_v47 as anchor


class AnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,cls.rows,_=anchor.check_inputs(Path("unused"))
        cls.schedule=list(anchor.schedule(cls.rows,cls.plan))

    def test_source(self):
        self.assertEqual([len(self.rows),len(self.schedule)],[256,48])
        self.assertEqual(len({q["case_id"] for _,pair in self.schedule for q in pair}),192)
        self.assertEqual({q["split"] for _,pair in self.schedule for q in pair},{"train"})

    def test_order(self):
        for _,(a,b,c,d) in self.schedule:
            self.assertEqual([a["task"],b["task"],c["task"],d["task"]],
                             ["difference","difference","read","read"])
            self.assertEqual(a["expected"],b["expected"])
            self.assertNotEqual(a["value_labels"],b["value_labels"])
            self.assertEqual(c["question"],d["question"])
            self.assertNotEqual(c["expected"],d["expected"])

    def test_each_prefix(self):
        for n in anchor.STOPS.values():
            for idx in (0,2):
                buckets=Counter((pair[idx].get("band",pair[idx]["top_tick"]),
                                 pair[idx]["tick_step"],pair[idx]["chart_type"])
                                for _,pair in self.schedule[:n])
                self.assertEqual(len(buckets),8)
                self.assertEqual(set(buckets.values()),{n//8})

    def test_weighting(self):
        self.assertEqual(anchor.objective([2.,2.,0.,0.],[0.,0.]),0.25)
        self.assertEqual(anchor.objective([0.,0.,0.,0.],[2.,2.]),0.75)
        self.assertEqual(anchor.objective([0.,0.,2.,2.],[0.,0.]),1.)

    def test_invalid_kl(self):
        for wrong in (-1.,float('nan'),float('inf')):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                anchor.validate_anchor(dict(anchor_kl=[0.,wrong]))

    def test_mismatched_record(self):
        valid=dict(anchor_kl=[0.,0.],teacher_sha256=["a"*64,"b"*64],ce=[1.,1.,1.,1.],loss=0.625)
        anchor.validate_anchor(valid)
        for update in (dict(loss=0.9),dict(teacher_sha256=["a"*64]),dict(teacher_sha256=["X"*64]*2)):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                anchor.validate_anchor(valid|update)

    def test_stops(self):
        self.assertEqual(list(anchor.STOPS),["s048","s024","s008"])
        self.assertEqual(self.plan["parent"],anchor.load(anchor.PARENT/"scores/transfer.json")["adapter"])


if __name__=="__main__":
    unittest.main()
