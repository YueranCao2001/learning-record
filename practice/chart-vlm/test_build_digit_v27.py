"""Offline balance, isolation and corruption tests for the single-read training set."""
from collections import Counter
from copy import deepcopy
import unittest

from build_digit_v27 import (ARC, COLORS, all_pairs, catalog, design, history, panel,
                             parent_pools, read, validate)


class DigitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.meta,_ = design()

    def test_historical_isolation(self):
        paths = history()
        self.assertEqual(len(set(paths)),98)
        self.assertEqual(paths[-3:],[ARC/"axis-v26"/f for f in
                         ("data/repeat.jsonl","data/axis.jsonl","transfer/data/combined.jsonl")])
        prior = [q for f in paths for q in read(f)]
        old = {tuple(sorted(q["values"])) for q in prior if "values" in q}
        reads = {(q.get("source_group"),q.get("read_label"),q.get("expected"))
                 for q in prior if q.get("task")=="read"}
        points = {(q.get("source_group"),i,v) for q in prior for i,v in enumerate(q.get("values",[]))}
        targets = panel.historical_pairs(prior)
        protected = parent_pools()+paths[-3:]+[ARC/name for name in (
            "triad-v23/transfer/data/combined.jsonl","residual-v25/transfer/data/combined.jsonl",
            "residual-v25/scale/data/combined.jsonl")]
        blocked = targets.union(*(all_pairs(q["values"]) for f in protected for q in read(f)))
        self.assertEqual((len(targets),len(blocked)),(1731,3392))
        shown = set()
        for q in self.rows:
            self.assertNotIn(tuple(sorted(q["values"])),old)
            self.assertNotIn((q["source_group"],q["read_label"],q["expected"]),reads)
            self.assertNotIn((q["source_group"],q["point"],q["expected"]),points)
            shown.update(all_pairs(q["values"]))
        self.assertFalse(shown & blocked)
        visible = targets.union(*(all_pairs(v) for v in old))
        self.assertEqual(len(shown & visible),self.meta["other_old_cooccurrences"])

    def test_balance(self):
        digits = Counter(q["expected"]%10 for q in self.rows)
        self.assertEqual(sorted(digits.values()),[9]*4+[10]*6)
        for step in (10,20):
            for upper in (True,False):
                subset = [q for q in self.rows if q["tick_step"]==step and (q["expected"]>8*step)==upper]
                self.assertEqual(sorted(Counter(q["expected"]%10 for q in subset).values()),[2]*6+[3]*4)
                styles = Counter((q["source_group"],q["color"]) for q in subset)
                self.assertEqual(styles,{(g,c):2 for g in catalog() for c in COLORS})
            for g in catalog():
                seen = {q["expected"]%10 for q in self.rows if q["source_group"]==g and q["tick_step"]==step}
                self.assertEqual(len(seen),8)

    def test_palette_independent_of_last_digit(self):
        for digit in range(10):
            rows = [q for q in self.rows if q["expected"]%10==digit]
            colours = Counter(q["color"] for q in rows)
            self.assertEqual(set(colours),set(COLORS))
            self.assertLessEqual(max(colours.values())-min(colours.values()),1)
            for step in (10,20):
                for upper in (True,False):
                    cell = [q for q in rows if q["tick_step"]==step and q["upper"]==upper]
                    self.assertEqual({q["color"] for q in cell},set(COLORS))

    def test_single_reads(self):
        self.assertEqual(len({q["image_path"] for q in self.rows}),96)
        occurrences = Counter((q["source_group"],i,v) for q in self.rows for i,v in enumerate(q["values"]))
        for q in self.rows:
            i = q["point"]
            _,unit,labels = catalog()[q["source_group"]]
            self.assertEqual(q["read_label"],labels[i])
            self.assertEqual(q["question"],f"读图回答，{labels[i]}有多少{unit}？")
            self.assertEqual(q["expected"],q["values"][i])
            self.assertEqual(occurrences[q["source_group"],i,q["expected"]],1)
            self.assertFalse(q["value_labels"])
            self.assertEqual(q["top_tick"],q["tick_step"]*10)

    def test_corrupt_read(self):
        for key,value in (("read_label",""),("expected",0),("task","difference"),("point",-1),
                          ("top_tick",0),("value_labels",True),("upper",None),("digit",-1)):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[0][key] = value
                with self.assertRaises(ValueError):
                    validate(rows)

    def test_reused_series(self):
        rows = deepcopy(self.rows)
        rows[0]["values"] = rows[1]["values"][::-1]
        with self.assertRaisesRegex(ValueError,"coverage"):
            validate(rows)

    def test_order(self):
        with self.assertRaises(ValueError):
            validate(self.rows[::-1])


if __name__=="__main__":
    unittest.main()
