"""Offline checks for half-tick data, including history and split separation."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import unittest

from build_half_v32 import BINS, SPLITS, V31, design, inventory31, original, read, validate


class HalfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels,cls.meta,_ = design()

    def test_independent_history(self):
        _,_,_,visible,_ = inventory31()
        visible.update((max(a,b),min(a,b)) for q in read(V31/"data/manifest.jsonl")
                       for a,b in combinations(q["values"],2))
        self.assertEqual(len(visible),9769)
        seen = set()
        for rows in self.panels.values():
            for j in range(0,len(rows),3):
                pairs = {(max(a,b),min(a,b)) for q in rows[j:j+3] for a,b in combinations(q["values"],2)}
                self.assertEqual(len(pairs),18)
                self.assertFalse(pairs & (seen|visible))
                seen.update(pairs)
        self.assertEqual(len(seen),576)
        self.assertEqual(self.meta["prior_overlap"],0)

    def test_tick_capacity(self):
        cap = self.meta["capacities"]
        self.assertEqual([cap[k] for k in ("10/19","10/20","20/11","20/12")],[8,16,14,28])
        for rows in self.panels.values():
            self.assertEqual(len(rows),48)
            self.assertEqual(set(q["source_group"] for q in rows),set(original.catalog()))
            self.assertEqual(Counter((q["chart_type"],q["tick_step"],q["color"]) for q in rows),
                             {(kind,s,c):6 for kind in ("bar","line") for s in BINS for c in original.COLORS})

    def test_only_the_high_point_moves(self):
        for rows in self.panels.values():
            for j in range(0,len(rows),3):
                a,b,c = rows[j:j+3]
                self.assertEqual([q["regime"] for q in (a,b,c)],["below","half","above"])
                half = b["tick_step"]//2
                self.assertEqual([q["expected"] for q in (a,b,c)],[half-1,half,half+1])
                i,k = b["indices"]
                for q in (a,b,c):
                    self.assertFalse(q["value_labels"])
                    self.assertEqual(q["question"],b["question"])
                    self.assertEqual(q["operands"],[q["values"][i],q["values"][k]])
                    self.assertEqual(q["expected"],q["values"][i]-q["values"][k])
                    self.assertEqual(sorted(range(5),key=q["values"].__getitem__),
                                     sorted(range(5),key=b["values"].__getitem__))
                for left,right in ((a,b),(b,c)):
                    self.assertEqual([y-x for x,y in zip(left["values"],right["values"])],
                                     [int(n==i) for n in range(5)])
                    scale = 272/b["top_tick"]
                    self.assertGreater(round(right["values"][i]*scale),round(left["values"][i]*scale))

    def test_split_exclusion(self):
        a,b = [self.panels[key] for key in SPLITS]
        for field in ("case_id","question","image_path"):
            self.assertFalse({q[field] for q in a}&{q[field] for q in b})
        def points(rows):
            return {(q["source_group"],j,v) for q in rows for j,v in enumerate(q["values"])}
        self.assertFalse(points(a)&points(b))

    def test_corrupt_targets(self):
        for field,value in (("expected",0),("question",""),("regime","above"),("value_labels",True),
                            ("image_path","missing"),("operands",[20,1])):
            with self.subTest(field=field):
                changed = deepcopy(self.panels)
                changed["diagnostic"][1][field] = value
                with self.assertRaises(ValueError):
                    validate(changed)

    def test_corrupt_context(self):
        changed = deepcopy(self.panels)
        q = changed["train"][2]
        i = next(n for n in range(5) if n not in q["indices"])
        q["values"][i] += 1
        with self.assertRaises(ValueError):
            validate(changed)


if __name__=="__main__":
    unittest.main()
