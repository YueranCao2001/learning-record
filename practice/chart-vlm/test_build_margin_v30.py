"""CPU checks of v30 availability, triplet construction, exclusion and grouping."""
from collections import Counter
import unittest

from build_margin_v30 import REGIMES, choices, design, inventory


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.audit,_ = design()
        _,cls.blocked,cls.visible,_ = inventory()

    def test_no_previous_target_or_protected_pair(self):
        seen = set()
        for q in self.rows:
            pair = tuple(q["operands"])
            self.assertNotIn(pair,seen|self.blocked)
            seen.add(pair)
            self.assertEqual(q["prior_incidental"],pair in self.visible)
        self.assertEqual(len(seen),48)
        self.assertEqual(len(seen&self.visible),6)

    def test_matched_three_views(self):
        self.assertEqual(Counter((q["tick_step"],q["bins"]) for q in self.rows),
                         {(s,b):12 for s in (10,20) for b in (12,19)})
        for i in range(0,len(self.rows),3):
            a,b,c = self.rows[i:i+3]
            self.assertEqual(tuple(q["regime"] for q in (a,b,c)),REGIMES)
            step = a["tick_step"]
            self.assertLess(a["expected"],step)
            self.assertEqual(b["expected"],step)
            self.assertGreater(c["expected"],step)
            for key in ("source_group","scene","question","indices","operand_labels","chart_type","color","bins"):
                self.assertEqual([a[key]]*3,[q[key] for q in (a,b,c)])
            mask = lambda q:[v for j,v in enumerate(q["values"]) if j!=q["indices"][0]]
            self.assertEqual([mask(a)]*3,[mask(q) for q in (a,b,c)])

    def test_tighter_exclusion_and_axis_limits(self):
        self.assertEqual(len(choices(10,12,self.blocked)),6)
        self.assertEqual(len(choices(10,12,self.visible)),0)
        self.assertEqual([v for v in choices(10,19,self.blocked) if v%10==0],[150,170])
        self.assertNotIn(150,choices(10,19,self.blocked|{(160,150)}))


if __name__=="__main__":
    unittest.main()
