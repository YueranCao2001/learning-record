"""Independent invariants of the evidence comparison, including negative controls."""
from collections import Counter
from itertools import combinations, product
import unittest

import build_evidence_v42 as panel


class EvidenceDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = panel.inputs()
        cls.rows, cls.plan = panel.design(*cls.frozen[:4])

    def test_full_crossing(self):
        self.assertEqual(len(self.rows), 144)
        self.assertEqual(len({r["case_id"] for r in self.rows}), 144)
        self.assertEqual(len({r["image_id"] for r in self.rows}), 32)
        expected = Counter(product(range(1,17), ("plain","marked","typed"), ("high","low","diff")))
        self.assertEqual(Counter((q["scene"],q["variant"],q["role"]) for q in self.rows),expected)

    def test_balanced_panel(self):
        scenes = self.rows[::9]
        strata = Counter((q["band"],q["tick_step"],q["chart_type"],q["indices"][0]<q["indices"][1])
                         for q in scenes)
        self.assertEqual(strata,Counter(product(("small","large"),(10,20),("bar","line"),(False,True))))
        for q in scenes:
            hi,lo = q["operands"]
            self.assertEqual(hi-lo,q["scene"])
            self.assertEqual(q["band"],"small" if hi-lo <= 8 else "large")
            self.assertEqual(q["top_tick"],q["tick_step"]*8)
            self.assertFalse(any(lo < v < hi for v in q["values"]))
            self.assertEqual([q["values"][i] for i in q["indices"]],[hi,lo])
            self.assertEqual([q["labels"][i] for i in q["indices"]],q["operand_labels"])
            self.assertEqual(abs(q["indices"][0]-q["indices"][1]),1)

    def test_minimal_intervention(self):
        for start in range(0,144,9):
            for j in range(3):
                plain,marked,typed = [self.rows[start+j+k] for k in (0,3,6)]
                for key in ("values","labels","chart_type","color","expected","indices","role","top_tick"):
                    self.assertEqual(plain[key],marked[key])
                    self.assertEqual(plain[key],typed[key])
                self.assertEqual(plain["image_path"],typed["image_path"])
                self.assertNotEqual(plain["image_path"],marked["image_path"])
                self.assertEqual(plain["question"],marked["question"])
                self.assertEqual([q["value_labels"] for q in (plain,marked,typed)],[False,True,False])
                a,b = plain["operand_labels"]
                h,l = plain["operands"]
                self.assertEqual(typed["question"],f"已知{a}有{h}人上车，{b}有{l}人上车。"+plain["question"])
                self.assertEqual(plain["expected"],[h,l,h-l][j])

    def test_frozen_history_and_prior_visible(self):
        visible,targets,labels,series,_,_,last = self.frozen
        pairs = {tuple(q["operands"]) for q in self.rows}
        self.assertEqual(len(pairs),16)
        self.assertEqual(len(last),430)
        self.assertFalse(pairs & (targets|last))
        self.assertEqual(pairs & visible,{(38,33),(52,43),(49,39)})
        self.assertEqual([s["gap"] for s in self.plan if not s["strict"]],[5,9,10])
        names = {name for q in self.rows for name in q["labels"]}
        self.assertTrue(len(names)==80 and not names & labels)
        self.assertTrue(all(len(n)==3 and n.endswith("站") for n in names))
        for q in self.rows[::9]:
            self.assertNotIn(tuple(q["values"]),series)
            together = set(combinations(sorted(q["values"],reverse=True),2))
            self.assertEqual(together & pairs,{tuple(q["operands"])})

    def test_strict_overlap_preferred(self):
        pair, count, strict = panel.choose(10,2,{(41,39)},set())
        self.assertGreater(count,strict)
        self.assertNotEqual(pair,(41,39))

    def test_insufficient_pairs_stop(self):
        blocked = {(v+2,v) for v in range(10,69)}
        with self.assertRaisesRegex(ValueError,"no eligible pair"):
            panel.choose(10,2,blocked,blocked)

    def test_reject_reused_station(self):
        v,t,labels,series = self.frozen[:4]
        with self.assertRaisesRegex(ValueError,"station reused"):
            panel.design(v,t,labels|{"碧潭站"},series)


if __name__ == "__main__":
    unittest.main()
