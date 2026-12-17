"""Independent subtraction, balancing and exposure checks. No PNG files required."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations, product
import unittest

from build_borrow_v33 import (BINS, PREVIOUS, V32, borrow_columns, design, inventory32,
                              original, read, validate)


class BorrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels,cls.meta,_ = design()
        cls.visible,_,_ = inventory32()
        cls.visible.update((max(a,b),min(a,b)) for name in PREVIOUS for q in read(V32/name)
                           for a,b in combinations(q["values"],2))

    def test_decimal_columns(self):
        # A suffix smaller than the subtrahend's suffix must borrow across its boundary.
        for high in range(1,241):
            for low in range(high):
                suffixes = [p for p in (1,10) if high%(p*10)<low%(p*10)]
                self.assertEqual(borrow_columns(high,low),suffixes,(high,low))
        self.assertEqual(borrow_columns(100,99),[1,10])
        self.assertEqual(borrow_columns(105,91),[10])
        self.assertEqual(borrow_columns(111,11),[])
        for operands in ((0,0),(2,3),(2,-1),(2.0,1),(True,0)):
            with self.assertRaises(ValueError):
                borrow_columns(*operands)

    def test_history_and_split_isolation(self):
        self.assertEqual(len(self.visible),10450)
        shown,points,targets = set(),set(),set()
        for rows in self.panels.values():
            for q in rows:
                pairs = {(max(a,b),min(a,b)) for a,b in combinations(q["values"],2)}
                items = {(q["source_group"],j,x) for j,x in enumerate(q["values"])}
                self.assertFalse(pairs & self.visible)
                self.assertFalse(pairs & shown)
                self.assertFalse(points & items)
                self.assertIn(tuple(q["operands"]),pairs)
                shown.update(pairs)
                points.update(items)
                targets.add(tuple(q["operands"]))
        self.assertEqual((len(shown),len(points),len(targets)),(1440,720,144))
        self.assertEqual(self.meta["prior_overlap"],0)
        self.assertEqual(self.meta["unique_pairs"],len(shown))
        self.assertEqual(self.meta["target_pairs"],len(targets))

    def test_four_conditions_per_prompt(self):
        prompts = set()
        for split,n in (("train",24),("diagnostic",12)):
            rows = self.panels[split]
            groups = defaultdict(list)
            for q in rows:
                self.assertEqual(q["split"],split)
                self.assertTrue(q["value_labels"])
                self.assertEqual(q["task"],"difference")
                self.assertEqual(q["top_tick"],{10:180,20:240}[q["tick_step"]])
                chart,unit,names = original.catalog()[q["source_group"]]
                i,k = q["indices"]
                self.assertEqual((chart,unit),(q["chart_type"],q["unit"]))
                self.assertEqual(q["question"],f"请算出「{names[i]}」比「{names[k]}」多出的数量，单位为{unit}。")
                high,low = q["values"][i],q["values"][k]
                self.assertEqual(q["operands"],[high,low])
                self.assertEqual(q["expected"],high-low)
                self.assertEqual(q["digits"],len(str(high-low)))
                self.assertEqual(q["borrow_columns"],borrow_columns(high,low))
                self.assertIs(q["borrow"],bool(q["borrow_columns"]))
                groups[q["question"]].append(q)
            self.assertFalse(prompts.intersection(groups))
            prompts.update(groups)
            self.assertEqual(len(groups),n)
            self.assertEqual({q["scene"] for q in rows},set(range(1,n+1)))
            for quartet in groups.values():
                self.assertEqual(len(quartet),4)
                self.assertEqual({(q["digits"],q["borrow"]) for q in quartet},
                                 set(product((1,2),(False,True))))
                self.assertEqual(len({q["expected"] for q in quartet}),4)
                for field in ("scene","source_group","tick_step","color","operand_labels","indices"):
                    self.assertTrue(all(q[field]==quartet[0][field] for q in quartet))

    def test_histogram_matching(self):
        for split,n in (("train",6),("diagnostic",3)):
            rows = self.panels[split]
            self.assertEqual(Counter(q["source_group"] for q in rows),{g:16*n//6 for g in original.catalog()})
            self.assertEqual(Counter(q["color"] for q in rows),{c:8*n for c in original.COLORS})
            self.assertEqual({tuple(q["borrow_columns"]) for q in rows},{(),(1,),(10,),(1,10)})
            for kind,s,d in product(("line","bar"),BINS,(1,2)):
                cell = [q for q in rows if (q["chart_type"],q["tick_step"],q["digits"])==(kind,s,d)]
                a,b = [Counter(q["expected"] for q in cell if q["borrow"] is flag) for flag in (True,False)]
                self.assertEqual(a,b)
                self.assertEqual(len(a),n)
                self.assertEqual(len(cell),2*n)
        a,b = [{q["expected"] for q in rows if q["digits"]==2} for rows in self.panels.values()]
        self.assertEqual((len(a),len(b),len(a&b)),(24,12,0))

    def test_invalid_annotation_or_exposure(self):
        for field,bad in (("borrow",True),("borrow_columns",[10]),("digits",2),("value_labels",False),
                          ("question",""),("expected",-1),("operands",[1,1]),("image_path","")):
            with self.subTest(field=field):
                panels = deepcopy(self.panels)
                panels["diagnostic"][0][field] = bad
                with self.assertRaises(ValueError):
                    validate(panels,self.visible)
        target = tuple(self.panels["diagnostic"][-1]["operands"])
        with self.assertRaises(ValueError):
            validate(self.panels,self.visible|{target})


if __name__=="__main__":
    unittest.main()
