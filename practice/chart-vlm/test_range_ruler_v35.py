"""Offline controls for axis extent and clustered changes. No model or image dependencies."""
from collections import Counter
from copy import deepcopy
from itertools import combinations, product
import unittest

from build_ruler_v35 import design as training
import range_ruler_v35 as r


class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.audit,_ = r.design()
        cls.visible,_,cls.points,cls.reads,cls.v5,_ = r.history()

    def test_independent_history(self):
        prior,_,_ = r.paired.inventory()
        seen = set()
        for f in ("data/manifest.jsonl","data/probe.jsonl","extent/data/probe.jsonl","transfer/data/combined.jsonl"):
            prior.update((max(a,b),min(a,b)) for q in r.read(r.V34/f) for a,b in combinations(q["values"],2))
        self.assertEqual(len(prior),12571)
        self.assertEqual(prior,self.visible)
        self.assertEqual(self.audit["available_tick_pairs"],15)
        for q in self.rows[::6]:
            pairs = {(max(a,b),min(a,b)) for a,b in combinations(q["values"],2)}
            self.assertEqual(len(pairs),10)
            self.assertFalse(pairs & (prior|seen))
            self.assertIn(tuple(q["operands"]),pairs)
            seen.update(pairs)
        self.assertEqual(len(seen),160)
        self.assertFalse({q["question"] for q in self.rows}&self.v5)
        self.assertFalse({(q["read_label"],q["expected"]) for q in self.rows if q["task"]=="read"}&self.reads)
        self.assertEqual(len(self.audit["previously_visible_points"]),8)

    def test_no_training_overlap(self):
        train = training()
        probe = [dict(q,image_sha256=q["image_id"]) for q in self.rows]
        r.verify_training(train,probe)
        with self.assertRaisesRegex(ValueError,"pair exposure"):
            r.verify_training(train+probe[:1],probe)
        with self.assertRaisesRegex(ValueError,"training image"):
            r.verify_training(train,[dict(q,image_sha256=train[0]["image_sha256"]) for q in probe])
        leak = dict(train[0],task="read",read_label=probe[1]["read_label"],expected=probe[1]["expected"])
        with self.assertRaisesRegex(ValueError,"read overlap"):
            r.verify_training(train+[leak],probe)

    def test_two_extents_same_chart(self):
        self.assertEqual(len(self.rows),96)
        self.assertEqual(len({q["image_id"] for q in self.rows}),32)
        self.assertEqual(len({q["case_id"] for q in self.rows}),96)
        for n in range(0,96,6):
            group = self.rows[n:n+6]
            self.assertEqual([(q["top_tick"],q["role"]) for q in group],
                             list(product((240,320),("diff","high","low"))))
            for a,b in zip(group[:3],group[3:],strict=True):
                self.assertEqual({k for k in a if a[k]!=b[k]},
                                 {"image_id","image_path","case_id","top_tick","bins"})
                self.assertFalse(a["value_labels"])
                self.assertEqual(a["tick_step"],20)
                self.assertEqual(a["scene"],1+n//6)
            for q,hi,lo in (group[:3],group[3:]):
                self.assertEqual(q["indices"],[hi["point"],lo["point"]])
                self.assertEqual(q["operands"],[hi["expected"],lo["expected"]])
                self.assertEqual(q["expected"],hi["expected"]-lo["expected"])
                self.assertEqual(q["operand_labels"],[hi["read_label"],lo["read_label"]])
                self.assertTrue(all(0<v<240 for v in q["values"]))
                self.assertEqual(len({round(v*272/q["top_tick"]) for v in q["values"]}),5)

    def test_position_and_chart_controls(self):
        charts = self.rows[::6]
        self.assertEqual(Counter((q["position"],q["chart_type"],q["color"]) for q in charts),
                         {key:2 for key in product(("tick","inside"),("bar","line"),r.original.COLORS)})
        self.assertEqual({q["source_group"] for q in charts},set(r.original.catalog()))
        for on,inside in zip(charts[::2],charts[1::2],strict=True):
            for field in ("family","question","indices","expected","chart_type","color","unit"):
                self.assertEqual(on[field],inside[field])
            self.assertTrue(all(x%20==0 for x in on["operands"]))
            self.assertTrue(all(x%20 for x in inside["operands"]))
        for kind in ("bar","line"):
            subset = [q for q in charts if q["chart_type"]==kind]
            self.assertEqual(sum(q["expected"] for q in subset),8*110)
            self.assertEqual({b["operands"][0]-a["operands"][0]
                              for a,b in zip(subset[::2],subset[1::2],strict=True)},{5,-5,10,-10})

    def test_metadata_tampering(self):
        for idx,key,value in ((0,"top_tick",320),(3,"expected",-1),(5,"point",-1),(4,"question","other"),
                              (4,"role","low"),(3,"color","black"),(3,"values",[1,2,3,4,5])):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[idx][key] = value
                with self.assertRaises(ValueError):
                    r.validate(rows,self.visible,self.points,self.reads,self.v5)


def synthetic(scene,role,a,b):
    flags = {"240":{"correct":a},"320":{"correct":b}}
    return dict(id=f"case-{scene}-{role}",scene=scene,family=(scene+1)//2,
                position="inside" if scene%2==0 else "tick",role=role,
                answers=dict(parent=flags,ruler={"240":{"correct":True},"320":{"correct":True}}))


class AxisChangeTests(unittest.TestCase):
    def test_omit_whole_scene_and_family(self):
        rows = [synthetic(1,r,False,True) for r in ("high","low")]
        rows += [synthetic(2,"high",True,True),synthetic(3,"low",True,False)]
        result = r.difference(rows,("parent",240),("parent",320))
        self.assertEqual((result["before"],result["after"],result["net"]),(2,3,1))
        self.assertEqual(result["gained_ids"],["case-1-high","case-1-low"])
        self.assertEqual(result["lost_ids"],["case-3-low"])
        self.assertEqual(result["omit_scene"]["net"],{"1":-1,"2":1,"3":2})
        self.assertEqual(result["omit_scene"]["flips"],["1"])
        self.assertFalse(result["omit_scene"]["stable_nonzero"])
        self.assertEqual(result["omit_family"]["net"],{"1":-1,"2":2})
        with self.assertRaises(ValueError):
            r.difference(rows+rows[:1],("parent",240),("parent",320))

    def test_denominators_and_ties(self):
        records = [synthetic(i,k,i!=1,True) for i,k in product(range(1,17),r.ROLES)]
        summary = r.summarize(records)
        for position,n in (("all",16),("tick",8),("inside",8)):
            for role in ("read","diff","high","low"):
                group = summary[position][role]
                size = n*(2 if role=="read" else 1)
                self.assertEqual(group["parent"]["n"],size)
                self.assertEqual(group["ruler"]["net"],0)
                self.assertEqual(group["parent_to_ruler_320"]["after"],size)
        reads = summary["all"]["read"]
        self.assertEqual(reads["parent"]["omit_scene"]["ties"],["1"])
        self.assertEqual(reads["parent"]["omit_scene"]["flips"],[])
        self.assertEqual(reads["parent_to_ruler_240"]["net"],2)


if __name__=="__main__":
    unittest.main()
