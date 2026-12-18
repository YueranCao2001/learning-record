"""Offline checks for v34. Source PNGs and the rendering environment are not required."""
from collections import Counter
from copy import deepcopy
from itertools import combinations, product
import unittest

import build_paired_v34 as paired


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels,cls.meta,_ = paired.design()
        cls.visible,_,_ = paired.inventory33()
        for f in ("data/manifest.jsonl","data/probe.jsonl","transfer/data/combined.jsonl"):
            cls.visible.update((max(a,b),min(a,b)) for q in paired.read(paired.V33/f)
                               for a,b in combinations(q["values"],2))
        cls.prior,cls.forbidden_prompts = paired.exposure(cls.visible)

    def test_history_and_split_isolation(self):
        self.assertEqual(len(self.visible),11987)
        self.assertEqual(len(self.forbidden_prompts),116)
        seen,points,targets,prompts = set(),set(),set(),set()
        for split,rows in self.panels.items():
            self.assertFalse({q["question"] for q in rows}&self.forbidden_prompts)
            old = 0
            for q in rows[::6]:
                pairs = {(max(a,b),min(a,b)) for a,b in combinations(q["values"],2)}
                labels = {(q["source_group"],j,x) for j,x in enumerate(q["values"])}
                endpoints = {(q["source_group"],j,q["values"][j]) for j in q["indices"]}
                self.assertEqual(len(pairs),10)
                self.assertIn(tuple(q["operands"]),pairs)
                self.assertFalse(pairs & (seen|self.visible))
                self.assertFalse(labels & points)
                self.assertFalse(endpoints & self.prior)
                self.assertNotIn(q["question"],prompts)
                seen.update(pairs)
                targets.add(tuple(q["operands"]))
                points.update(labels)
                prompts.add(q["question"])
                old+=len(labels & self.prior)
            self.assertEqual(old,self.meta["panels"][split]["old_distractor_points"])
        self.assertEqual((len(seen),len(points),len(targets)),(480,240,48))
        self.assertEqual((self.meta["prior_overlap"],self.meta["old_target_points"]),(0,0))

    def test_order_and_unchanged_questions(self):
        mutable = {"view","case_id","image_id","image_path","color"}
        names = paired.original.catalog()
        for split,n in (("train",32),("diagnostic",16)):
            rows = self.panels[split]
            self.assertEqual(len(rows),n*6)
            self.assertEqual(len({q["case_id"] for q in rows}),n*6)
            self.assertEqual(len({q["image_path"] for q in rows}),n*2)
            for scene in range(1,n+1):
                six = rows[6*(scene-1):6*scene]
                self.assertEqual([(q["view"],q["role"]) for q in six],
                                 list(product("ab",("diff","high","low"))))
                self.assertEqual({q["scene"] for q in six},{scene})
                self.assertEqual({q["split"] for q in six},{split})
                self.assertEqual({q["color"] for q in six},{"#184F79","#913D26"})
                self.assertFalse(any(q["value_labels"] for q in six))
                for a,b in zip(six[:3],six[3:],strict=True):
                    self.assertEqual(a.keys(),b.keys())
                    self.assertEqual({k for k in a if a[k]!=b[k]},mutable)
                for diff,high,low in (six[:3],six[3:]):
                    chart,unit,labels = names[diff["source_group"]]
                    self.assertEqual((chart,unit),(diff["chart_type"],diff["unit"]))
                    self.assertEqual(diff["task"],"difference")
                    self.assertEqual(diff["operands"],[high["expected"],low["expected"]])
                    self.assertEqual(diff["expected"],high["expected"]-low["expected"])
                    self.assertGreater(diff["expected"],0)
                    for q,j in zip((high,low),diff["indices"],strict=True):
                        self.assertEqual(q["task"],"read")
                        self.assertEqual((q["point"],q["read_label"],q["expected"]),(j,labels[j],diff["values"][j]))
                        self.assertEqual(q["image_id"],diff["image_id"])
                        self.assertEqual(q["image_path"],diff["image_path"])

    def test_cells_and_visual_resolution(self):
        cells = list(product((10,20),("bar","line"),("short","half","tick","multi")))
        for split,n in (("train",2),("diagnostic",1)):
            scenes = self.panels[split][::6]
            self.assertEqual(Counter((q["tick_step"],q["chart_type"],q["regime"]) for q in scenes),
                             {k:n for k in cells})
            self.assertEqual({q["source_group"] for q in scenes},set(paired.original.catalog()))
            for q in scenes:
                s,h,l = q["tick_step"],*q["operands"]
                top = {10:180,20:240}[s]
                self.assertEqual(q["top_tick"],top)
                self.assertTrue(8<=min(q["values"])<max(q["values"])<=top-8)
                self.assertEqual(len({round(v*(272/top)) for v in q["values"]}),5)
                tests = dict(short=0<h-l<s//2,half=h-l==s//2,tick=h%s==l%s==0,
                             multi=s<h-l<5*s and h%s!=0 and l%s!=0)
                self.assertEqual([k for k,yes in tests.items() if yes],[q["regime"]])

    def test_capacity_before_source_and_background_constraints(self):
        for s,limit,capacity in ((10,180,7),(20,240,16)):
            half = [(x+s//2,x) for x in range(8,limit-7-s//2) if (x+s//2,x) not in self.visible]
            self.assertEqual(len(half),capacity)
            self.assertEqual(len(half),self.meta["capacities"][f"{s}/half"])
            if s==20:
                self.assertTrue(all(lo>160 for _,lo in half))

    def test_reject_drift_and_label_leaks(self):
        for j,key,value in ((0,"expected",0),(0,"regime","unknown"),(1,"point",99),(1,"read_label",""),
                            (2,"role","diff"),(3,"color",paired.original.COLORS[0]),(4,"view","a"),
                            (5,"value_labels",True),(3,"image_path","wrong")):
            with self.subTest(key=key):
                damaged = deepcopy(self.panels)
                damaged["train"][j][key] = value
                with self.assertRaises(ValueError):
                    paired.validate(damaged,self.visible,self.prior,self.forbidden_prompts)
        q = self.panels["train"][0]
        endpoint = (q["source_group"],q["indices"][0],q["operands"][0])
        with self.assertRaises(ValueError):
            paired.validate(self.panels,self.visible,self.prior|{endpoint},self.forbidden_prompts)
        with self.assertRaises(ValueError):
            paired.validate(self.panels,self.visible|{tuple(q["operands"])},self.prior,self.forbidden_prompts)


if __name__=="__main__":
    unittest.main()
