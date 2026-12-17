"""Replay the paired design and historical exposure checks without Pillow or weights."""
from collections import Counter
from copy import deepcopy
from random import Random
import unittest

from build_axis_v26 import (ARC, ARMS, BANDS, SEED, all_pairs, catalog, design, history, panel,
                            parent_pools, read, validate)


class AxisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms,cls.meta,_ = design()
        cls.scenes = cls.arms["axis"][::2]

    def test_historical_isolation(self):
        paths = history()
        self.assertEqual(len(set(paths)),95)
        self.assertEqual(paths[-3:],[ARC/name for name in ("guard-v24/data/manifest.jsonl",
            "residual-v25/transfer/data/combined.jsonl","residual-v25/scale/data/combined.jsonl")])
        prior = [q for f in paths for q in read(f)]
        old_series = {tuple(sorted(q["values"])) for q in prior if "values" in q}
        old_reads = {(q.get("source_group"),q.get("read_label"),q.get("expected"))
                     for q in prior if q.get("task")=="read"}
        old_points = {(q.get("source_group"),i,v) for q in prior
                      for i,v in enumerate(q.get("values",[]))}
        targets = panel.historical_pairs(prior)
        blocked = targets.copy()
        for path in parent_pools()+[ARC/"triad-v23/transfer/data/combined.jsonl"]+paths[-2:]:
            for q in read(path):
                blocked.update(all_pairs(q["values"]))
        visible = targets.union(*(all_pairs(s) for s in old_series))
        shown = set()
        for q in self.scenes:
            self.assertNotIn(tuple(sorted(q["values"])),old_series)
            self.assertNotIn((q["source_group"],q["read_label"],q["expected"]),old_reads)
            self.assertNotIn((q["source_group"],q["point"],q["expected"]),old_points)
            shown.update(all_pairs(q["values"]))
        self.assertFalse(shown & blocked)
        self.assertEqual(self.meta["other_old_cooccurrences"],len(shown&visible))

    def test_tick_and_read_balance(self):
        hist = Counter((q["chart_type"],q["tick_step"],q["band"]) for q in self.scenes)
        self.assertEqual(hist,{(kind,s,b):3 for kind in ("bar","line") for s in (10,20) for b in BANDS})
        for step in (10,20):
            heights = Counter(q["anchor"] for q in self.scenes if q["tick_step"]==step)
            self.assertEqual(sorted(heights.values()),[3,3,3,3,4,4,4])
        self.assertEqual(len({q["question"] for q in self.scenes}),30)
        for q in self.scenes:
            _,unit,labels = catalog()[q["source_group"]]
            self.assertFalse(q["value_labels"])
            self.assertEqual(q["read_label"],labels[q["point"]])
            self.assertEqual(q["expected"],q["values"][q["point"]])
            self.assertEqual(q["question"],f"读图回答，{q['read_label']}有多少{unit}？")
            self.assertLess(max(q["values"]),8*q["tick_step"])

    def test_matched_random_order(self):
        orders = []
        for arm in ARMS:
            rows = self.arms[arm].copy()
            Random(SEED).shuffle(rows)
            orders.append([(q["case_id"],q["question"],q["point"],q["values"],q["expected"])
                           for q in rows])
            self.assertEqual(len({q["case_id"] for q in rows}),96)
        self.assertEqual(*orders)

    def test_only_second_scale_changes(self):
        repeat,axis = self.arms["repeat"],self.arms["axis"]
        self.assertEqual(len({q["image_path"] for q in repeat}),48)
        self.assertEqual(len({q["image_path"] for q in axis}),96)
        for j in range(0,96,2):
            self.assertEqual(repeat[j],axis[j])
            self.assertEqual(repeat[j]["image_path"],repeat[j+1]["image_path"])
            self.assertEqual([q["bins"] for q in axis[j:j+2]],[8,10])
            self.assertEqual([q["bins"] for q in repeat[j:j+2]],[8,8])
            changed = {k for k,v in repeat[j+1].items() if v!=axis[j+1][k]}
            self.assertEqual(changed,{"bins","top_tick","image_path"})

    def test_corrupt_scale_or_copy(self):
        for key in ("bins","top_tick","case_id","copy","image_path"):
            with self.subTest(key=key):
                changed = deepcopy(self.arms)
                changed["axis"][1][key] = changed["axis"][0][key]
                with self.assertRaises(ValueError):
                    validate(changed)

    def test_joint_target_corruption(self):
        for key,value in (("expected",0),("point",-1),("read_label",""),("question","")):
            with self.subTest(key=key):
                changed = deepcopy(self.arms)
                for rows in changed.values():
                    for q in rows[:2]:
                        q[key] = value
                with self.assertRaises(ValueError):
                    validate(changed)


if __name__=="__main__":
    unittest.main()
