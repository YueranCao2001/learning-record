"""Offline checks for the frozen v28 palette assignment."""
from collections import Counter
from copy import deepcopy
from random import Random
import unittest

from build_palette_v28 import (ARMS, BINS, CELLS, COLORS, SEED, all_pairs, candidates, catalog,
                               design, history, panel, parent_pools, read, validate)


class PaletteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms,cls.meta,_ = design()
        cls.probes = cls.arms["pilot"][::6]
        cls.training = cls.arms["palette"][::2]

    def test_historical_isolation_and_capacity(self):
        paths = history()
        self.assertEqual(len(set(paths)),100)
        self.assertEqual(len(parent_pools()),3)
        prior = [q for f in paths for q in read(f)]
        asked = panel.historical_pairs(prior)
        series = {tuple(sorted(q["values"])) for q in prior if "values" in q}
        visible = asked.union(*(all_pairs(v) for v in series))
        blocked = asked.union(*(all_pairs(q["values"]) for f in parent_pools() for q in read(f)))
        self.assertEqual((len(asked),len(visible),len(blocked)),(1779,8522,3630))
        used = set()
        for q in self.probes+self.training:
            self.assertNotIn(tuple(sorted(q["values"])),series)
            self.assertNotIn(tuple(q["operands"]),visible)
            pairs = all_pairs(q["values"])
            self.assertFalse(pairs & (used|blocked))
            used.update(pairs)
        self.assertEqual(len(used),720)
        self.assertEqual(len(used&visible),self.meta["old_distractor_pairs"])
        self.assertEqual([len(candidates(10,"tick",n,visible)) for n in (10,12,14,15)],[4,11,16,18])

    def test_pilot_and_training_separation(self):
        old_points = {(q.get("source_group"),i,v) for f in history()
                      for q in read(f) for i,v in enumerate(q.get("values",[]))}
        def points(rows):
            return {(q["source_group"],i,v) for q in rows for i,v in enumerate(q["values"])}
        def targets(rows):
            return {(q["source_group"],i,q["values"][i]) for q in rows for i in q["indices"]}
        self.assertFalse(targets(self.probes) & (points(self.training)|old_points))
        self.assertFalse(targets(self.training) & points(self.probes))
        self.assertFalse({q["question"] for q in self.probes}&{q["question"] for q in self.training})
        self.assertEqual(len(targets(self.probes+self.training)),144)

    def test_precision_and_coverage(self):
        for rows,n in ((self.probes,1),(self.training,2)):
            cells = Counter((q["source_group"],q["tick_step"],q["position"]) for q in rows)
            self.assertEqual(cells,{(g,s,pos):n for g in catalog() for s,pos in CELLS})
            for q in rows:
                h,l = q["operands"]
                s = q["tick_step"]
                self.assertFalse(q["value_labels"])
                self.assertEqual(q["top_tick"],BINS*s)
                self.assertEqual(q["expected"],h-l)
                self.assertEqual(h%s,l%s)
                self.assertEqual(h%s,0 if q["position"]=="tick" else s//2)

    def test_pilot_reads_and_palette(self):
        pilot = self.arms["pilot"]
        self.assertEqual(len({q["case_id"] for q in pilot}),144)
        self.assertEqual(len({q["image_path"] for q in pilot}),48)
        for j in range(0,144,6):
            a,b = pilot[j:j+3],pilot[j+3:j+6]
            for views in (a,b):
                diff,hi,lo = views
                self.assertEqual([q["role"] for q in views],["diff","high","low"])
                self.assertEqual(diff["expected"],hi["expected"]-lo["expected"])
                for item in (hi,lo):
                    self.assertEqual(item["expected"],diff["values"][item["point"]])
                    self.assertEqual(item["read_label"],catalog()[diff["source_group"]][2][item["point"]])
            for left,right in zip(a,b,strict=True):
                self.assertEqual((left["color"],right["color"]),COLORS)
                self.assertEqual({k for k in left if left[k]!=right[k]},
                                 {"case_id","view","image_path","color"})

    def test_matched_controls(self):
        orders = []
        for arm in ARMS:
            rows = self.arms[arm].copy()
            self.assertEqual(len({q["case_id"] for q in rows}),96)
            self.assertEqual(len({q["image_path"] for q in rows}),48 if arm=="plain" else 96)
            self.assertEqual(Counter(q["color"] for q in rows),{c:48 for c in COLORS})
            Random(SEED).shuffle(rows)
            orders.append(rows)
        for a,b in zip(*orders,strict=True):
            changed = {k for k in a if a[k]!=b[k]}
            self.assertEqual(changed,set() if a["copy"]==1 else {"image_path","view","color"})

    def test_corrupt_pilot(self):
        for key,value in (("point",-1),("read_label",""),("expected",0),("task","difference")):
            with self.subTest(key=key):
                changed = deepcopy(self.arms)
                changed["pilot"][1][key] = value
                with self.assertRaises(ValueError):
                    validate(changed)

    def test_corrupt_control(self):
        for key in ("color","image_path","view"):
            with self.subTest(key=key):
                changed = deepcopy(self.arms)
                changed["palette"][1][key] = changed["plain"][1][key]
                with self.assertRaises(ValueError):
                    validate(changed)


if __name__=="__main__":
    unittest.main()
