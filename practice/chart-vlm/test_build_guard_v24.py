"""Offline tests of the pre-filter pool, independent of rendered images or model output."""
from collections import Counter
from copy import deepcopy
import unittest

from build_guard_v24 import (ARC, all_pairs, design, history, panel, parent_pools, read,
                             validate)


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.meta,_ = design()

    def test_history_and_isolation(self):
        paths = history()
        self.assertEqual(len(set(paths)),92)
        self.assertEqual(paths[-3:], [ARC/"triad-v23"/f for f in
                         ("data/cross.jsonl","data/triad.jsonl","transfer/data/combined.jsonl")])
        prior = [q for path in paths for q in read(path)]
        series = {tuple(q["values"]) for q in prior if "values" in q}
        targets = panel.historical_pairs(prior)
        for path in parent_pools()+[ARC/v/"transfer/data/combined.jsonl"
                                    for v in ("pair-v20","layer-v21","triad-v23")]:
            for q in read(path):
                targets.update(all_pairs(q["values"]))
        current = {tuple(q["operands"]) for q in self.rows}
        self.assertEqual(len(current),96)
        for q in self.rows:
            self.assertNotIn(tuple(q["values"]),series)
            pairs = all_pairs(q["values"])
            self.assertFalse(pairs & targets)
            self.assertEqual(pairs & current,{tuple(q["operands"])})
        visible = set().union(*(all_pairs(v) for v in series))
        self.assertEqual(self.meta["other_old_cooccurrences"],sorted(map(list,current&visible)))

    def test_gap_and_style_coverage(self):
        self.assertEqual(len({q["question"] for q in self.rows}),96)
        self.assertEqual(sum(q["expected"]<10 for q in self.rows),82)
        hist = Counter(q["expected"] for q in self.rows if q["tick_step"]==10)
        self.assertEqual(hist,dict(enumerate((8,8,8,3,2,3,8,6,2),1)))
        for kind in ("bar","line"):
            rows = [q for q in self.rows if q["chart_type"]==kind]
            self.assertEqual(Counter(q["tick_step"] for q in rows),{10:24,20:24})
            self.assertEqual(sum(q["expected"]>=10 for q in rows),7)
        for q in self.rows:
            self.assertTrue(q["value_labels"])
            self.assertEqual(q["top_tick"],8*q["tick_step"])
            self.assertTrue(all(v%q["tick_step"] for v in q["operands"]))
            if 1 in q["values"]:
                self.assertEqual(q["chart_type"],"bar")

    def test_target_or_prompt_changed(self):
        for key in ("expected","question","value_labels","case_id","operands"):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                if key=="expected":
                    rows[0][key] += 1
                elif key=="value_labels":
                    rows[0][key] = False
                else:
                    rows[0][key] = rows[1][key]
                with self.assertRaises(ValueError):
                    validate(rows)

    def test_tick_aligned_target(self):
        rows = deepcopy(self.rows)
        q = rows[0]
        q["values"][q["indices"][0]] = q["tick_step"]
        with self.assertRaisesRegex(ValueError,"range, order or tick"):
            validate(rows)

    def test_reordered_samples(self):
        with self.assertRaises(ValueError):
            validate(self.rows[::-1])

    def test_repeated_series(self):
        rows = deepcopy(self.rows)
        rows[0]["values"] = rows[1]["values"]
        with self.assertRaisesRegex(ValueError,"repeated series"):
            validate(rows)


if __name__=="__main__":
    unittest.main()
