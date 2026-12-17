"""No images, model or external state required beyond archived manifests."""
from collections import Counter
from copy import deepcopy
from random import Random
import unittest

from build_triad_v23 import ARMS, CELLS, SEED, all_pairs, design, inventory, validate


class TriadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms, cls.meta, _ = design()

    def test_isolation(self):
        seen, _, visible, blocked, _ = inventory()
        cross = self.arms["cross"]
        targets = {tuple(q["operands"]) for q in cross}
        self.assertEqual(len(targets),96)
        self.assertEqual(sorted(map(list,targets & visible)),self.meta["other_old_cooccurrences"])
        self.assertFalse({tuple(q["values"]) for q in cross} & seen)
        for row in cross:
            self.assertFalse(all_pairs(row["values"]) & blocked)

    def test_matched_training(self):
        ordered = []
        for arm in ARMS:
            rows = self.arms[arm].copy()
            Random(SEED).shuffle(rows)
            ordered.append([(q["case_id"],q["question"],q["expected"],q["operands"],q["unit"])
                            for q in rows])
        self.assertEqual(*ordered)
        self.assertEqual(len(ordered[0]),96)

    def test_coverage(self):
        cross, triad = (self.arms[k] for k in ARMS)
        self.assertEqual(len({q["image_path"] for q in cross}),96)
        self.assertEqual(len({q["image_path"] for q in triad}),32)
        hist = Counter(q["role"] for q,r in zip(cross,triad,strict=True) if q["values"]==r["values"])
        self.assertEqual(hist,dict(hl=11,hm=11,ml=10))
        for kind,labelled in CELLS:
            items = [q for q in triad if q["chart_type"]==kind and q["value_labels"]==labelled]
            self.assertEqual(len(items),24)
            self.assertEqual(sum(q["expected"]<q["tick_step"] for q in items),19)

    def test_target_drift(self):
        changed = deepcopy(self.arms)
        changed["triad"][0]["expected"] += 1
        with self.assertRaises(ValueError):
            validate(changed)

    def test_changed_endpoint(self):
        changed = deepcopy(self.arms)
        q = changed["cross"][0]
        q["values"][q["indices"][0]] += 1
        with self.assertRaises(ValueError):
            validate(changed)

    def test_changed_order(self):
        changed = deepcopy(self.arms)
        changed["cross"][0],changed["cross"][1] = changed["cross"][1],changed["cross"][0]
        with self.assertRaises(ValueError):
            validate(changed)


if __name__=="__main__":
    unittest.main()
