"""Coverage and replay checks for the fixed 18 December v41 exclusion catalogue."""
from itertools import combinations
import json
import unittest

import history_v41 as history


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visible, cls.targets, cls.names, cls.series, cls.images, cls.audit = history.inventory()

    def test_inventory_is_frozen_and_portable(self):
        self.assertEqual(self.audit["sources_sha256"],
                         "7a761c11c5c30ec6ed6fb93b4c6080eabcbe2fd0b74c607c996f954ff00876ff")
        self.assertEqual(self.audit["counts"], dict(visible=14505, targets=4471, labels=753,
                                                    series=3563, images=4978))
        self.assertEqual(self.audit["manifest_count"], 141)
        self.assertEqual(self.audit["rows"], 14576)
        self.assertNotIn(str(history.P), json.dumps(self.audit))
        self.assertTrue(self.targets <= self.visible)
        self.assertTrue(all(hi > lo for hi, lo in self.visible))
        self.assertTrue(all(len(seq) == 5 and len(set(seq)) == 5 for seq in self.series))
        self.assertTrue(all(len(key) == 64 for key in self.images))

    def test_early_sources_are_not_dropped(self):
        self.assertTrue({(40, 15), (45, 20)} <= self.targets)
        self.assertTrue({"松木", "竹叶", "鹭栖台", "蒸馏瓶", "扇帚"} <= self.names)
        self.assertIn((15, 25, 30, 20, 40), self.series)
        self.assertIn((15, 25, 30, 35, 40), self.series)
        self.assertIn("a98a693fc31dd3e7b3c0dc26211fea7c782338d9bbe767c3e9ed56ef4282e642", self.images)

    def test_explicit_reference_panel_protection(self):
        for key in ("2026-12-16/fresh-v5/data/holdout/manifest.jsonl",
                    "2026-12-18/sequence-v39/data/manifest.jsonl",
                    "2026-12-18/vision-v40/diagnostic/data/manifest.jsonl",
                    "2026-12-18/vision-v40/transfer/data/combined.jsonl"):
            records = history.read(history.D/key)
            for q in records:
                self.assertIn(q["image_sha256"], self.images)
                self.assertIn(tuple(q["values"]), self.series)
                self.assertTrue(set(combinations(sorted(q["values"], reverse=True), 2)) <= self.targets)
        self.assertTrue({"棉布", "花港", "云霞", "首轮", "十五点"} <= self.names)

    def test_gaps_exclude_axis_boundaries(self):
        self.assertEqual(history.capacities({(3, 1), (4, 2), (2, 1)}, 4), [1,0,0,0,0,0,0,0])
        self.assertEqual(self.audit["available_by_gap"]["80"]["visible"], [9,4,1,0,0,0,2,2])
        self.assertEqual(self.audit["available_by_gap"]["160"]["targets"], [113,81,77,51,39,42,62,52])

    def test_confirmation_mismatch_is_rejected(self):
        # Pair 13 follows a duplicate redraw in the original v1 release.
        records = {f: history.read(f) for f in history.historical_files()}
        records[history.D/"2026-12-08/release/confirmation-manifest.jsonl"][25]["expected"] += 1
        _, opened = history.vocabulary([history.P/"build_dev.py"])
        with self.assertRaisesRegex(ValueError, "old read changed"):
            history.recover(records, opened)


if __name__ == "__main__":
    unittest.main()
