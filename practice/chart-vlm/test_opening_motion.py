"""Synthetic answer paths on the 64 fixed reading questions."""

import json
import unittest

from build_mirror import frozen
from opening_motion import MODES, summarize_motion


class OpeningMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = frozen()[2]
        cls.correct = {k: r["expected"] for k, r in cls.cases.items()}

    def setUp(self):
        self.values = {m: self.correct.copy() for m in MODES}

    def test_groups_and_signed_motion(self):
        # An equal offset on both answers preserves the signed change but misses both.
        self.values["string"] = {k: v+3 for k, v in self.correct.items()}
        summary, rows = summarize_motion(self.cases, self.values)
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({(r["scene"], r["side"]) for r in rows}), 16)
        self.assertEqual({r["expected"][1]-r["expected"][0] for r in rows}, {-1, 1})
        self.assertEqual(json.loads(json.dumps([summary, rows])), [summary, rows])
        for group, n in {"all": 16, "rain": 2, "other": 14, "bar": 8, "line": 6}.items():
            stats = summary[group]
            self.assertEqual(stats["free"]["n"], n)
            self.assertEqual(stats["integer"]["all_four"], n)
            self.assertEqual(stats["string"]["moving_both"], 0)
            self.assertEqual(stats["string"]["fixed_changed"], 0)
            self.assertEqual(stats["string"]["fixed_both"], 0)
            self.assertEqual(stats["string"]["exact_delta"], n)
            self.assertEqual(stats["integer_vs_string"]["all_four"], dict(gained=n, lost=0))

    def test_question_memory_can_only_repeat_the_first_target(self):
        for k, case in self.cases.items():
            first = case["scene_id"] + "-00-" + k.rsplit("-", 1)[1]
            self.values["integer"][k] = self.correct[first]
        summary, _ = summarize_motion(self.cases, self.values)
        data = summary["all"]["integer"]
        self.assertEqual((data["moving_unchanged"], data["fixed_both"]), (16, 16))
        self.assertEqual((data["moving_both"], data["exact_delta"], data["all_four"]), (0, 0, 0))
        self.assertEqual(summary["other"]["integer_vs_free"]["moving_both"], dict(gained=0, lost=14))

    def test_invalid_pair_is_not_a_stable_or_correct_reading(self):
        self.values["free"]["train-point-09-00-low"] += 1
        self.values["integer"]["train-point-09-10-low"] = None
        self.values["integer"]["train-point-09-01-high"] = None
        self.values["integer"]["train-point-09-11-high"] = None
        summary, _ = summarize_motion(self.cases, self.values)
        rain = summary["rain"]["integer"]
        self.assertEqual((rain["invalid"], rain["all_four"]), (2, 0))
        self.assertEqual((rain["moving_invalid"], rain["moving_unchanged"], rain["exact_delta"]), (1, 0, 1))
        self.assertEqual((rain["fixed_invalid"], rain["fixed_changed"], rain["fixed_both"]), (1, 0, 1))
        delta = summary["rain"]["integer_vs_free"]
        self.assertEqual(delta["fixed_changed"], dict(comparable=1, added=0, removed=0))
        self.assertEqual(delta["invalid"], dict(added=2, removed=0))
        self.assertEqual(summary["line"]["integer"]["invalid"], 0)

    def test_equal_totals_can_mask_paired_losses(self):
        self.values["string"]["train-point-09-00-low"] += 1
        self.values["integer"]["train-point-09-11-low"] += 1
        summary, _ = summarize_motion(self.cases, self.values)
        delta = summary["rain"]["integer_vs_string"]
        self.assertEqual(delta["fixed_changed"], dict(comparable=2, added=1, removed=1))
        self.assertEqual(delta["fixed_both"], dict(gained=1, lost=1))
        self.assertEqual(delta["moving_both"], dict(gained=0, lost=0))
        self.assertEqual(summary["other"]["integer_vs_string"]["all_four"], dict(gained=0, lost=0))

    def test_coverage_and_normalized_type(self):
        for bad in (True, 3.0, "3"):
            self.values["free"]["train-point-09-00-high"] = bad
            with self.assertRaises(ValueError):
                summarize_motion(self.cases, self.values)
        del self.values["free"]["train-point-09-00-high"]
        with self.assertRaises(ValueError):
            summarize_motion(self.cases, self.values)
        del self.values["free"]
        with self.assertRaises(ValueError):
            summarize_motion(self.cases, self.values)


if __name__ == "__main__":
    unittest.main()
