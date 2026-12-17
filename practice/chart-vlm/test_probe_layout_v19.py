"""Synthetic predictions over the v19 scene design. No model or device needed."""
import json
import unittest
from copy import deepcopy

from probe_layout_v19 import (ARMS, OFFSETS, VIEWS, all_pairs, design, prior_files, read,
                              summarize, validate)
from score_difference_v2 import parse_output


def set_answer(q, arm, bias=0, missing_unit=False):
    payload = dict(answer=q["expected"]+bias, unit=None if missing_unit else q["unit"])
    q["outputs"][arm] = dict(raw=parse_output(q, json.dumps(payload)))


class LayoutProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.meta, _ = design()
        for q in cls.rows:
            q["outputs"] = {}
            for arm in ARMS:
                set_answer(q, arm)

    def setUp(self):
        self.data = deepcopy(self.rows)
        self.grid = validate(self.data)

    def test_pair_exclusion_includes_distractors(self):
        old = set()
        for file in prior_files():
            for q in read(file):
                if "values" in q:
                    old.update(all_pairs(q["values"]))
        shown = set()
        for q in self.data:
            shown.update(all_pairs(q["values"]))
        self.assertFalse(old & shown)
        self.assertEqual(len(shown), self.meta["distinct_new_pairs"])
        self.assertEqual(len(shown), 224)
        self.assertEqual(len({q["image_path"] for q in self.data}), 64)

    def test_pair_by_scene_not_row_order(self):
        result, transitions = summarize(self.data[::-1])
        joint = result["shift"]["joint"]
        self.assertEqual(joint["both_views"]["count"], 32)
        self.assertEqual(joint["both_pairs"]["count"], 16)
        self.assertEqual(transitions["joint_both_pairs"]["kept"], 16)

    def test_constant_bias_has_correct_delta_but_wrong_level(self):
        for d in OFFSETS:
            for view in VIEWS:
                set_answer(self.grid[1, d, view, "read"], "shift", bias=-2)
        result, transitions = summarize(self.data)
        reads = result["shift"]["read"]
        self.assertEqual(reads["original"]["delta"]["count"], 16)
        self.assertEqual(reads["original"]["pair"]["count"], 15)
        self.assertEqual(reads["stability"]["same_wrong"], ["01-0", "01-1"])
        self.assertEqual(transitions["joint_both_pairs"]["lost_ids"], [1])
        self.assertEqual(transitions["difference_both_pairs"]["kept"], 16)

    def test_changed_keeps_wrong_to_wrong_distinct(self):
        for d, v, bias in [(0, "original", 1), (1, "original", -5), (1, "down", 2)]:
            set_answer(self.grid[2, d, v, "difference"], "repeat", bias=bias)
        result, transitions = summarize(self.data)
        stats = result["repeat"]["difference"]
        self.assertEqual(stats["layout_changes"]["gained_ids"], ["02-0"])
        self.assertEqual(stats["layout_changes"]["missed"], 1)
        self.assertEqual(stats["stability"]["changed"], ["02-0", "02-1"])
        self.assertEqual(transitions["difference_both_pairs"]["gained_ids"], [2])

    def test_unit_or_format_error_cannot_pass_stability(self):
        set_answer(self.grid[3, 1, "down", "read"], "shift", missing_unit=True)
        q = self.grid[4, 0, "down", "read"]
        q["outputs"]["shift"]["raw"] = parse_output(q, str(q["expected"]))
        result, _ = summarize(self.data)
        stats = result["shift"]["read"]
        self.assertEqual(stats["stability"]["invalid"], ["03-1", "04-0"])
        self.assertEqual(stats["stability"]["changed"], [])
        self.assertEqual(stats["down"]["usable"], 30)
        self.assertEqual(stats["down"]["delta"]["count"], 14)
        self.assertEqual(result["shift"]["joint"]["both_pairs"]["count"], 14)

    def test_reject_incomplete_duplicate_and_misaligned_questions(self):
        for data in (self.data[:-1], self.data[:-1]+[self.data[0]]):
            with self.assertRaisesRegex(ValueError, "coverage"):
                summarize(data)
        self.grid[2, 0, "down", "read"]["question"] += "?"
        with self.assertRaisesRegex(ValueError, "unpaired"):
            summarize(self.data)


if __name__ == "__main__":
    unittest.main()
