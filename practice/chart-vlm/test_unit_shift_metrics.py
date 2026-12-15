"""Synthetic controls for signed, matched differences on the 48-picture unit panel."""

import json
import unittest

from score_dev import read_cases
from score_difference_v2 import parse_output
from unit_shift_metrics import SOURCE, analyze


class UnitShiftMetrics(unittest.TestCase):
    def setUp(self):
        self.cases, self.table, self.questions = {}, {}, {}
        for ref in read_cases(SOURCE).values():
            if ref["variant"][0] != "0":
                continue
            scene = ref["scene_id"].replace("point-", "unit-")
            for index, widening in enumerate((0, 1, -1)):
                variant = str(index) + ref["variant"][1]
                key = f"{scene}-{variant}"
                points = dict(zip(ref["labels"], ref["values"], strict=True))
                high, low = ref["operand_labels"]
                if ref["target_role"] == "high":
                    points[high] += widening
                else:
                    points[low] -= widening
                self.cases[key] = dict(ref, scene_id=scene, case_id=key, variant=variant,
                                       values=list(points.values()), operands=[points[high], points[low]],
                                       expected=points[high] - points[low])
                for suffix, truth in (("", points[high] - points[low]), ("-high", points[high]),
                                      ("-low", points[low])):
                    self.questions[key + suffix] = dict(ref, expected=truth)
                    self.replace(key + suffix)

    def replace(self, key, bias=0, wrong_unit=False, broken=False):
        case = self.questions[key]
        output = "{" if broken else json.dumps(dict(answer=case["expected"] + bias,
                                                     unit=None if wrong_unit else case["unit"]))
        self.table[key] = dict(formatted=parse_output(case, output))

    def test_perfect_and_signed_roles(self):
        report, edges = analyze(self.cases, self.table)
        self.assertEqual(len(edges), 56)
        self.assertLess(len(json.dumps(edges, separators=(",", ":"))), 40000)
        for group, size in (("all", 8), ("axis", 4), ("labelled", 4)):
            for kind, count in (("target", 4), ("widen", 2), ("narrow", 2), ("distractor", 3)):
                row = report[group][kind]
                self.assertEqual((row["total"], row["scenes"], row["invalid"]), (size * count, size, 0))
                for key in ("valid", "target_delta_correct", "fixed_unchanged", "direct_delta_correct",
                            "all_deltas_correct", "both_strict", "both_direct_strict"):
                    self.assertEqual(row[key], size * count)
        signed = {(e["kind"], e["target_role"]): e["observed_delta"] for e in edges}
        self.assertEqual(signed["widen", "low"], [-1, 0, 1])
        self.assertEqual(signed["narrow", "low"], [1, 0, -1])
        self.assertEqual(signed["narrow", "high"], [-1, 0, -1])
        self.assertEqual(signed["distractor", "high"], [0, 0, 0])

    def test_constant_offset_is_not_absolute_accuracy(self):
        for key in self.table:
            self.replace(key, bias=2)
        report, _ = analyze(self.cases, self.table)
        for row in report["all"].values():
            self.assertEqual(row["all_deltas_correct"], row["total"])
            self.assertEqual(row["both_strict"], 0)
            self.assertEqual(row["both_direct_strict"], 0)

    def test_invalid_unit_and_malformed_cannot_supply_changes(self):
        self.replace("unit-dev-01-00-low", wrong_unit=True)
        self.replace("unit-dev-01-00", broken=True)
        report, edges = analyze(self.cases, self.table)
        self.assertEqual(report["axis"]["target"]["invalid"], 2)
        self.assertEqual(report["axis"]["distractor"]["invalid"], 1)
        self.assertEqual(report["labelled"]["target"]["invalid"], 0)
        affected = [e for e in edges if e["invalid"]]
        self.assertEqual(len(affected), 3)
        for edge in affected:
            self.assertTrue(edge["target_delta_correct"])
            self.assertEqual(edge["observed_delta"][1:], [None, None])
            for field in ("fixed_unchanged", "direct_delta_correct", "all_deltas_correct",
                          "direct_direction_correct", "both_direct_strict", "both_strict"):
                self.assertFalse(edge[field])

    def test_direction_alone_and_fixed_point_drift(self):
        self.replace("unit-dev-03-20-low", bias=1)
        self.replace("unit-dev-03-20", bias=-1)
        self.replace("unit-dev-03-21-high", bias=1)
        report, _ = analyze(self.cases, self.table)
        row = report["axis"]["narrow"]
        self.assertEqual((row["target_direction_correct"], row["direct_direction_correct"]), (8, 8))
        self.assertEqual((row["target_delta_correct"], row["direct_delta_correct"]), (7, 7))
        self.assertEqual((row["fixed_unchanged"], row["all_deltas_correct"]), (7, 6))
        self.assertEqual(report["axis"]["distractor"]["all_deltas_correct"], 11)

    def test_changed_answer_key_or_extra_movement_rejected(self):
        row = self.cases["unit-dev-05-10"]
        row["values"][row["labels"].index(row["distractor_label"])] += 1
        with self.assertRaisesRegex(ValueError, "wrong movement"):
            analyze(self.cases, self.table)
        row["values"][row["labels"].index(row["distractor_label"])] -= 1
        row["expected"] += 1
        with self.assertRaisesRegex(ValueError, "wrong movement"):
            analyze(self.cases, self.table)
        row["expected"] -= 1
        row["target_role"] = "high"
        with self.assertRaisesRegex(ValueError, "changed scene"):
            analyze(self.cases, self.table)

    def test_missing_data_and_inconsistent_score_rejected(self):
        key = "unit-dev-01-00"
        self.table[key]["formatted"]["observed"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            analyze(self.cases, self.table)
        self.table.pop(key)
        with self.assertRaisesRegex(ValueError, "three scores"):
            analyze(self.cases, self.table)
        self.cases.pop(key)
        with self.assertRaisesRegex(ValueError, "eight complete"):
            analyze(self.cases, self.table)


if __name__ == "__main__":
    unittest.main()
