"""Exercise point diagnostics with reference answers and controlled scoring failures."""

import json
from pathlib import Path
import unittest

from point_metrics import analyze
from score_dev import read_cases
from score_difference_v2 import parse_output


DATA = Path(__file__).resolve().parent / "results/2026-12-14/v3-points/data"


class PointMetrics(unittest.TestCase):
    def setUp(self):
        self.cases = read_cases(DATA / "manifest.jsonl")
        self.all = self.cases | read_cases(DATA / "probes.jsonl")
        self.scores = {}
        for key in self.all:
            self.replace(key)

    def replace(self, key, error=0, wrong_unit=False):
        case = self.all[key]
        text = json.dumps({"answer": case["expected"] + error, "unit": None if wrong_unit else case["unit"]})
        self.scores[key] = {"formatted": parse_output(case, text)}

    def test_reference_and_balanced_cells(self):
        summary, edges = analyze(self.cases, self.scores)
        self.assertEqual(len(edges), 32)
        for group, size in (("all", 16), ("axis", 8), ("labelled", 8)):
            for kind, result in summary[group].items():
                for key in ("total", "valid", "both_correct", "delta_correct", "probes_exact", "direction_correct"):
                    self.assertEqual(result[key], size)
                self.assertEqual(result["changed"], size if kind == "target" else 0)

    def test_constant_bias_can_preserve_both_relations(self):
        for key in self.cases:
            self.replace(key, error=1)
        summary, _ = analyze(self.cases, self.scores)
        self.assertEqual(summary["all"]["distractor"]["unchanged_wrong"], 16)
        for result in summary["all"].values():
            self.assertEqual(result["delta_correct"], 16)
            self.assertEqual(result["both_correct"], 0)

    def test_changed_edges_and_distinct_scenes(self):
        for suffix in ("01", "11"):
            self.replace(f"point-dev-01-{suffix}", error=1)
        self.replace("point-dev-01-00-high", wrong_unit=True)
        summary, _ = analyze(self.cases, self.scores)
        result = summary["all"]["distractor"]
        self.assertEqual(result["changed"], 2)
        self.assertEqual(result["changed_scenes"], ["point-dev-01"])
        self.assertEqual(result["probes_exact_changed"], 1)
        self.assertEqual(result["probes_exact_changed_scenes"], ["point-dev-01"])

    def test_invalid_and_wrong_units_have_no_delta(self):
        self.replace("point-dev-01-00", wrong_unit=True)
        key = "point-dev-02-11"
        self.scores[key]["formatted"] = parse_output(self.cases[key], "invalid")
        summary, edges = analyze(self.cases, self.scores)
        for result in summary["all"].values():
            self.assertEqual(result["valid"], 14)
            self.assertEqual(result["delta_correct"], 14)
        for edge in edges:
            if not edge["valid"]:
                self.assertIsNone(edge["observed_delta"])
                for flag in ("changed", "direction_correct", "both_correct", "unchanged_wrong"):
                    self.assertFalse(edge[flag])

    def test_direction_can_be_right_with_wrong_change(self):
        self.replace("point-dev-01-10", error=1)
        summary, _ = analyze(self.cases, self.scores)
        self.assertEqual(summary["all"]["target"]["direction_correct"], 16)
        self.assertEqual(summary["all"]["target"]["delta_correct"], 15)

    def test_missing_corner_and_extra_movement_rejected(self):
        row = self.cases.pop("point-dev-01-11")
        with self.assertRaisesRegex(ValueError, "incomplete scene"):
            analyze(self.cases, self.scores)
        self.cases[row["case_id"]] = row
        row["values"][row["labels"].index(row["distractor_label"])] += 1
        with self.assertRaisesRegex(ValueError, "unexpected point movement"):
            analyze(self.cases, self.scores)


if __name__ == "__main__":
    unittest.main()
