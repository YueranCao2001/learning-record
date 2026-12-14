"""Offline checks for development selection and the post hoc digit diagnostic."""

import copy
import json
import unittest
from unittest.mock import patch

import select_gap_study as study
from measure_gap_digits import first_error


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = study.ARCHIVE / "data/fresh"
        cls.cases = study.read_cases(path / "manifest.jsonl")
        cls.probes = study.read_cases(path / "probes.jsonl")

    def test_exactly_one_tick_counts_as_regular(self):
        path = study.V3 / "data/dev"
        cases = study.read_cases(path / "manifest.jsonl")
        groups = study.gap_groups(cases, study.read_cases(path / "probes.jsonl"), False)
        boundary = {k for k, row in cases.items()
                    if row["task"] == "difference" and row["expected"] == row["tick_step"]}
        self.assertTrue(boundary)
        self.assertLessEqual(boundary, set(groups["regular"]))
        self.assertFalse(boundary.intersection(groups["short"]))

    def test_mixed_pairs_rejected(self):
        cases = copy.deepcopy(self.cases)
        cases["gap-dev-01-a"]["pair_id"] = "detached"
        with self.assertRaisesRegex(ValueError, "each pair"):
            study.gap_groups(cases, self.probes, True)

    def test_extra_probes_do_not_count_as_main(self):
        groups = study.gap_groups(self.cases, self.probes, True)
        self.assertEqual(len(groups["all"]), 24)
        self.assertFalse(set(groups["all"]).intersection(groups["probes"]))
        self.assertEqual(len(groups["probes"]), 32)

    def test_direction_and_size_are_different(self):
        groups = study.gap_groups(self.cases, self.probes, True)
        scores = {k: {"formatted": {"observed": r["expected"], "unit_correct": True}}
                  for k, r in self.cases.items()}
        key = groups["short"][0]
        pair = self.cases[key]["pair_id"]
        scores[key]["formatted"]["observed"] += 1
        movement = study.movements(self.cases, groups, scores)[pair]
        self.assertTrue(movement["direction_correct"])
        self.assertFalse(movement["delta_correct"])
        scores[key]["formatted"]["unit_correct"] = False
        self.assertIsNone(study.movements(self.cases, groups, scores)[pair]["observed_delta"])

    def test_fresh_panel_cannot_select(self):
        # Supply no rankable metrics on the stress panel. Selection must use v3 only.
        original = study.panel
        def swapped(root, split, *args):
            if split == "fresh":
                return {}, {}, b""
            return original(root, split, *args)
        with patch.object(study, "panel", swapped):
            result = json.loads(study.evaluate(study.ARCHIVE, True)["selection.json"])
        expected = study.load_json(study.ARCHIVE / "scores/selection.json")
        for label in ("selected", "checks", "dev_ranking"):
            self.assertEqual(result[label], expected[label])

    def test_digit_prefix(self):
        self.assertEqual(first_error('{"answer": "40"}', 40, 41), ('{"answer": "4', "0", "1"))
        self.assertEqual(first_error('{"answer":10}', 10, 9), ('{"answer":', "1", "9"))
        for text, value, expected in [('{"answer":1}', 1, 10), ('{"answer":10}', 10, 1),
                                      ('{"answer":10}', 11, 12), ("oops", None, 5)]:
            self.assertIsNone(first_error(text, value, expected))

    def test_numeric_error_coverage(self):
        scores = study.ARCHIVE / "scores"
        report = study.load_json(scores / "digits.json")
        self.assertEqual(report["selection_sha256"], study.sha256(scores / "selection.json"))
        self.assertEqual(report["script_sha256"], study.sha256(study.PROJECT / "measure_gap_digits.py"))
        expected = set()
        for split in ("dev", "fresh"):
            for key, row in study.read_cases(scores / f"{split}.jsonl").items():
                if type(row["expected"]) is int and row["outputs"]["base"]["answer"] != row["expected"]:
                    expected.add(key)
        seen = [row["case_id"] for row in report["cases"]] + report["skipped_numeric_errors"]
        self.assertCountEqual(seen, expected)
        for row in report["cases"]:
            self.assertEqual(set(row["models"]), {"base", "control", "operands", "prior-control", "prior-operands"})
            self.assertNotEqual(row["wrong_digit"], row["gold_digit"])
            for model in row["models"].values():
                if model["gold_minus_wrong"] < 0:
                    self.assertGreater(model["gold_rank"], 1)


if __name__ == "__main__":
    unittest.main()
