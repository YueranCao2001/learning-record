"""Replay and negative checks for the training-only adjacent reading study."""
import json
import math
import unittest
from copy import deepcopy
from pathlib import Path

from score_adjacent import (REFERENCE, audit_logs, compare, criteria, frozen, generation,
                            load_json, pair_loss, prepare, regression_reference, score)

ARCHIVE = Path(__file__).resolve().parent / "results/2026-12-16/adjacent"


def text(case, value):
    return json.dumps(dict(answer=value, unit=case["unit"]), ensure_ascii=False)


class AdjacentScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.cases, refs, free, cls.pf = frozen()
        cls.ref = refs["A_e4"]
        cls.old = {k: r["output"] for k, r in free["A_e4"].items()}
        cls.exact = {k: text(r, r["expected"]) for k, r in cls.cases.items()}

    def test_e4_references_use_original_free_generation(self):
        main = compare(self.cases, self.old, self.old)
        for side, correct, fixed, changed in (("A", 7, 1, 1), ("B", 5, 0, 0)):
            prev = main[side]["previous"]
            self.assertEqual((prev["n"], prev["correct"], prev["moving_both"], prev["fixed_both"],
                              prev["fixed_changed"]), (32, correct, 1, fixed, changed))
            self.assertFalse(criteria(main[side])["moving_gain"])
            self.assertEqual(main[side]["new_fixed_changes"], [])
        extra, prior = regression_reference()
        self.assertEqual(compare(extra, prior, prior)["all"]["previous"]["correct"], 6)

    def test_moving_gains_cannot_hide_new_fixed_change(self):
        # Training-side distractor 1, high moves, low should stay at 48.
        old = self.exact.copy()
        moving, fixed = "train-point-02-01-high", "train-point-02-11-low"
        old[moving] = text(self.cases[moving], 50)
        changed = self.exact.copy()
        changed[fixed] = text(self.cases[fixed], 50)
        report = compare(self.cases, old, changed)
        self.assertEqual(report["A"]["adjacent"]["all_four"], 8)
        self.assertEqual(report["B"]["new_fixed_changes"], [["train-point-02-01-low", fixed]])
        checks = criteria(report["B"])
        self.assertTrue(checks["moving_gain"])
        self.assertFalse(checks["no_new_fixed_changes"])
        self.assertFalse(checks["fixed_preserved"])
        self.assertEqual(report["B"]["adjacent"]["gained"], 1)
        self.assertEqual(report["B"]["adjacent"]["lost"], 1)
        self.assertTrue(all(criteria(compare(self.cases, old, self.exact)["B"]).values()))

    def test_invalid_is_separate_from_stability_and_accuracy(self):
        left, right = "train-point-02-01-low", "train-point-02-11-low"
        wrong = self.exact.copy()
        wrong[left] = wrong[right] = text(self.cases[left], 50)
        row = compare(self.cases, self.exact, wrong)["B"]
        self.assertEqual(row["adjacent"]["fixed_both"], 7)
        self.assertEqual(row["adjacent"]["fixed_changed"], 0)
        wrong[left] = json.dumps(dict(answer=48, unit="wrong"))
        row = compare(self.cases, self.exact, wrong)["B"]
        self.assertEqual(row["new_invalid"], [left])
        self.assertFalse(criteria(row)["no_new_invalid"])
        self.assertEqual(row["adjacent"]["fixed_invalid"], 1)
        self.assertFalse(row["new_fixed_changes"])
        # The old fixed pair was unreadable. A new disagreement is not a stable-to-unstable flip.
        row = compare(self.cases, wrong, {**wrong, left: self.exact[left]})["B"]
        self.assertEqual(row["adjacent"]["fixed_changed"], 1)
        self.assertFalse(row["new_fixed_changes"])

    def test_invalid_raw_counts_even_when_normalization_succeeds(self):
        changed = self.exact.copy()
        k = "train-point-02-01-high"
        changed[k] = "```json\n" + changed[k] + "\n```"
        row = compare(self.cases, self.exact, changed)["B"]
        self.assertEqual(row["adjacent"]["new_raw_invalid"], 1)
        self.assertEqual(row["new_invalid"], [])
        self.assertEqual(row["changed_values"], 0)
        self.assertFalse(criteria(row)["no_new_invalid"])

    def test_generation_checks_adapter_and_order(self):
        folder = REFERENCE.parents[1] / "run/e4"
        with self.assertRaisesRegex(ValueError, "adapter"):
            generation(folder, self.cases, self.ref, self.pf, {})
        with self.assertRaisesRegex(ValueError, "panel"):
            generation(folder, dict(reversed(list(self.cases.items()))), self.ref, self.pf,
                       self.ref["adapter_sha256"])

    def test_pair_loss_requires_correct_sign_and_partner(self):
        row = dict(scores=[1.0, 2.0], pair_loss=math.log1p(math.exp(1)), other_id="b")
        self.assertGreater(pair_loss(row, "b"), 1)
        with self.assertRaisesRegex(ValueError, "adjacent question"):
            pair_loss(row, "a")
        row["scores"].reverse()
        with self.assertRaisesRegex(ValueError, "pair loss"):
            pair_loss(row, "b")

    def test_replay_and_negative_training_checks(self):
        report = score(ARCHIVE, replay=True)
        self.assertEqual(len(report["regression"]["watch"]), 4)
        _, fit, _, ref, targets = prepare()
        receipt = load_json(ARCHIVE / "train/train-receipt.json")
        for change in ("derivative", "supervision", "fixed", "weight", "total"):
            altered = deepcopy(receipt)
            steps = altered["step_logs"]
            if change == "derivative":
                altered["probes"][0]["score_grad"].reverse()
            if change == "supervision":
                steps[0]["supervised_tokens"] += 1
            if change == "fixed":
                next(s for s in steps if s["case_id"] not in targets)["pair_loss"] = 0
            if change == "weight":
                altered["pair_weight"] += 1
            if change == "total":
                steps[4]["loss"] += 1
            with self.assertRaises(ValueError):
                audit_logs(altered, fit, ref, targets)


if __name__ == "__main__":
    unittest.main()
