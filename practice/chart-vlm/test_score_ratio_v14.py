"""Offline tests for the v14 post-failure report. No v14 runs needed."""
import json
import unittest
from unittest.mock import patch

import score_ratio_v14 as scorer


def case(expected, before, after, unit="kg"):
    outputs = {}
    for arm, value, observed_unit in (("control", before, "kg"), ("balanced", after, unit)):
        status = "wrong_unit" if observed_unit != "kg" else "correct" if value == expected else "wrong_numeric"
        outputs[arm] = dict(observed=value, observed_unit=observed_unit, status=status, correct=status == "correct")
    return dict(expected=expected, outputs=outputs)


class SeenTests(unittest.TestCase):
    def test_correct_wrong_and_unit_errors(self):
        rows = [case(9, 10, 9), case(10, 10, 9), case(9, 9, 9, "g"), case(8, 7, 9),
                case(9, 9, 10), case(10, 9, 10), case(10, 10, None)]
        counts = scorer.answers(rows, "balanced")
        self.assertEqual(counts["9"], dict(total=4, correct=1, wrong=3, wrong_opposite=1, wrong_other=2))
        self.assertEqual(counts["10"], dict(total=2, correct=1, wrong=1, wrong_opposite=1, wrong_other=0))
        self.assertEqual(scorer.answers([], "balanced")["9"]["total"], 0)

    def test_swap_excludes_gains_losses_and_unit_changes(self):
        rows = [case(8, 9, 10), case(8, 10, 9), case(8, 10, 9, "g"), case(8, 9, 9),
                case(8, 9, 11), case(9, 9, 10), case(10, 9, 10), case(9, 9, 9)]
        self.assertEqual(scorer.swaps(rows, "control", "balanced"),
                         dict(still_wrong=5, unchanged=1, nine_to_ten=1, ten_to_nine=1, other_change=2))

    def test_archived_fixture_read_exclusion_and_pair_totals(self):
        # Remap existing v13 outputs only for the test, and force all reads to 9.
        path = scorer.V13/"scores/parents.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        for row in rows:
            old = row["outputs"]
            row["outputs"] = dict(zip(scorer.MODELS, (old[k] for k in ("full", "local", "both", "restart")),
                                      strict=True))
            if row["task"] == "read":
                for out in row["outputs"].values():
                    out.update(observed=9, correct=False, status="wrong_numeric")
        report = scorer.summarize(rows)
        self.assertEqual(report, scorer.summarize(reversed(rows)))
        self.assertEqual(len(report["comparisons"]), 6)
        for key, groups in report["comparisons"].items():
            self.assertEqual(groups["probes"]["n"], 96)
            self.assertEqual(groups["axis"]["n"], 48)
            self.assertEqual(groups["labels"]["n"], 48)
            swaps = report["swaps"][key]
            self.assertEqual(sum(v for k, v in swaps.items() if k != "still_wrong"), groups["all"]["missed"])
            for arm, errors in groups["all"]["errors"].items():
                for value in ("9", "10"):
                    self.assertEqual(report["answers"][arm][value]["wrong"], errors["by_value"][value])
        with self.assertRaises(ValueError):
            scorer.summarize(rows[:-1])

    def test_passing_development_cannot_open_seen_panel(self):
        with patch.object(scorer, "development", return_value=dict(may_check_transfer=True)) as dev, \
                patch.object(scorer, "paired") as paired:
            with self.assertRaisesRegex(ValueError, "failed balanced development"):
                scorer.seen(scorer.DAY)
            dev.assert_called_once_with(scorer.DAY, True)
            paired.assert_not_called()


if __name__ == "__main__":
    unittest.main()
