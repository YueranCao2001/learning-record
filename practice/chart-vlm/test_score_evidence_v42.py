"""Synthetic controls for the matched v42 evidence comparisons."""
import unittest

from score_evidence_v42 import VARIANTS, evaluate
from test_score_adjacent_v41 import answer


def sample():
    rows = []
    for i in range(1, 17):
        for variant in VARIANTS:
            marked = variant == "marked"
            for role, expected in zip(("high", "low", "diff"), (40+i, 40, i)):
                question = ("Given both values. " if variant == "typed" else "") + role
                rows.append(dict(scene=i, band="small" if i <= 8 else "large", variant=variant, role=role,
                                 task="difference" if role == "diff" else "read", expected=expected,
                                 tick_step=10, chart_type="bar", value_labels=marked, unit="人",
                                 question=question, values=[5, 40+i, 40, 8, 70], image_sha256=f"{i}-{marked}",
                                 outputs={"parent": answer(expected, expected)}))
    return rows


def err(rows, variant, scenes, delta, role="diff"):
    for q in rows:
        if q["variant"] == variant and q["scene"] in scenes and q["role"] == role:
            expected = q["expected"]
            q["outputs"]["parent"] = answer(expected+delta if delta is not None else None, expected)


class EvidenceTests(unittest.TestCase):
    def test_independent_paired_decisions(self):
        rows = sample()
        err(rows, "plain", [1, 2, 3], 2)
        err(rows, "marked", [4], 1)
        err(rows, "typed", [16], -1)
        out = evaluate(rows)
        self.assertEqual(out["stable_improvement"], {"marked": True, "typed": False})
        self.assertFalse(out["checks"]["typed"]["large_direct_protected"])
        paired = out["paired"]["marked"]["small"]
        self.assertEqual(paired["direct"]["gained"], [1, 2, 3])
        self.assertEqual(paired["direct"]["lost"], [4])
        self.assertEqual(paired["direct"]["minimum"], 1)
        self.assertEqual(paired["over"]["maximum"], -1)
        self.assertEqual(paired["direct"]["leave_one_out"]["4"], 3)
        self.assertEqual(evaluate(list(reversed(rows))), out)

    def test_one_gain_cannot_pass(self):
        rows = sample()
        err(rows, "plain", [8], 1)
        out = evaluate(rows)
        self.assertEqual(out["paired"]["marked"]["small"]["direct"]["minimum"], 0)
        self.assertFalse(out["stable_improvement"]["marked"])

    def test_over_to_under_does_not_gain_exact_hits(self):
        rows = sample()
        err(rows, "plain", [2, 4, 6], 2)
        err(rows, "typed", [2, 4, 6], -1)
        out = evaluate(rows)
        self.assertTrue(out["checks"]["typed"]["small_over_reduction"])
        self.assertFalse(out["stable_improvement"]["typed"])
        self.assertEqual(out["by_band"]["small"]["typed"]["under"], 3)
        self.assertEqual(out["by_band"]["small"]["typed"]["bias"], -3/8)

    def test_more_hits_but_over_count_unchanged(self):
        rows = sample()
        err(rows, "plain", [1, 2, 3], -1)
        out = evaluate(rows)
        self.assertTrue(out["checks"]["marked"]["small_direct_gain"])
        self.assertFalse(out["checks"]["marked"]["small_over_reduction"])
        self.assertFalse(out["stable_improvement"]["marked"])

    def test_read_and_direct_are_separate(self):
        rows = sample()
        err(rows, "typed", [1], -1, "high")
        err(rows, "typed", [1], -1, "low")
        err(rows, "typed", [2], 4)
        out = evaluate(rows)["by_band"]["small"]["typed"]
        self.assertEqual((out["n"], out["reads"], out["read_n"]), (8, 14, 16))
        self.assertEqual((out["both"], out["direct"], out["all_three"]), (7, 7, 6))
        self.assertEqual((out["direct_without_both"], out["wrong_despite_both"]), (1, 1))
        self.assertEqual((out["cancelled"], out["over_despite_both"]), (1, 1))

    def test_missing_value_excluded_from_signed_errors(self):
        rows = sample()
        err(rows, "plain", range(1, 9), None)
        group = evaluate(rows)["by_band"]["small"]["plain"]
        self.assertEqual((group["usable"], group["unusable"], group["direct"]), (0, 8, 0))
        self.assertIsNone(group["mae"])
        self.assertIsNone(group["bias"])

    def test_partial_or_mismatched_panel(self):
        rows = sample()
        for cases in (rows[:-1], rows[:9] + rows, rows[9:]):
            with self.assertRaises(ValueError):
                evaluate(cases)
        for field, value in (("band", "large"), ("value_labels", False), ("expected", 8),
                             ("image_sha256", "other"), ("question", "changed?"), ("tick_step", 20)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = sample()
                bad[3][field] = value
                evaluate(bad)


if __name__ == "__main__":
    unittest.main()
