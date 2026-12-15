"""Boundary cases, negative controls, and offline replay of both development studies."""
import unittest

from build_unit_shift import ROOT
from digit_shift_metrics import eligible, first_difference, margins, matched
from score_digit_shift import score as digit_score, validate_digits
from run_digit_shift import load_json, read_rows
from score_operand_labels import consistent, score as label_score, score_pair


class Margins(unittest.TestCase):
    def test_change_direction_and_rollover(self):
        self.assertEqual(first_difference(49, 50), 0)
        self.assertEqual(first_difference(82, 81), 1)
        with self.assertRaises(ValueError):
            first_difference(9, 10)
        with self.assertRaises(ValueError):
            first_difference(41, 41)
        v = [[0, 1, 3], [0, 4, 1]]
        self.assertEqual(margins(v, 2, 1), [-2, 3])
        self.assertEqual(margins(v, 2, 2), [2, -3])

    def test_strict_gain_and_flip(self):
        shift = matched([-2, 2], [1, -4], True)
        self.assertTrue(shift["flipped"])
        self.assertFalse(shift["adjusted_gain"])
        for m in ([0, 1], [-1, 0], [-2, -1]):
            shift = matched(m, [0.5, 0], True)
            self.assertTrue(shift["adjusted_gain"])
            self.assertFalse(shift["flipped"])
        self.assertFalse(matched([-3, -4], [.5, .5], True)["adjusted_gain"])
        self.assertFalse(matched([-3, 4], [0, 0], False)["adjusted_gain"])

    def test_trace_and_ties(self):
        item = dict(logits=[0., 1., 1.] + [0.] * 7, top=16, peak=1., ties=2, on_path=True)
        validate_digits([item], 2, "H", "H1")
        for bad in [dict(ties=1), dict(top=17), dict(on_path=False), dict(peak=float("nan"))]:
            with self.assertRaises(ValueError):
                validate_digits([{**item, **bad}], 2, "H", "H1")

    def test_gate_requires_scene_support(self):
        def panel(counts):
            return dict(all=dict(n=16, pass_pair=sum(counts)),
                        scene={i: dict(n=4, pass_pair=x) for i, x in enumerate(counts)})
        self.assertTrue(eligible(panel([4, 4, 2, 2])))
        self.assertFalse(eligible(panel([4, 4, 4, 1])))
        self.assertFalse(eligible(panel([2, 3, 3, 3])))


class Labels(unittest.TestCase):
    def test_same_bias_not_correct_and_invalid_not_stable(self):
        def edge(x, y):
            return score_pair({"a": {"truth": 7, "m": x}, "b": {"truth": 8, "m": y}}, "a", "b", "m")
        self.assertTrue(edge(8, 9)["exact"])
        self.assertFalse(edge(8, 9)["both"])
        self.assertFalse(edge(None, None)["unchanged"])
        self.assertFalse(edge(None, 8)["exact"])

    def test_no_scene_regression(self):
        total = dict(plain=dict(correct=1, exact=0), other=dict(correct=2, exact=1),
                     both=dict(correct=4, exact=3))
        self.assertTrue(consistent(dict(all=total, scene={"ok": total})))
        loss = dict(total, both=dict(correct=1, exact=1))
        self.assertFalse(consistent(dict(all=total, scene={"bad": loss})))

    def test_replay(self):
        self.assertEqual(digit_score(ROOT.parent / "digit-shift", True), {"base": False, "unit": False})
        self.assertEqual(label_score(ROOT.parent / "operand-labels", True), {"base": True, "unit": True})

    def test_reported_counts_and_baseline(self):
        labels = ROOT.parent / "operand-labels/scores"
        for arm, target_hits in (("base", 13), ("unit", 14)):
            report = load_json(ROOT.parent / "digit-shift/scores" / (arm + ".json"))["plain"]["all"]
            self.assertEqual(report["target"]["adjusted"], target_hits)
            self.assertEqual(report["direct"]["adjusted"], 0)
            self.assertEqual(report["direct"]["natural"], 16)
            original = {tuple(e["case_ids"]): [v[2] for v in e["observed"]]
                        for e in read_rows(ROOT / "scores" / (arm + "-pairs.jsonl")) if not e["value_labels"]}
            rows = read_rows(labels / (arm + "-pairs.jsonl"))
            self.assertEqual({tuple(e["case_ids"]): e["plain"]["observed"] for e in rows}, original)
            moves = [e for e in rows if e["kind"] != "distractor"]
            self.assertEqual(sum(e["both"]["both"] for e in moves), 6)
            self.assertEqual(sum(e["both"]["exact"] for e in moves), 7)
            q = read_rows(labels / (arm + "-questions.jsonl"))
            self.assertEqual(sum(r["both"] == r["truth"] for r in q), 14)


if __name__ == "__main__":
    unittest.main()
