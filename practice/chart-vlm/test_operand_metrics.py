"""Offline checks on operand matches, paired error accounting and the original controls."""

import unittest

from operand_metrics import compare, summarize


def answer(value, status="wrong_numeric", unit="items"):
    return dict(answer=value, strict=status, raw="invalid_json", unit=unit)


class OperandMetrics(unittest.TestCase):
    def setUp(self):
        self.cases = {
            k: dict(operands=[high, low], expected=high - low, value_labels=labelled, scene_id=scene, unit="items")
            for k, high, low, labelled, scene in (
                ("a", 12, 6, False, "first"), ("b", 11, 6, False, "first"),
                ("c", 18, 7, True, "second"), ("d", 19, 8, True, "second"))
        }
        self.rows = dict(a=answer(6, "correct"), b=answer(11), c=answer(7), d=answer(13))

    def test_correct_difference_takes_priority_over_operand_match(self):
        s = summarize(self.rows, self.cases)
        self.assertEqual(s["all"]["strict_correct"], 1)
        self.assertEqual(s["all"]["wrong_equal_high"], ["b"])
        self.assertEqual(s["all"]["wrong_equal_low"], ["c"])
        self.assertEqual(s["axis"]["wrong_equal_low"], [])
        self.assertEqual(s["axis"]["scenes"], ["first"])
        self.assertEqual(s["labelled"]["abs_sum"], 6)
        self.assertEqual(s["all"]["mae"], 3)
        self.assertEqual(s["all"]["raw_invalid"], 4)
        self.assertEqual(s["all"]["invalid"], 0)

    def test_changed_numbers_may_have_same_error(self):
        new = dict(self.rows, a=answer(12), b=answer(5, "correct"), c=answer(9), d=answer(9))
        flip = compare(self.rows, new, self.cases)
        self.assertEqual(flip["all"]["gains"], ["b"])
        self.assertEqual(flip["all"]["losses"], ["a"])
        self.assertEqual(flip["all"]["changed_wrong"], ["c", "d"])
        self.assertEqual(flip["all"]["changed_wrong_scenes"], ["second"])
        self.assertEqual(flip["axis"]["gain_scenes"], flip["axis"]["loss_scenes"])
        self.assertEqual(flip["all"]["improved"], 2)
        self.assertEqual(flip["all"]["worsened"], 1)
        self.assertEqual(flip["all"]["unchanged"], 1)

    def test_strict_flips_use_all_questions_and_mae_uses_common_valid(self):
        invalid = answer(None, "invalid_json", None)
        wrong_unit = answer(11, "wrong_unit", "kg")
        old = dict(self.rows, b=wrong_unit, c=invalid)
        new = dict(self.rows, a=invalid, b=answer(5, "correct"), c=invalid, d=answer(12))
        report = summarize(old, self.cases)["all"]
        self.assertEqual((report["valid"], report["invalid"], report["wrong_unit"]), (2, 1, 1))
        self.assertEqual(report["wrong_equal_high"], [])
        flip = compare(old, new, self.cases)
        self.assertEqual(flip["all"]["became_valid"], flip["all"]["gains"])
        self.assertEqual(flip["all"]["became_invalid"], flip["all"]["losses"])
        self.assertEqual(flip["all"]["both_invalid"], ["c"])
        self.assertEqual(flip["all"]["common_valid"], 1)
        self.assertEqual((flip["all"]["before_mae"], flip["all"]["after_mae"]), (2, 1))
        self.assertIsNone(flip["axis"]["before_mae"])
        self.assertIsNone(summarize({k: invalid for k in self.rows}, self.cases)["all"]["mae"])

    def test_bad_alignment_and_scores_rejected(self):
        for bad in (dict(reversed(self.rows.items())), dict(self.rows, extra=answer(2)),
                    {"a": self.rows["a"]}, dict(self.rows, d=answer(True)),
                    dict(self.rows, d=answer(11)), dict(self.rows, b=answer(5, "wrong_unit")),
                    dict(self.rows, c=dict(self.rows["c"], case_id="a"))):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                compare(self.rows, bad, self.cases)
        self.cases["a"]["expected"] += 1
        with self.assertRaises(ValueError):
            summarize(self.rows, self.cases)

    def test_recorded_free_controls(self):
        from prefix_metrics import evaluate
        from run_prefix_dev import FREE, references

        cases, probes, _ = references()
        for name, folder in FREE.items():
            rows, _ = evaluate(folder, cases, probes)
            stats = summarize({k: rows[k] for k in cases}, cases)
            self.assertEqual(stats["all"]["wrong_equal_high"], ["point-dev-02-00"])
            self.assertEqual(stats["all"]["wrong_equal_low"], [])
            self.assertEqual(stats["all"]["valid"], 32)
            self.assertEqual(stats["all"]["abs_sum"], 201 if name == "distractor" else 194)
            self.assertEqual(stats["axis"]["strict_correct"], 2)
            self.assertEqual(stats["labelled"]["strict_correct"], 14)


if __name__ == "__main__":
    unittest.main()
