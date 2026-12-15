"""Check the ordered answer diagnostic, including absences and compensating errors."""
import json
import unittest

from joint_metrics import classify, decision, panel, read_pair, score_pair
from run_joint_answer import ORDERS, design


def make_row(high=43, low=36, answer=7, truth=(43, 36, 7), unit="u"):
    case = {"operands": list(truth[:2]), "expected": truth[2], "unit": "u"}
    response = json.dumps(dict(high=high, low=low, answer=answer, unit=unit))
    return dict(truth=truth, reads_first=classify(case, response, "reads_first"))


class JointMetrics(unittest.TestCase):
    def test_exclusive_groups(self):
        cases = [(make_row(), "all_correct"), (make_row(answer=8), "correct_reads_wrong_gap"),
                 (make_row(40, 33), "offset_cancelled"), (make_row(40, 35, 5), "wrong_reads_consistent"),
                 (make_row(40, 35, 7), "right_gap_inconsistent"), (make_row(40, 35, 8), "wrong_reads_inconsistent"),
                 (make_row(unit="wrong"), "invalid")]
        for row, expected in cases:
            result = row["reads_first"]
            self.assertEqual(result["group"], expected)
            if result["valid"]:
                self.assertEqual(result["read_residual"] + result["arithmetic_residual"], result["answer"] - 7)
            else:
                self.assertFalse(result["correct"])
                self.assertIsNone(result["computed"])

    def test_signed_changes_with_fixed_bias(self):
        a = make_row(42, 36, 6)
        b = make_row(42, 37, 5, (43, 37, 6))
        pair = score_pair(a, b, "reads_first")
        self.assertTrue(pair["tracks"])
        self.assertFalse(pair["both"])
        self.assertEqual(pair["change"], -1)
        detail = read_pair(a, b, "reads_first")
        self.assertTrue(detail["point_tracked"] and detail["tracked_with_wrong_fixed"])
        self.assertFalse(detail["fixed_exact"] or detail["both_all_correct"])
        reverse = make_row(42, 37, 7, (43, 37, 6))
        self.assertFalse(score_pair(a, reverse, "reads_first")["tracks"])

    def test_invalid_cannot_be_stable_or_correct(self):
        x = make_row(unit="bad")
        pair = score_pair(x, x, "reads_first")
        self.assertFalse(any(pair[k] for k in ("stable", "both", "tracks", "valid")))
        self.assertIsNone(pair["change"])
        invalid = dict(truth=(44, 36, 8), separate=dict(high=None, low=36, computed=None))
        good = dict(truth=(43, 36, 7), separate=dict(high=43, low=36, computed=7))
        self.assertFalse(score_pair(good, invalid, "separate")["tracks"])
        self.assertFalse(read_pair(good, invalid, "separate")["valid"])

    def test_no_sorting_or_repair(self):
        swapped = make_row(36, 43, 7)["reads_first"]
        self.assertEqual(swapped["computed"], -7)
        self.assertFalse(swapped["consistent"] or swapped["reads_correct"])
        self.assertTrue(swapped["correct"])
        self.assertFalse(swapped["all_correct"])
        wrong = make_row(43, 36, 8)["reads_first"]
        self.assertFalse(wrong["correct"])
        self.assertEqual(wrong["computed"], 7)
        with self.assertRaises(ValueError):
            make_row(truth=(43, 36, 8))

    def test_no_credit_for_secondary_or_ties(self):
        baseline = dict(correct=2, track=0)
        data = dict(direct=baseline, reads_first=dict(correct=2, track=2), answer_first=dict(correct=20, track=10))
        gate = decision(dict(all=data, scenes={"a": data}))
        self.assertFalse(gate["more_correct"])
        self.assertTrue(gate["more_tracking"])
        self.assertFalse(decision(dict(all=data, scenes={"a": dict(
            direct=baseline, reads_first=dict(correct=1))}))["no_scene_loss"])
        with self.assertRaises(ValueError):
            panel({}, [])

    def test_matched_inputs(self):
        cases, jobs, _, _ = design()
        self.assertEqual((len(cases), len(jobs)), (24, 144))
        for key, case in cases.items():
            for mode in ("plain", "both"):
                a, b = (jobs[f"{key}/{mode}/{order}"] for order in ORDERS)
                self.assertEqual(a["system"].replace("high、low、answer", "answer、high、low"), b["system"])
                self.assertEqual(a["question"], b["question"])
                self.assertEqual(a["question"], case["question"])
                self.assertEqual(a["sha256"], b["sha256"])
                self.assertNotIn("expected", a)
            self.assertNotEqual(jobs[key + "/plain/reads_first"]["sha256"], jobs[key + "/both/reads_first"]["sha256"])


if __name__ == "__main__":
    unittest.main()
