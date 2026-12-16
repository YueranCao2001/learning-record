"""Small counterexamples to distinguish absolute accuracy from sensitivity to one-unit changes."""
import unittest
from copy import deepcopy

from build_halfstep_v8 import design
from score_halfstep_v8 import setup, trajectory, blocks, slices
from train_local_gaps_v8 import match, disjoint, check_overlap, read, DATA, DAY


class StepTests(unittest.TestCase):
    def test_audit_from_archived_predictions(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from audit_local_gaps_v8 import audit
        with redirect_stdout(StringIO()):
            result = audit(DAY/"local-gaps-v8",DAY/"halfstep-v8",True)
        self.assertEqual(result["training"]["first_training_log_difference"],18)
        self.assertEqual(result["raw_changes"],dict(primary=[],probes=["v3-dev-01-a-low"]))
        self.assertEqual(result["nine_support"]["new_images"],2)
        self.assertEqual(result["metrics"]["local"]["all_three"],7)

    def test_relative_movement_is_not_accuracy(self):
        d = trajectory([8,9,10],[9,10,11])
        self.assertEqual((d["correct"],d["both_correct"],d["moved_one"]),(0,0,2))
        self.assertTrue(d["both_moved_one"])
        d = trajectory([10,10,10],[9,10,11])
        self.assertEqual((d["correct"],d["unchanged"],d["moved_one"]),(1,2,0))
        d = trajectory([9,None,11],[9,10,11])
        self.assertEqual((d["correct"],d["invalid"],d["moved_one"]),(2,2,0))

    def synthetic(self):
        cases,probes = design()
        scores = {r["case_id"]:dict(formatted=dict(status="correct",observed=r["expected"],observed_unit=r["unit"],
                                                    answer_correct=True,unit_correct=True)) for r in cases+probes}
        return {r["case_id"]:r for r in cases},scores

    def test_perfect_inputs(self):
        cases,scores = self.synthetic()
        result = slices(blocks(cases,scores))
        self.assertEqual(result["all"]["direct"]["both_correct"],32)
        self.assertEqual(result["all"]["direct"]["all_correct"],16)
        self.assertEqual(result["all"]["low_stable"],16)
        self.assertEqual(result["all"]["high"]["moved_one"],32)
        self.assertEqual(result["20_axis"]["direct"]["correct"],12)
        self.assertEqual(result["10_labeled"]["program"],12)

    def test_wrong_unit_does_not_track(self):
        cases,scores = self.synthetic()
        k = next(iter(cases))
        scores[k]["formatted"].update(status="wrong_unit",unit_correct=False)
        row = blocks(cases,scores)[0]
        self.assertEqual(row["direct"]["correct"],2)
        self.assertEqual(row["direct"]["moved_one"],1)
        self.assertEqual(row["direct"]["invalid"],1)

    def test_unrelated_motion(self):
        cases,scores = self.synthetic()
        rows = list(cases.values())
        rows[2]["values"][0] += 1
        with self.assertRaisesRegex(ValueError,"non-target"):
            blocks(cases,scores)

    def test_train_and_diagnostic_disjoint(self):
        rows = read(DAY/"local-gaps-v8/data/manifest.jsonl")
        self.assertEqual(len(disjoint(rows)),16)
        check_overlap(rows,[DATA/"combined.jsonl"])
        with self.assertRaisesRegex(ValueError,"duplicate values"):
            check_overlap(read(DATA/"manifest.jsonl"),[DATA/"combined.jsonl"])

    def test_unchanged_token_budget_in_each_step(self):
        _,ref = setup()
        wrong = deepcopy(ref["spread"])
        wrong["step_logs"][0]["supervised_tokens"] += 1
        wrong["step_logs"][1]["supervised_tokens"] -= 1
        with self.assertRaisesRegex(ValueError,"token drift"):
            match(ref["spread"],wrong)


if __name__=="__main__":
    unittest.main()
