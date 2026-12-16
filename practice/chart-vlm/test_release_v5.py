"""Regression and release checks for exact-generation evidence."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import unittest

from score_motion_v5 import DAY, read, load, regression
from score_release_v5 import decision, identical, evaluate
from audit_motion_v5 import analyze


class ReleaseChecks(unittest.TestCase):
    def test_repeat_every_position(self):
        rows = [dict(case_id=str(i), input_tokens=25, generated_tokens=2, output="a",
                     image_grid_thw=[1,2,3]) for i in range(80)]
        repeat = deepcopy(rows)
        repeat[-1]["output"] = "a "
        report = identical([rows,rows,repeat])
        self.assertEqual(report, {"identical":79, "changed":["79"]})
        repeat[0]["input_tokens"] += 1
        with self.assertRaisesRegex(ValueError,"input mismatch"):
            identical([rows,rows,repeat])
        with self.assertRaisesRegex(ValueError,"80 required"):
            identical([rows,rows,rows[:48]])

    def test_never_compensate_with_other_gates(self):
        original = {str(i):dict(passed=True) for i in range(9)}
        added = {str(i):dict(passed=True) for i in range(7)}
        self.assertTrue(decision(original,added,80)["local_pass"])
        self.assertFalse(decision(original,added,79)["local_pass"])
        added["2"]["passed"] = False
        self.assertFalse(decision(original,added,80)["local_pass"])

    def test_selection_and_regression(self):
        root = DAY/"motion-v5"
        with redirect_stdout(StringIO()):
            freeze = regression(root,True)
        self.assertEqual(freeze["chosen"],"gentle")
        self.assertEqual(freeze["repeat"]["changed"],[])
        self.assertTrue(freeze["may_open_fresh"])

    def test_full_archive(self):
        root = DAY/"motion-v5"
        with redirect_stdout(StringIO()):
            result = evaluate(root,True)
        self.assertEqual(result,load(root/"independent/decision.json"))
        self.assertEqual(result["reload"]["identical"],80)
        self.assertEqual(len(read(root/"independent/paired.jsonl")),80)
        self.assertEqual(len(read(root/"independent/gaps.jsonl")),16)
        self.assertEqual(len(read(root/"independent/review.jsonl")),16)

    def test_same_questions_after_release_decision(self):
        root = DAY/"motion-v5"
        with redirect_stdout(StringIO()):
            result = analyze(root, True)
        self.assertEqual(result, load(root/"post/audit.json"))
        self.assertEqual(result["transitions"]["read_to_v5"]["changes"], [])
        previous = read(root/"post/read/predictions.jsonl")
        current = read(root/"independent/candidate/predictions.jsonl")
        self.assertEqual([r["case_id"] for r in previous], [r["case_id"] for r in current])
        changed = [a["case_id"] for a, b in zip(previous, current, strict=True)
                   if a["output"] != b["output"]]
        self.assertEqual(changed, ["v5-holdout-03-b-low", "v5-holdout-07-b-high"])
        truth = {row["case_id"]: row["expected"] for row in read(root/"independent/paired.jsonl")}
        self.assertEqual([truth[key] for key in changed], [39, 90])


if __name__=="__main__":
    unittest.main()
