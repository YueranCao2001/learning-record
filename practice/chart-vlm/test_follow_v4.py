"""No scores from the old holdout can advance a candidate that failed on development."""
from copy import deepcopy
import unittest

from score_response_v4 import DAY, load
from score_follow_v4 import diagnose, regression_ok
from train_follow_v4 import samples

ROOT = DAY/"response-v4"


class FollowTests(unittest.TestCase):
    def test_masks_and_targets(self):
        names, joint = samples("names"), samples("joint")
        self.assertEqual(names, joint[:32])
        self.assertEqual(len({x["image_sha256"] for x in names}), 16)
        self.assertEqual(len({x["question"] for x in names}), 2)
        self.assertTrue(all(x["task"] == "highest" and x["unit"] is None for x in names))
        self.assertEqual(len({x["case_id"] for x in joint}), 160)
        self.assertEqual(len({x["image_sha256"] for x in joint[32:]}), 96)

    def test_seen_regression_cannot_unlock_holdout(self):
        d = diagnose(ROOT, True)
        self.assertTrue(regression_ok(d))
        self.assertIsNone(d["selected"])
        self.assertFalse(d["may_open_fresh"])
        self.assertEqual(d["diagnostic"], "names")
        self.assertEqual(d["dev_reload"]["changed"], [])
        self.assertEqual(sum(r["passed"] for r in d["original"].values()), 9)
        self.assertEqual([k for k, r in d["additional"].items() if not r["passed"]],
                         ["axis_only_difference.strict_correct"])

    def test_each_regression_block(self):
        d = load(ROOT/"follow/scores/regression.json")
        for k in ("highest", "axis_only_difference", "all"):
            failed = deepcopy(d)
            failed["metrics"]["candidate"]["formatted"][k]["strict_correct"] = (
                failed["metrics"]["base"]["formatted"][k]["strict_correct"]-1)
            self.assertFalse(regression_ok(failed))
        d["original"]["strict_schema"]["observed"] = 45
        self.assertFalse(regression_ok(d))


if __name__ == "__main__":
    unittest.main()
