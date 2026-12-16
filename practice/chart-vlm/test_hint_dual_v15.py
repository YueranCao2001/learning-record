"""Synthetic tests for all-or-nothing grouped maximum scores."""
from copy import deepcopy
import unittest

from hint_dual_v15 import PAIR,summarize


def inputs():
    return [dict(case_id=str((i,view,swap,k)),series=i,scene=2*i-int(not view),image_sha256=str((i,view,swap)),
                 value_labels=view,swapped=swap,wording=k,expected="A",status="correct")
            for i in range(1,9) for view in (False,True) for swap in (False,True) for k in PAIR]


class HintTests(unittest.TestCase):
    def test_pair_direction_not_just_totals(self):
        rows = inputs()
        rows[0]["status"] = "invalid_json"
        rows[13]["status"] = "wrong_unit"
        result = summarize(rows)
        self.assertEqual(result["all"]["original"]["correct"],31)
        self.assertEqual(result["all"]["combined"]["correct"],31)
        self.assertEqual(result["axis"]["changes"]["gained"],[rows[0]["case_id"]])
        self.assertEqual(result["labels"]["changes"]["lost"],[rows[12]["case_id"]])
        self.assertEqual(result["all"]["combined"]["valid"],32)
        self.assertEqual(result["all"]["original"]["valid"],31)
        self.assertNotIn(2,result["all"]["combined"]["complete_series"])

    def test_missing_or_unpaired(self):
        rows = inputs()
        for field,value in (("image_sha256","another image"),("wording","combined"),("series",8)):
            broken = deepcopy(rows)
            broken[0][field] = value
            with self.assertRaises(ValueError):
                summarize(broken)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])


if __name__=="__main__":
    unittest.main()
