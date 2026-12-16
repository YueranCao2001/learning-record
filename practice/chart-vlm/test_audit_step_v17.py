"""Exercise v17 replay statistics entirely with archived v16 fixtures."""
from copy import deepcopy
import unittest

import audit_step_v17 as audit


def fixture():
    rows = audit.read(audit.V16/"scores/probe.jsonl")
    for row in rows:
        out = row["outputs"]
        out["repeat"] = out.pop("fixed")
        out["paired"] = deepcopy(out["switch"])
    return rows


class SeenTests(unittest.TestCase):
    def test_frozen_outputs(self):
        path = audit.V16/"scores/probe.json"
        self.assertEqual(audit.sha(path),audit.PIN)
        old = audit.load(path)
        result = audit.summarize(fixture())
        for key in audit.HISTORY:
            arm = result["arms"][key]
            for field,value in old["arms"][key]["raw"].items():
                self.assertEqual(arm[field],value)
            self.assertEqual(arm["inside"]["n"],8)
            self.assertEqual(arm["outside"]["n"],40)
            self.assertEqual(arm["outside"]["answered_9_or_10"],6)
        pair = "local_to_switch"
        for k,v in old["comparisons"][pair]["raw"].items():
            if k!="transitions":
                self.assertEqual(result["comparisons"][pair][k],v)
        self.assertEqual(result["comparisons"][pair]["outside_9_or_10"],
                         dict(entered=["views-v16-probe-06-axis-diff"],left=["views-v16-probe-03-axis-diff"],
                              from_correct=[],to_correct=[]))

    def test_spillover_loses_correct_answer(self):
        rows = fixture()
        q = next(r for r in rows if r["case_id"]=="views-v16-probe-07-axis-diff")
        q["outputs"]["paired"]["raw"].update(status="wrong_numeric",observed=9,answer_correct=False)
        diff = audit.summarize(rows)["comparisons"]["switch_to_paired"]
        self.assertEqual(diff["outside_9_or_10"]["from_correct"],[q["case_id"]])
        self.assertEqual(diff["outside"]["lost_ids"],[q["case_id"]])
        self.assertEqual(diff["both"]["lost_ids"],[7])
        self.assertEqual(diff["inside"]["net"],0)

    def test_only_direct_responses_count(self):
        rows = fixture()
        rows[1]["outputs"]["paired"]["raw"].update(status="wrong_numeric",observed=10,answer_correct=False)
        rows[0]["outputs"]["paired"]["formatted"].update(observed=9)
        result = audit.summarize(rows)
        self.assertEqual(result["arms"]["switch"]["outside"],result["arms"]["paired"]["outside"])

    def test_reject_broken_views(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError,"coverage"):
            audit.summarize(rows[1:])
        rows[3]["question"] = "altered"
        with self.assertRaisesRegex(ValueError,"changed prompt"):
            audit.summarize(rows)


if __name__=="__main__":
    unittest.main()
