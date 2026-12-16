"""Offline v18 replay checks, including the two frozen v17 runs."""
import json
from random import Random
import unittest

from audit_point_v18 import (HISTORY, MODELS, V17, REFERENCE, load, read, read_run, reference,
                             summarize, verify_history)
from score_transfer_v6 import parse
from test_score_step_v17 import cases


def synthetic(**overrides):
    data = {r["case_id"]:r for r in cases()}
    scores = {}
    for name in MODELS:
        preds = {}
        for key,q in data.items():
            ans = overrides.get(name,{}).get(key,q["expected"])
            text = ans if isinstance(ans,str) else json.dumps(dict(answer=ans,unit=q["unit"]))
            preds[key] = dict(output=text)
        scores[name] = parse(data,preds)
    rows = [dict(q,outputs={a:scores[a][k] for a in MODELS}) for k,q in data.items()]
    Random(18).shuffle(rows)
    return summarize(rows)


class AuditPointTests(unittest.TestCase):
    def test_repeat_tens_are_not_movement(self):
        overrides = {f"{i}-a-9-diff":10 for i in range(1,13)}
        report = synthetic(difference=overrides)
        view = report["arms"]["difference"]["axis"]
        self.assertEqual((view["answered_10"],view["diff"]["correct"]),(24,12))
        self.assertEqual(view["direct"]["delta"]["count"],0)
        comp = report["comparisons"]["difference_to_point"]
        self.assertEqual(comp["axis_answered_10"]["net"],-12)
        self.assertEqual(comp["axis_direct_exact"]["net"],12)
        self.assertEqual(comp["labels_answered_10"]["net"],0)

    def test_wrong_levels_and_signed_motion(self):
        r = synthetic(point={"1-a-9-high":9,"1-a-10-high":10,"2-a-9-low":200,"2-a-10-low":199})
        v = r["arms"]["point"]["axis"]
        self.assertEqual(v["answered_10"],12)
        self.assertEqual(v["moving"]["delta_only_ids"],[1,2])
        self.assertEqual(v["signed_changes"]["1"]["moving"],1)
        self.assertEqual(v["signed_changes"]["2"]["moving"],-1)
        self.assertEqual(v["signed_changes"]["2"]["stationary"],0)
        self.assertEqual(r["comparisons"]["paired_to_point"]["axis_moving_exact"]["lost_ids"],[1,2])

    def test_invalid_payload_is_not_zero(self):
        r = synthetic(point={"1-b-9-low":"invalid","2-b-9-diff":'{"answer":10,"unit":"m"}'})
        view = r["arms"]["point"]["labels"]
        self.assertIsNone(view["signed_changes"]["1"]["stationary"])
        self.assertIsNone(view["signed_changes"]["2"]["direct"])
        self.assertEqual(view["stationary"]["invalid_ids"],[1])
        self.assertEqual(view["answered_10"],13)

    def test_reference_integrity(self):
        ref,manifest,adapters = reference()
        data = {r["case_id"]:r for r in read(manifest)}
        scores,runs = {},{}
        for arm in HISTORY:
            scores[arm],_,runs[arm] = read_run(V17/"probe"/arm,data,load(REFERENCE),adapters[arm],manifest)
        rows = [dict(q,outputs={a:scores[a if a in HISTORY else "local"][k] for a in MODELS})
                for k,q in data.items()]
        summary = summarize(rows)
        verify_history(ref,runs,summary)
        self.assertEqual(summary["arms"]["paired"]["axis"]["answered_10"],24)
        summary["arms"]["local"]["axis"]["read"]["correct"] += 1
        with self.assertRaisesRegex(ValueError,"historical scores"):
            verify_history(ref,runs,summary)


if __name__=="__main__":
    unittest.main()
