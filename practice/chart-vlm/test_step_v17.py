"""Guards for the v17 data split, counterfactuals and matched updates."""
from copy import deepcopy
from random import Random
import unittest
from unittest.mock import patch

import train_step_v17 as training
from build_step_v17 import ARMS, SEED, design, lookup, validate
from train_step_v17 import compare


class StepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms,cls.stats = design()

    def test_isolation(self):
        self.assertEqual(self.stats["target_pairs"],40)
        self.assertFalse(set(self.stats["train_endpoints"]) & set(self.stats["probe_endpoints"]))
        train,probe = self.arms["paired"],self.arms["probe"]
        for a,b in ((train,probe),(probe,train)):
            targets = {v for r in a if r["task"]=="difference" for v in r["operands"]}
            self.assertFalse(targets & {v for r in b for v in r["values"]})
        self.assertEqual(12,len({r["question"] for r in probe if r["role"]=="diff"}))
        self.assertEqual(16,len({tuple(q["values"]) for q in train if q["task"]=="difference"}))

    def test_no_style_lookup(self):
        for arm in ARMS:
            self.assertEqual(lookup(self.arms[arm]),dict(keys=8,correct=16,n=32))
        self.assertEqual(lookup(self.arms["probe"]),dict(keys=24,correct=24,n=48))
        data = deepcopy(self.arms)
        data["paired"][0]["question"] += "?"
        with self.assertRaisesRegex(ValueError,"shortcut"):
            validate(data)

    def test_motion_and_control(self):
        for name in ("paired","probe"):
            table = {(r["scene"],r["gap"],r["value_labels"]):r for r in self.arms[name] if r["task"]=="difference"}
            for i in sorted({k[0] for k in table}):
                for labels in (True,False):
                    a,b = (table[i,g,labels] for g in (9,10))
                    changes = [(j,y-x) for j,(x,y) in enumerate(zip(a["values"],b["values"])) if x!=y]
                    hi,lo = a["indices"]
                    self.assertEqual(changes,[(hi,1) if a["moving"]=="high" else (lo,-1)])
        data = deepcopy(self.arms)
        q = data["paired"][0]
        q["values"] = q["values"].copy()
        q["values"][next(i for i in range(5) if i not in q["indices"])] += 5
        with self.assertRaisesRegex(ValueError,"one point"):
            validate(data)

    def test_only_paired_can_advance(self):
        # Exercise both calls, especially the one without the control or parent.
        calls = []
        def fake_screen(paths, adapters, settings):
            self.assertEqual(set(paths)-{"base"},set(adapters))
            self.assertEqual(adapters["paired"],"paired")
            calls.append(set(paths))
            report = dict(selected="repeat" if "repeat" in paths else None,
                          original=dict(checks={k:dict(changes={}) for k in ARMS}))
            return report,b""
        with patch.object(training,"inputs",return_value=({"artifact_sha256":"local"},{},{})), \
             patch.object(training,"receipt",side_effect=lambda _,k,replay:dict(artifact_sha256=k)), \
             patch.object(training,"compare"),patch.object(training,"archive"), \
             patch.object(training,"load",return_value={"sources":{}}),patch.object(training,"sha",return_value="id"), \
             patch.object(training,"screen",side_effect=fake_screen),patch("builtins.print"):
            report = training.development(training.P,True)
        self.assertEqual(calls,[{"base","local","repeat","paired"},{"base","paired"}])
        self.assertFalse(report["may_check_transfer"])

    def test_supervision(self):
        order = list(range(48))
        Random(SEED).shuffle(order)
        a,b = (self.arms[k] for k in ARMS)
        changes = [a[i]!=b[i] for i in order if i<32]
        self.assertEqual(changes,[False]*16+[True]*16)
        logs = [dict(step=step,case_id=a[j]["case_id"],supervised_tokens=18)
                for step,j in enumerate(order,1)]
        rec = {k:dict(step_logs=deepcopy(logs),supervised_tokens=48*18) for k in ARMS}
        compare(rec,self.arms)
        rec["paired"]["step_logs"][0]["supervised_tokens"] -= 1
        rec["paired"]["step_logs"][1]["supervised_tokens"] += 1
        with self.assertRaisesRegex(ValueError,"unequal update"):
            compare(rec,self.arms)


if __name__=="__main__":
    unittest.main()
