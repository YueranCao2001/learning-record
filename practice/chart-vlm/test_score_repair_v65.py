"""Negative tests for the read-only data curriculum and new adapter lineage."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import dev_profile_v65 as history
import score_repair_v65 as trial


class Repair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = trial.DAY/"repair-v65"
        cls.plan,cls.items,cls.ref = trial.inputs(cls.root)

    def test_history(self):
        report = history.profile()
        self.assertEqual(report["development"]["checkpoints"],51)
        self.assertEqual(report["selected"]["axis"],{5:14})
        self.assertEqual([(q["trial"],q["arm"],q["reads"]) for q in report["perfect_axis"]],
                         [("mid-v50","s264",5)])

    def test_pairs(self):
        self.assertEqual(len(trial.batches(self.items)),32)
        for i,(left,right) in enumerate(trial.batches(self.items)):
            self.assertEqual((left["chart_type"],left["tick_step"]),
                             (("bar",10),("bar",20),("line",10),("line",20))[i%4])
            self.assertEqual(left["image_sha256"],right["image_sha256"])
            self.assertNotEqual(left["point"],right["point"])
            for q in (left,right):
                self.assertEqual((q["split"],q["task"],q["value_labels"],q["view"],q["role"]),
                                 ("train","read",False,"a","original"))

    def test_reject_swapped_endpoints(self):
        rows = trial.read(trial.SOURCE)
        first,second = (rows.index(q) for q in self.items[:2])
        rows[first],rows[second] = rows[second],rows[first]
        with patch.object(trial,"read",return_value=rows),self.assertRaisesRegex(ValueError,"mismatched"):
            trial.build(self.root)

    def test_reject_holdout(self):
        rows = trial.read(trial.SOURCE)
        rows[rows.index(self.items[0])]["split"]="holdout"
        with patch.object(trial,"read",return_value=rows),self.assertRaisesRegex(ValueError,"incomplete"):
            trial.build(self.root)

    def test_no_extra_example(self):
        with self.assertRaises(ValueError):
            trial.batches(self.items[:-1])

    def test_wrong_trial(self):
        with self.assertRaises(ValueError):
            trial.plan_file(trial.CONTROL)

    def test_plan_drift(self):
        original=trial.load
        for key,value in (("initial",self.plan["parent"]),("weights",[0.7,0.3]),("previous_digest",""),
                          ("lr",1e-5),("seed",123),("previous_gate","may_open_fresh")):
            changed=dict(self.plan,**{key:value})
            with self.subTest(key=key),patch.object(trial,"load",side_effect=lambda f: changed if f==trial.PLAN else original(f)):
                with self.assertRaises(ValueError):
                    trial.inputs(self.root)

    def test_receipts(self):
        for step in ("s008","s032"):
            run=trial.receipt(self.root,step,self.plan,self.items,self.ref,True)
            self.assertEqual(run["parent"],self.plan["initial"])
            self.assertNotEqual(run["parent"],self.plan["parent"])
            self.assertEqual(run["training_cases"],2*run["steps"])

    def test_corrupt_receipt(self):
        run=trial.load(self.root/"train/s032/train-receipt.json")
        for key,value in (("ids",[]),("ce",[float("nan"),1]),("tokens",[0,1]),("loss",99)):
            changed=deepcopy(run)
            changed["step_logs"][0][key]=value
            with self.subTest(key=key),patch.object(trial,"load",return_value=changed),self.assertRaises(ValueError):
                trial.receipt(self.root,"s032",self.plan,self.items,self.ref,True)


if __name__ == "__main__":
    unittest.main()
