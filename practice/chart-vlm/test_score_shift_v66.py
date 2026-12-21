"""Guard the frozen shift experiment against changing inputs, weighting and candidate lineage."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

import compare_shift_v66 as compare
import score_shift_v66 as train


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = train.DAY/"shift-v66"
        cls.plan,cls.rows,cls.start = train.inputs(cls.root)

    def test_balanced_update(self):
        self.assertAlmostEqual(train.weighted([1]*9),1)
        self.assertAlmostEqual(train.weighted([0,0,1]*3),0.5)
        self.assertAlmostEqual(train.weighted([1,1,0]*3),0.5)
        self.assertAlmostEqual(train.weighted([0]*6+[1]*3),0.4)
        with self.assertRaises(ValueError):
            train.weighted([1]*10)

    def test_partitions(self):
        groups=train.batches(self.rows)
        self.assertEqual(len(groups),32)
        self.assertEqual(len({g[0]["scene"] for g in groups}),32)
        self.assertEqual(sum(g[0]["value_labels"] for g in groups),8)
        for group in groups:
            self.assertEqual([q["view"] for q in group[::3]],list(train.VIEWS))
            self.assertEqual([q["expected"] for q in group[:3]],[q["expected"] for q in group[3:6]])
            self.assertEqual(group[6]["expected"]-group[3]["expected"],group[7]["expected"]-group[4]["expected"])

    def test_no_partial_or_repeated_batch(self):
        for rows in (self.rows[:-1],self.rows+[self.rows[-1]],self.rows[:-1]+[self.rows[0]]):
            with self.assertRaises(ValueError):
                train.batches(rows)

    def test_wrong_direction_or_data_split(self):
        for i,field,val in [(0,"split","dev"),(1,"scene",99),(2,"role","low"),(3,"view","shift"),
                            (7,"expected",0),(8,"expected",0),(5,"tick_step",99)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                rows=self.rows.copy()
                rows[i]=dict(rows[i],**{field:val})
                train.batches(rows)

    def test_unchanged_shift_rejected(self):
        rows=deepcopy(self.rows)
        for i in (6,7):
            rows[i]["expected"]=rows[i-3]["expected"]
        with self.assertRaises(ValueError):
            train.batches(rows)

    def test_plan_drift(self):
        reader=train.load
        for key,value in (("previous_digest",""),("selection","changed"),("gates",[]),
                          ("initial",self.plan["parent"]),("weights",[1/9]*9),("lr",1e-5)):
            changed=dict(self.plan,**{key:value})
            with self.subTest(key=key),patch.object(train,"load",side_effect=lambda f: changed if f==train.PLAN else reader(f)):
                with self.assertRaises(ValueError):
                    train.inputs(self.root)

    def test_receipt_control(self):
        for arm,n in train.STOPS[self.root.name].items():
            run=train.receipt(self.root,arm,self.plan,self.rows,self.start,True)
            self.assertEqual(run["parent"],self.plan["initial"])
            self.assertEqual(run["training_cases"],n*9)
            self.assertNotEqual(run["parent"],self.plan["parent"])

    def test_corrupt_receipt(self):
        run=train.load(self.root/"train/s032/train-receipt.json")
        for field,value in (("tokens",[1]*8),("ce",[math.nan]*9),("ids",[]),("loss",float("nan"))):
            data=deepcopy(run)
            data["step_logs"][0][field]=value
            with self.subTest(field=field),patch.object(train,"load",return_value=data),self.assertRaises(ValueError):
                train.receipt(self.root,"s032",self.plan,self.rows,self.start,True)

    def test_diagnostic_no_model_change(self):
        scenes=compare.read(compare.FIXTURE.parent/"text/parent/study.jsonl")
        result=compare.compare(scenes,scenes)
        self.assertEqual(result["before"],result["after"])
        for view in result["direct_changes"].values():
            self.assertEqual(view,dict(gained=[],lost=[]))
        with self.assertRaises(ValueError):
            compare.compare(scenes,scenes[::-1])
        with self.assertRaises(ValueError):
            compare.compare(scenes,scenes[:-1])


if __name__=="__main__":
    unittest.main()
