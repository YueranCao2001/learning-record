"""Integrity checks for category-versus-quantity supervision and paired text diagnostics."""
from copy import deepcopy
from collections import Counter
from unittest import TestCase, main

import score_unit_v58 as s
import study_binding_v55 as study


class UnitControls(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=s.DAY/"unit-v58"
        cls.plan,cls.rows,cls.ref=s.inputs(cls.path)
        cls.steps=s.groups(cls.rows,cls.path.name)

    def test_parent_is_a_reference_not_the_actual_start(self):
        init=s.load(s.DAY/"replay-v57/train/s032/train-receipt.json")
        self.assertEqual(self.ref,init)
        self.assertNotEqual(self.plan["parent"],init["artifact_sha256"])
        self.assertEqual(self.plan["initial"],init["artifact_sha256"])
        self.assertEqual(self.plan["previous_digest"],s.sha(s.DAY/"replay-v57/scores/regression.json"))

    def test_strata(self):
        for n in (4,16):
            self.assertEqual(len(set(q["image_sha256"] for q,b in self.steps[:n])),n)
            self.assertEqual(Counter((q["chart_type"],q["tick_step"])for q,b in self.steps[:n]),
                             {(kind,tick):n//4 for kind in ("bar","line") for tick in (10,20)})

    def test_exact_replay_of_original_questions(self):
        source={q["case_id"]:q for q in s.read(s.SOURCE)}
        for q in self.rows:
            self.assertEqual(q,dict(source[q["case_id"]],modality="image",source_case=q["case_id"]))

    def test_incorrect_units_rejected(self):
        for index,unit in ((0,"件"),(0,"null"),(1,None)):
            data=deepcopy(self.rows)
            data[index]["unit"]=unit
            with self.assertRaises(ValueError):
                s.groups(data,self.path.name)

    def test_misaligned_image_rejected(self):
        data=deepcopy(self.rows)
        data[0]["image_sha256"]=data[-1]["image_sha256"]
        with self.assertRaises(ValueError):
            s.groups(data,self.path.name)

    def test_receipts(self):
        for arm,steps in s.STOPS[self.path.name].items():
            rec=s.receipt(self.path,arm,self.plan,self.rows,self.ref,True)
            self.assertEqual(rec["training_cases"],2*steps)
            self.assertEqual(rec["parameter_sha256_before"],self.ref["parameter_sha256_after"])

    def test_study_matched_to_reference(self):
        root=s.DAY/"replay-v57/study"
        report=s.load(root/"summary.json")
        study.score(root,True)
        self.assertEqual(list(report),list(study.ARMS))
        for arm,rec in report.items():
            self.assertEqual(rec["correct"],report["v48"]["correct"]+len(rec["gained"])-len(rec["lost"]))
            self.assertLessEqual(rec["outside"]+rec["correct"],32)


if __name__=="__main__":
    main()
