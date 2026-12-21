"""Test the v64 midpoint schedule, source provenance and visual-only receipts on CPU."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import score_center_v64 as t
from score_binding_v55 import read


class Center(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = t.DAY/"center-v64"
        cls.plan, cls.rows, cls.start = t.inputs(cls.root)
        cls.prior = t.DAY/"range-v63"
        v63 = read(cls.prior/"data/manifest.jsonl")
        cls.original = [v63[i:i+6] for i in range(0, len(v63), 6)]
        cls.batches = t.groups(cls.rows, cls.root.name)
        ruler = read(t.P/"results/2026-12-18/ruler-v35/data/manifest.jsonl")
        cls.ruler = {r["case_id"]:r for r in ruler}

    def test_frozen_reference_and_settings(self):
        ref = t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")
        self.assertEqual(ref["arm"], "s016")
        self.assertEqual(self.start, ref)
        self.assertEqual(self.plan["parent"], ref["artifact_sha256"])
        self.assertEqual(self.plan["initial"], ref["artifact_sha256"])
        prior = t.load(t.P/"range-plan-v63.json")
        for key in ("stops","steps","seed","weights","lr","trainable_parameters","epochs","training_cases"):
            self.assertEqual(self.plan[key], prior[key], key)

    def test_previous_veto(self):
        path = self.prior/"scores/regression.json"
        result = t.load(path)
        self.assertEqual(result["regression"], {"v3":True,"v4":True,"v5":False})
        self.assertIs(result["may_open_fresh"], False)
        self.assertEqual((self.plan["previous_stop"], self.plan["previous_gate"], self.plan["previous_digest"]),
                         ("regression.json","may_open_fresh",t.sha(path)))

    def test_permutation_and_exactly_eight_replaced_triplets(self):
        self.assertEqual(len(self.rows), 192)
        self.assertEqual(len({q["case_id"] for q in self.rows}), 192)
        self.assertEqual(len(self.batches), 32)
        self.assertEqual([q for batch in self.batches for q in batch], self.rows)
        changes = set()
        for pos, batch in enumerate(self.batches):
            old = (3,7,0,1,2,4,5,6)[pos//4]*4 + pos%4
            for j, (a,b) in enumerate(zip(batch,self.original[old],strict=True)):
                if a!=b:
                    changes.add((old,j))
        self.assertEqual(changes, {(i,j) for i in (*range(12,16),*range(28,32)) for j in (2,4,5)})

    def test_only_midpoint_training_images(self):
        selected = self.rows[2:48:6]
        self.assertEqual(len({q["image_sha256"] for q in selected}), 8)
        seen = {q["image_sha256"] for batch in self.original for q in batch}
        self.assertFalse(seen & {q["image_sha256"] for q in selected})
        self.assertEqual(Counter(q["role"] for q in selected), {"near":4,"far":4})
        for i,q in enumerate(selected):
            src = self.ruler[q["case_id"]]
            self.assertEqual(src["role"], "near" if i<4 else "far")
            self.assertEqual((src["split"],src["task"],src["position"],src["value_labels"]),
                             ("train","difference","midpoint",False))
            self.assertEqual(len(set(src["values"])),5)
            points = [src["values"].index(v) for v in src["operands"]]
            self.assertEqual(q,dict(src,indices=points,modality="image",source_trial="ruler-v35",
                                    source_case=src["case_id"]))
            high,low = src["operands"]
            self.assertEqual(high-low, src["expected"])
            for value in src["values"]:
                self.assertEqual(2*(value%src["tick_step"]), src["tick_step"])

    def test_original_chart_type_scale_and_gap_are_matched(self):
        old = [i*4+j for i in (3,7,0,1,2,4,5,6) for j in range(4)]
        for batch,i in zip(self.batches,old,strict=True):
            for key in ("chart_type","tick_step","expected"):
                self.assertEqual(batch[2][key],self.original[i][2][key])
        counts = Counter()
        for q in self.rows[2::6]:
            gap,tick = q["expected"],q["tick_step"]
            counts["short" if gap<tick else "long_fraction" if gap%tick else "whole"]+=1
        self.assertEqual(counts,{"whole":8,"short":12,"long_fraction":12})
        audit = t.load(self.root/"data/audit.json")
        self.assertEqual(audit["plain"],counts)
        self.assertEqual(audit["blocks"],[3,7,0,1,2,4,5,6])
        self.assertEqual(audit["replaced"],[q["case_id"] for q in self.rows[2:48:6]])

    def test_read_queries_and_labels(self):
        for _,_,q,_,high,low in self.batches:
            self.assertEqual(high["expected"]-low["expected"], q["expected"])
            for i, (r,role) in enumerate(((high,"high"),(low,"low"))):
                point = q["indices"][i]
                label = q["operand_labels"][i]
                self.assertEqual(q["values"][point],q["operands"][i])
                self.assertEqual(r,dict(q,case_id=q["case_id"]+"-"+role,role=role,task="read",
                                        point=point,read_label=label,expected=q["values"][point],
                                        question=f'读图回答，{label}有多少{q["unit"]}？'))

    def test_reject_schedule_drift(self):
        for i, changes in ((2,{"source_case":"unrelated"}),(2,{"image_sha256":"0"*64}),
                           (4,{"point":-1}),(5,{"role":"high"}),(3,{"question":"changed"}),
                           (50,{"expected":0}),(191,{"question":"changed"})):
            with self.subTest(row=i,changes=changes):
                rows = self.rows.copy()
                rows[i] = dict(rows[i],**changes)
                with self.assertRaises(ValueError):
                    t.groups(rows,self.root.name)

    def test_reject_unpermuted_or_duplicate_groups(self):
        rows = self.rows
        for task in (rows[24:48]+rows[:24]+rows[48:],rows[:6]+rows[:6]+rows[12:]):
            with self.assertRaises(ValueError):
                t.groups(task,self.root.name)

    def test_actual_receipts_and_prefix(self):
        for arm,n in (("s008",8),("s032",32)):
            rec = t.receipt(self.root,arm,self.plan,self.rows,self.start,True)
            self.assertEqual(rec["factors_before"], self.start["factors_after"])
            self.assertNotEqual(rec["factors_after"]["vision"], rec["factors_before"]["vision"])
            self.assertEqual(rec["factors_after"]["language"], rec["factors_before"]["language"])
            self.assertIs(rec["first_step_visual_gradient_check"],True)
            self.assertEqual(rec["trainable_parameters"],196608)
            self.assertEqual(rec["optimizer"]["lr"],5e-5)
            self.assertEqual(rec["training_cases"],6*n)
            self.assertEqual([step["ids"] for step in rec["step_logs"]],
                             [[q["case_id"] for q in batch] for batch in self.batches[:n]])

    def reject(self,mutate):
        path = self.root/"train/s008/train-receipt.json"
        load = t.load
        changed = deepcopy(load(path))
        mutate(changed)
        with patch.object(t,"load",side_effect=lambda f: changed if f==path else load(f)):
            with self.assertRaises(ValueError):
                t.receipt(self.root,"s008",self.plan,self.rows,self.start,True)

    def test_language_must_be_frozen(self):
        self.reject(lambda r: r["factors_after"].update(language="other"))

    def test_vision_must_change(self):
        self.reject(lambda r: r["factors_after"].update(vision=r["factors_before"]["vision"]))

    def test_gradient_check(self):
        self.reject(lambda r: r.update(first_step_visual_gradient_check=False))

    def test_wrong_parameter_count(self):
        self.reject(lambda r: r.update(trainable_parameters=3407872))

    def test_prefix_shuffle(self):
        self.reject(lambda r: r["step_logs"][0]["ids"].reverse())

    def test_control_mismatch(self):
        self.reject(lambda r: r["step_logs"][0]["tokens"].__setitem__(0,1))


if __name__=="__main__":
    main()
