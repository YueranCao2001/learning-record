"""Check optics-only updates on the wider gap training schedule, without running a model."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import score_range_v63 as t
from score_binding_v55 import read


class Range(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = t.DAY/"range-v63"
        cls.plan,cls.rows,cls.start = t.inputs(cls.root)

    def test_exactly_twelve_triplets_are_replaced(self):
        old=t.control.training_sequence(t.CONTROL)
        diff={i for i,(a,b) in enumerate(zip(old,self.rows,strict=True)) if a!=b}
        self.assertEqual(diff,{6*i+j for i in range(12) for j in (2,4,5)})
        self.assertTrue(all(old[i]["chart_type"]==self.rows[i]["chart_type"] and
                            old[i]["tick_step"]==self.rows[i]["tick_step"] for i in diff))
        self.assertEqual(self.plan["initial"],self.start["artifact_sha256"])
        self.assertEqual(self.plan["weights"],t.load(t.P/"optics-plan-v62.json")["weights"])

    def test_three_distinct_scenes_of_each_type(self):
        from collections import Counter
        source={q["case_id"]:q for q in read(t.SOURCE)}
        selected=self.rows[2:72:6]
        self.assertEqual(len({q["scene"] for q in selected}),12)
        self.assertEqual(Counter((q["chart_type"],q["tick_step"]) for q in selected),
                         {(kind,k):3 for kind in ("bar","line") for k in (10,20)})
        for q in selected:
            raw=source[q["case_id"]]
            self.assertEqual(q,dict(raw,modality="image",source_case=raw["case_id"],source_trial="pairs-v49"))
            self.assertEqual(q["split"],"train")
            self.assertFalse(q["value_labels"])
            self.assertGreater(q["expected"],q["tick_step"])
            self.assertNotEqual(q["expected"]%q["tick_step"],0)

    def test_read_queries(self):
        for _,_,q,_,hi,lo in t.groups(self.rows,self.root.name):
            self.assertEqual([hi["point"],lo["point"]],q["indices"])
            self.assertEqual([hi["expected"],lo["expected"]],q["operands"])
            self.assertEqual({hi["image_sha256"],lo["image_sha256"]},{q["image_sha256"]})
            self.assertEqual(hi["expected"]-lo["expected"],q["expected"])

    def test_reject_reintroduced_old_pair_or_changed_control(self):
        for index in (2,4,5,75,111):
            bad=deepcopy(self.rows)
            bad[index]["question"]="changed"
            with self.assertRaisesRegex(ValueError,"schedule"):
                t.groups(bad,self.root.name)

    def test_previous_veto(self):
        prior=t.CONTROL/"scores"/self.plan["previous_stop"]
        self.assertFalse(t.load(prior)[self.plan["previous_gate"]])
        self.assertEqual(t.sha(prior),self.plan["previous_digest"])

    def test_actual_receipts(self):
        for k in self.plan["arms"]:
            rec=t.receipt(self.root,k,self.plan,self.rows,self.start,True)
            self.assertEqual(rec["factors_before"],self.start["factors_after"])
            self.assertNotEqual(rec["factors_after"]["vision"], rec["factors_before"]["vision"])
            self.assertEqual(rec["factors_after"]["language"], t.vision.PARENT_PARAMETERS)
            self.assertEqual(rec["trainable_parameters"],196608)
            self.assertEqual(rec["optimizer"]["lr"],5e-5)
            self.assertEqual(rec["training_cases"],6*rec["steps"])

    def reject(self,mutate):
        folder=self.root/"train/s008/train-receipt.json"
        load=t.load
        modified=deepcopy(load(folder))
        mutate(modified)
        with patch.object(t,"load",side_effect=lambda f: modified if f==folder else load(f)):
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
        self.reject(lambda r: r["step_logs"][0]["tokens"].__setitem__(2,1))


if __name__ == "__main__":
    main()
