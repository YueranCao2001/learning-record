"""Frozen control, valid read labels, unchanged pictures and rejection of silent drift."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase, main

import score_endpoints_v61 as trial


class Endpoints(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = trial.DAY/"endpoints-v61"
        cls.plan, cls.rows, cls.start = trial.inputs(cls.root)
        cls.groups = trial.groups(cls.rows, cls.root.name)
        cls.control = trial.read(trial.CONTROL/"data/manifest.jsonl")

    def test_images_and_order_are_frozen(self):
        self.assertEqual([q for batch in self.groups for q in batch[:4]], self.control)
        self.assertEqual({q["image_sha256"] for q in self.rows}, {q["image_sha256"] for q in self.control})
        self.assertEqual(len(self.groups), 32)

    def test_queries_recover_both_values(self):
        for _,_,q,_,high,low in self.groups:
            self.assertEqual([high["expected"],low["expected"]],q["operands"])
            self.assertEqual([high["point"],low["point"]],q["indices"])
            self.assertEqual([high["read_label"],low["read_label"]],q["operand_labels"])
            for r in (high,low):
                self.assertEqual(r["image_sha256"],q["image_sha256"])
                self.assertEqual(r["values"][r["point"]], r["expected"])
                self.assertEqual(r["question"],"读图回答，{}有多少{}？".format(r["read_label"],q["unit"]))

    def test_balanced_prefix(self):
        for n in (8,32):
            self.assertEqual(Counter((r["chart_type"],r["tick_step"]) for _,_,r,*_ in self.groups[:n]),
                             {(k,v): n//4 for k in ("bar","line") for v in (10,20)})

    def test_reject_corrupted_metadata(self):
        for i,k,v in [(4,"expected",0),(5,"unit",None),(5,"question","leak"),(4,"source_case","other"),
                      (5,"image_sha256","other"),(2,"split","dev"),(0,"role","other"),(3,"expected",-1)]:
            with self.subTest(field=k):
                bad=deepcopy(self.rows)
                bad[i][k]=v
                with self.assertRaises(ValueError):
                    trial.groups(bad,self.root.name)

    def test_reject_swapped_endpoints_or_control_order(self):
        for a,b in ((4,5),(0,1),(2,3)):
            bad=list(self.rows)
            bad[a],bad[b]=bad[b],bad[a]
            with self.assertRaises(ValueError):
                trial.groups(bad,self.root.name)

    def test_reject_wrong_size_or_repetition(self):
        for bad in (self.rows[:-1], self.rows[:-6]+self.rows[:6]):
            with self.assertRaises(ValueError):
                trial.groups(bad,self.root.name)

    def test_control_and_veto(self):
        self.assertEqual(self.plan["initial"], self.plan["parent"])
        self.assertEqual(self.plan["previous_digest"],trial.sha(trial.CONTROL/"scores/dev.json"))
        self.assertFalse(trial.load(trial.CONTROL/"scores/dev.json")["may_check_transfer"])
        self.assertAlmostEqual(sum(self.plan["weights"]),1.0)
        self.assertEqual(self.plan["weights"],[.2]*4+[.1]*2)

    def test_receipt_is_a_matched_run(self):
        for arm,steps in trial.STOPS[self.root.name].items():
            result=trial.receipt(self.root,arm,self.plan,self.rows,self.start,True)
            ref=trial.load(trial.CONTROL/"train"/arm/"train-receipt.json")
            for k in ("model_id","revision","weight_sha256","lora","optimizer","seed","steps",
                      "parameter_sha256_before","trainable_parameters"):
                self.assertEqual(result[k], ref[k])
            self.assertEqual(result["training_cases"],6*steps)
            for old,new in zip(ref["step_logs"],result["step_logs"],strict=True):
                self.assertEqual(new["ids"][:4],old["ids"])
                self.assertEqual(new["tokens"][:4],old["tokens"])
            self.assertEqual(result["step_logs"][0]["ce"][:4],ref["step_logs"][0]["ce"])


if __name__ == "__main__":
    main()
