"""Check the four-task source join, exact text and target types without inference."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase, main

import score_balance_v59 as t


class Balance(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=t.DAY/"balance-v59"
        cls.plan,cls.data,cls.start=t.inputs(cls.root)
        cls.chunks=t.groups(cls.data,cls.root.name)

    def test_replay_uses_the_selected_v58_weights(self):
        self.assertEqual(self.start,t.load(t.DAY/"unit-v58/train/s016/train-receipt.json"))
        self.assertNotEqual(self.plan["parent"],self.plan["initial"])
        self.assertEqual(self.plan["previous_gate"],"may_check_reload")
        self.assertEqual(self.plan["previous_digest"],t.sha(t.DAY/"unit-v58/scores/transfer.json"))

    def test_id_alone_does_not_authorize_the_source(self):
        tables={name:{q["case_id"]:q for q in t.read(t.DAY/name/"data/manifest.jsonl")} for name in t.SOURCES}
        for q in self.data:
            origin=tables[q["source_trial"]][q["case_id"]]
            for k,v in origin.items():
                self.assertEqual(q[k],v)
        switched=deepcopy(self.data)
        switched[3]["source_trial"]="pairs-v49"
        with self.assertRaises(ValueError):
            t.groups(switched,self.root.name)

    def test_all_four_tasks_per_step(self):
        for a,b,c,d in self.chunks:
            self.assertEqual(a["image_sha256"],b["image_sha256"])
            self.assertEqual(a["expected"],a["labels"][a["values"].index(max(a["values"]))])
            self.assertIsNone(a["unit"])
            self.assertEqual(b["expected"],b["values"][b["point"]])
            for r in (c,d):
                self.assertEqual([r["values"][r["labels"].index(k)] for k in r["operand_labels"]],r["operands"])
                self.assertEqual(r["expected"],r["operands"][0]-r["operands"][1])

    def test_balanced_prefixes(self):
        for n in (8,32):
            self.assertEqual(Counter((r["chart_type"],r["tick_step"])for r,*_ in self.chunks[:n]),
                             {(k,v):n//4 for k in ("bar","line")for v in (10,20)})
            self.assertEqual(sum(c["expected"]<c["tick_step"] for a,b,c,d in self.chunks[:n]),n//2)

    def test_reject_unpaired_or_duplicate_sources(self):
        for index,key,value in ((0,"unit","件"),(1,"image_sha256","changed"),(2,"value_labels",True),
                                (3,"split","dev"),(3,"case_id",self.data[0]["case_id"])):
            bad=deepcopy(self.data)
            bad[index][key]=value
            with self.assertRaises(ValueError):
                t.groups(bad,self.root.name)

    def test_actual_training_receipts(self):
        for arm,n in t.STOPS[self.root.name].items():
            receipt=t.receipt(self.root,arm,self.plan,self.data,self.start,True)
            self.assertEqual(receipt["training_cases"],4*n)
            self.assertEqual(receipt["parent"],self.plan["initial"])
            self.assertEqual(receipt["trainable_parameters"],3407872)


if __name__=="__main__":
    main()
