"""Review both direct questions, their training-only inputs and the v50 boundary."""
import unittest
from collections import Counter
from build_mid_v50 import exclusions
import score_recall_v51 as trial


class LabelledRehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,cls.rows,cls.ref=trial.inputs(trial.PARENT.parent/"recall-v51")

    def test_initialization(self):
        self.assertEqual(self.ref["arm"],"s132")
        self.assertEqual(self.ref["artifact_sha256"],self.plan["initial"])
        self.assertNotEqual(self.plan["initial"],self.plan["parent"])
        self.assertEqual(trial.load(trial.PARENT.parent/"mid-v50/scores/transfer.json")["transfer_checks"],
                         dict(axis=True,labels=False,probes=True))

    def test_exact_pair(self):
        blocked=exclusions()
        for a,b in zip(self.rows[:64],self.rows[64:],strict=True):
            self.assertEqual(a["split"],"train")
            self.assertTrue(a["value_labels"])
            self.assertEqual(a["image_sha256"],b["image_sha256"])
            self.assertEqual(a["values"],b["values"])
            self.assertEqual(len(set(a["indices"])&set(b["indices"])),1)
            self.assertNotEqual(a["question"],b["question"])
            self.assertNotEqual(a["expected"],b["expected"])
            for q in (a,b):
                self.assertNotIn(tuple(q["operands"]),blocked)
                self.assertEqual(q["operands"],[q["values"][i] for i in q["indices"]])
                self.assertEqual(q["operand_labels"],[q["labels"][i] for i in q["indices"]])
                self.assertTrue(all(x in q["question"] for x in q["operand_labels"]))

    def test_one_epoch(self):
        ids=trial.schedule(self.rows,self.plan["seed"])
        self.assertEqual(len({r["case_id"] for r in ids}),128)
        self.assertEqual(set(Counter(r["image_sha256"] for r in ids).values()),{2})
        self.assertEqual(trial.schedule(self.rows,608),ids)


if __name__=="__main__":
    unittest.main()
