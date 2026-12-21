import unittest
from copy import deepcopy

from audit_history_v45 import P, audit, read, summarize

ROOT=P/"results/2026-12-21/project-v45"


class History(unittest.TestCase):
    def test_replay(self):
        report=audit(ROOT,True)
        self.assertEqual(len(report["trials"]),6)
        self.assertEqual(len(report["unanimous"]),8)
        self.assertEqual(len(report["any_candidate_correct"]),3)
        self.assertEqual(len(report["base_only"]),2)
        self.assertFalse(any(r["passed"] for r in report["trials"].values()))

    def test_new_correct(self):
        rows=read(ROOT/"history/slice.jsonl")
        names=list(rows[0]["answers"])
        names.remove("base")
        item=next(q for q in rows if not any(q["answers"][k]["correct"] for k in names))
        choice=deepcopy(item["answers"][names[0]])
        item["answers"][names[0]]=dict(choice,observed=item["expected"],correct=True)
        report=summarize(rows,names)
        self.assertEqual(len(report["unanimous"]),7)
        self.assertEqual(len(report["any_candidate_correct"]),4)

    def test_duplicate_case(self):
        rows=read(ROOT/"history/slice.jsonl")
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            summarize(rows[1:]+rows[1:2],["duplicate"])


if __name__=="__main__":
    unittest.main()
