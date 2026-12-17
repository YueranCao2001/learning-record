"""Recheck real v26 evidence. New-arm fixtures only exercise the v27 diagnostic code."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import audit_digit_v27 as d


class DigitAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases,sizes,parent,scores,runs = d.archived()
        cls.sizes,cls.parent = sizes,parent
        cls.scores = dict(scores,plain=scores["axis"],digit=scores["parent"])
        cls.runs = dict(runs,plain=runs["axis"],digit=runs["parent"])
        cls.rows = [dict(q,outputs={m:cls.scores[m][i] for m in d.ARMS}) for i,q in cases.items()]
        cls.result = d.statistics(cls.rows)

    def test_coverage_and_reference(self):
        primary = self.result["primary"]
        self.assertEqual([primary[k]["n"] for k in ("parent_correct","parent_wrong")],[7,41])
        self.assertEqual(self.result["groups"]["read_total"]["correct"]["axis"],52)
        self.assertEqual(self.result["groups"]["difference_axis"]["correct"]["axis"],8)
        self.assertEqual(self.result["groups"]["difference_labels"]["correct"]["axis"],25)
        self.assertEqual(self.result["groups"]["read_labels"]["correct"]["axis"],48)
        self.assertEqual([s["n"] for s in self.result["history"].values()],[3,1,1,43])
        self.assertEqual([self.result["by_digit"][str(i)]["n"] for i in range(10)],[0,8,5,8,0,5,7,3,6,6])
        self.assertEqual(sum(q["n"] for q in self.result["by_step"].values()),48)
        gains = primary["parent_correct"]["plain_to_digit"]["gained_ids"]
        prior = self.result["groups"]["read_axis"]["changes"]["parent_to_axis"]["lost_ids"]
        self.assertEqual(gains,prior)
        self.assertEqual([q["scene"] for q in self.result["axis_reads"] if q["case_id"] in gains],[1,2,8])

    def test_realigned_counts_separate_retention_and_new_hits(self):
        rows = deepcopy(self.rows)
        hit = next(q for q in rows if q["case_id"]=="triangle-v26-01-a-l")
        hit["outputs"]["digit"] = hit["outputs"]["axis"]
        miss = next(q for q in rows if q["task"]=="read" and not q["value_labels"] and not d.correct(q,"parent"))
        miss["outputs"]["digit"] = deepcopy(miss["outputs"]["digit"])
        miss["outputs"]["digit"]["formatted"].update(observed=miss["expected"],status="correct")
        revised = d.statistics(rows)
        self.assertEqual(revised["primary"]["parent_correct"]["plain_to_digit"]["net"],2)
        self.assertEqual(revised["primary"]["parent_wrong"]["plain_to_digit"]["net"],1)
        self.assertEqual(revised["groups"]["read_axis"]["changes"]["plain_to_digit"]["net"],3)
        self.assertEqual(revised["history"]["v26_losses"]["parent_correct"]["correct"]["digit"],2)

    def test_digit_and_prefix_errors(self):
        q = deepcopy(next(q for q in self.rows if q["case_id"]=="triangle-v26-01-a-l"))
        fmt = q["outputs"]["digit"]["formatted"]
        for value,unit,reason in [(84,True,"last_digit_only"),(75,True,"prefix_changed"),
                                  (None,False,"invalid_or_wrong_unit"),(85,False,"invalid_or_wrong_unit")]:
            fmt.update(observed=value,unit_correct=unit,status="wrong_numeric" if unit else "wrong_unit")
            self.assertEqual(d.detail(q)["errors"]["digit"],reason)
        fmt["status"] = "correct"
        with self.assertRaisesRegex(ValueError,"strict score"):
            d.detail(q)

    def test_archived_checks(self):
        with patch.object(d,"DECISION","0"*64),self.assertRaisesRegex(ValueError,"input drift"):
            d.archived()
        with self.assertRaises(ValueError):
            d.statistics(self.rows[:-1])
        for g in self.result["groups"].values():
            for movement in g["changes"].values():
                cases = []
                for field in ("kept","lost","gained","missed"):
                    self.assertEqual(len(movement[field+"_ids"]),movement[field])
                    cases.extend(movement[field+"_ids"])
                self.assertEqual(len(cases),g["n"])
                self.assertEqual(len(set(cases)),g["n"])

    def test_mocked_join_and_replay(self):
        root = Path("synthetic-v27")
        dev = dict(candidate="digit",adapters=dict(parent=self.parent,
                   plain={d_key:"a"*64 for d_key in self.parent},digit={d_key:"b"*64 for d_key in self.parent}))
        original = Path.read_bytes
        trainer = SimpleNamespace(development=Mock(return_value=dev))

        def fetch(path):
            return d.encode(dev) if path==root/"scores/dev.json" else original(path)

        def route(path,cases,reference,adapter,manifest):
            if path.parent!=root/"post":
                return read_run(path,cases,reference,adapter,manifest)
            self.assertEqual(adapter,dev["adapters"][path.name])
            return self.scores[path.name],self.sizes,self.runs[path.name]

        read_run = d.read_run
        with patch.object(Path,"read_bytes",fetch),patch.object(d,"read_run",side_effect=route), \
                patch.dict("sys.modules",{"train_digit_v27":trainer}),patch("builtins.print"), \
                patch.object(d,"archive") as save:
            self.assertEqual(d.audit(root,False)["primary"],self.result["primary"])
            blobs = save.call_args.args[1]
            self.assertEqual(len(blobs["seen.jsonl"].splitlines()),192)
            self.assertIn("43 道无标注读数","".join(ET.fromstring(blobs["seen.svg"]).itertext()))
            d.audit(root,True)
            trainer.development.assert_called_with(root,True)
            save.assert_called_with(root/"scores",blobs,True)
            dev["adapters"]["digit"] = dev["adapters"]["plain"]
            with self.assertRaisesRegex(ValueError,"model identity"):
                d.report(root,dev)


if __name__=="__main__":
    unittest.main()
