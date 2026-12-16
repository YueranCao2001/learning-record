"""Checks for the independent numerical realizations and veto logic."""
import unittest
from collections import Counter
from copy import deepcopy

from build_stop_v7 import design, templates
from score_stop_v7 import DATA, verify, groups, aggregate, parse, read_cases, checks, preflight, delta
import json


class MatchedPanel(unittest.TestCase):
    def test_template_and_answers(self):
        ref,_ = templates()
        cases,probes,old = design()
        self.assertEqual((len(cases),len(probes)),(48,96))
        self.assertEqual(len({tuple(r["values"]) for r in cases}),24)
        self.assertEqual(len({r["case_id"] for r in cases+probes}),144)
        for i,(prior,row) in enumerate(zip(ref*2,cases,strict=True)):
            for key in ("question","tick_step","value_labels","chart_type","color","indices","gap_kind"):
                self.assertEqual(row[key],prior[key])
            self.assertNotEqual(prior["values"],row["values"])
            high,low = (row["values"][k] for k in row["indices"])
            self.assertEqual(row["expected"],high-low)
            self.assertEqual([high,low],[p["expected"] for p in probes[2*i:2*i+2]])
            self.assertEqual(low%row["tick_step"]==0,row["lower_tick"]=="on")
        self.assertTrue(old)

    def test_counts_and_preflight(self):
        plan,adapters = preflight()
        self.assertEqual(plan["candidate"],"full")
        self.assertNotEqual(adapters["full"],adapters["rehearsed"])
        self.assertEqual(verify(DATA)["files"]["combined.jsonl"],plan["combined"])
        rows = read_cases(DATA/"manifest.jsonl")
        cells = Counter((r["lower_tick"],r["chart_type"],r["tick_step"],r["gap_kind"],r["value_labels"])
                        for r in rows.values())
        self.assertEqual((len(cells),set(cells.values())),(48,{1}))

    def test_rehearsal_cannot_replace_the_candidate(self):
        main,extra = (read_cases(DATA/name) for name in ("manifest.jsonl","probes.jsonl"))
        rows = main|extra
        truth = {k:dict(output=json.dumps(dict(answer=row["expected"],unit=row["unit"]))) for k,row in rows.items()}
        scores = parse(rows,truth)
        reference = aggregate(main,extra,scores)
        self.assertEqual(reference["all"]["annotation_pairs"],dict(total=24,both_correct=24))
        self.assertEqual(reference["all"]["difference"]["joint"],48)
        self.assertEqual(reference["all"]["probes"]["strict"],96)
        wrong = deepcopy(truth)
        wrong["stop-v7-off-01-a"]["output"] = "bad"
        failed = parse(rows,wrong)
        candidate = aggregate(main,extra,failed)
        self.assertEqual(checks(dict(base=reference,full=candidate,rehearsed=reference),"full"),
                         dict(axis=False,labels=True,probes=True))
        self.assertEqual(candidate["off"]["difference"]["direct_wrong_both_read_exact"],1)
        self.assertEqual(delta(scores,failed,main,extra)["difference"]["by_gap"]["short"]["loss"],1)


if __name__=="__main__":
    unittest.main()
