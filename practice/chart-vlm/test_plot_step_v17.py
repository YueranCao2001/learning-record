import json
from unittest import TestCase, main
from xml.etree import ElementTree as ET
from plot_step_v17 import pair, render
from score_step_v17 import MODELS, summarize
from score_transfer_v6 import parse
from test_score_step_v17 import cases


class PlotChecks(TestCase):
    def test_status_and_delta_are_distinct(self):
        wrong = dict(status="wrong_numeric",observed=8,unit_correct=True)
        self.assertEqual(pair(wrong,dict(wrong,observed=9)),"step")
        self.assertEqual(pair(wrong,dict(wrong,observed=9,unit_correct=False)),"invalid")
        self.assertEqual(pair(wrong,wrong),"same")
        self.assertEqual(pair(wrong,dict(wrong,observed=7)),"other")

    def test_full_grid_and_stale_summary(self):
        data = {r["case_id"]:r for r in cases()}
        preds = {k:dict(output=json.dumps(dict(answer=r["expected"],unit=r["unit"]))) for k,r in data.items()}
        scores = parse(data,preds)
        rows = [dict(q,outputs={a:scores[k] for a in MODELS}) for k,q in data.items()]
        result = summarize(rows)
        tree = ET.fromstring(render(rows,result))
        text = list(tree.itertext())
        self.assertEqual(text.count("9 → 10"),72)
        self.assertEqual(text.count("12/12"),12)
        result["arms"]["paired"]["raw"]["axis"]["direct"]["exact"]["count"] -= 1
        with self.assertRaises(ValueError):
            render(rows,result)


if __name__=="__main__":
    main()
