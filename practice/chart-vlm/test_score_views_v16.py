"""Synthetic checks for v16 paired views. No rendering, training or model calls."""
import json
import unittest

from score_transfer_v6 import parse
from score_views_v16 import MODELS,groups,summarize


def cases():
    result = []
    for scene in range(1,25):
        high,low = 40+scene,31+scene
        for flag in (False,True):
            image = str(scene)+("-b" if flag else "-a")
            for role,value in (("diff",9),("high",high),("low",low)):
                row = dict(case_id=image+"-"+role,image_sha256=image,scene=scene,value_labels=flag,
                           chart_type="bar",tick_step=20,values=[high,10,low],expected=value,unit="kg",
                           question="ask "+role,role=role,task="difference" if role=="diff" else "read",
                           answer_type="integer")
                if role=="diff":
                    row.update(operands=[high,low],indices=[0,2])
                result.append(row)
    return result


def evaluate(**overrides):
    data = {r["case_id"]:r for r in cases()}
    results = {}
    for arm in MODELS:
        predictions = {}
        for key,q in data.items():
            value = overrides.get(arm,{}).get(key,q["expected"])
            text = value if isinstance(value,str) else json.dumps(dict(answer=value,unit=q["unit"]))
            predictions[key] = dict(output=text)
        results[arm] = parse(data,predictions)
    rows = [dict(q,outputs={a:results[a][key] for a in MODELS}) for key,q in data.items()]
    return summarize(rows)


class ViewTests(unittest.TestCase):
    def test_counts_and_both_reads_diagnostic(self):
        raw = evaluate(switch={"1-a-diff":10,"2-b-diff":10,"2-b-high":41,"3-a-diff":7,
                               "3-b-diff":7})["arms"]["switch"]["raw"]
        self.assertEqual(raw["states"],dict(neither=1,axis_only=1,labels_only=1,both=21))
        self.assertEqual(raw["state_ids"]["labels_only"],[1])
        self.assertEqual(raw["axis"]["diff"]["correct"],22)
        self.assertEqual(raw["axis"]["diff"]["n"],24)
        self.assertEqual(raw["labels"]["read"]["correct"],47)
        self.assertEqual(raw["labels"]["read"]["n"],48)
        self.assertEqual(raw["labels"]["both_reads"],23)
        self.assertEqual(raw["labels"]["direct_wrong_both_reads"],["3-b-diff"])

    def test_strict_units_and_raw_are_not_repaired(self):
        result = evaluate(fixed={"1-b-diff":'{"answer":9,"unit":"m"}',"1-b-low":'{"answer":32,"unit":null}',
                                 "2-a-diff":'```json\n{"answer":9,"unit":"kg"}\n```'})
        arm = result["arms"]["fixed"]
        self.assertEqual(arm["raw"]["states"]["both"],22)
        self.assertEqual(arm["formatted"]["states"]["both"],23)
        self.assertEqual(arm["raw"]["labels"]["diff"],dict(n=24,correct=23,unit=23,valid=24,answer=24))
        self.assertEqual(arm["raw"]["labels"]["direct_wrong_both_reads"],[])
        self.assertEqual(arm["raw"]["axis"]["diff"]["valid"],23)

    def test_net_movements_preserve_one_sided_recoveries(self):
        result = evaluate(fixed={"1-a-diff":8,"1-b-diff":8,"2-b-diff":7,"5-a-diff":4,"5-b-diff":5},
                          switch={"1-a-diff":8,"3-b-diff":10,"4-a-high":5})
        comparison = result["comparisons"]["fixed_to_switch"]["raw"]
        self.assertEqual(comparison["transitions"]["neither"]["labels_only"],[1])
        self.assertEqual(comparison["transitions"]["neither"]["both"],[5])
        self.assertEqual(comparison["both"]["gained_ids"],[2,5])
        self.assertEqual(comparison["both"]["lost_ids"],[3])
        self.assertEqual(comparison["both"]["net"],1)
        self.assertEqual(comparison["labels_diff"]["gained_ids"],["1-b-diff","2-b-diff","5-b-diff"])
        self.assertEqual(comparison["axis_read"]["lost_ids"],["4-a-high"])
        self.assertEqual(result["comparisons"]["local_to_switch"]["raw"]["both"]["net"],-2)

    def test_single_sided_swap_can_hide_in_totals(self):
        diff = evaluate(local={"4-b-diff":6},switch={"4-a-diff":12})["comparisons"]["local_to_switch"]["raw"]
        self.assertEqual(diff["transitions"]["axis_only"]["labels_only"],[4])
        self.assertEqual(diff["axis_diff"]["net"],-1)
        self.assertEqual(diff["labels_diff"]["net"],1)
        self.assertEqual(diff["both"]["net"],0)

    def test_reject_misaligned_inputs(self):
        for key,bad in (("scene",2),("role","diff"),("expected",31),("value_labels",False),
                        ("case_id","1-a-diff"),("unit","m"),("image_sha256","1-a"),
                        ("values",[42,10,32]),("question","other")):
            rows = cases()
            rows[4][key] = bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                groups(rows)
        for key,bad in (("indices",[-1,2]),("operands",[44,35]),("indices",[0,1])):
            rows = cases()
            rows[3][key] = bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                groups(rows)


if __name__=="__main__":
    unittest.main()
