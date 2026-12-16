"""Boundary, intervention and provenance tests. No model files required."""
from copy import deepcopy
import unittest

from build_motion_v5 import verify
from score_motion_v5 import check_inputs, pick, report_blocks, trace, DAY

ROOT = DAY/"motion-v5"


class MovementTests(unittest.TestCase):
    def test_training_layout(self):
        _, rows = check_inputs(ROOT)
        stats = verify(rows)
        self.assertEqual(stats["endpoints"], {"low":20, "high":20})
        self.assertEqual(stats["label_orders"], 63)
        self.assertEqual(len({row["question"] for row in rows[:160]}), 40)
        for key in ("target", "expected", "question", "image_sha256"):
            corrupted = deepcopy(rows)
            if key=="question":
                corrupted[0][key] = "changed"
            elif key=="image_sha256":
                corrupted[0][key] = rows[1][key]
            else:
                corrupted[0][key] += 1
            with self.assertRaises(ValueError):
                verify(corrupted)
        corrupted = deepcopy(rows)
        corrupted[1]["values"][rows[0]["indices"][0]] += 1
        with self.assertRaisesRegex(ValueError,"chart drift"):
            verify(corrupted)

    def test_stable_but_wrong(self):
        blocks, predictions = {"only":{}}, {}
        for a in (0,1):
            for b in (0,1):
                key = f"{a}{b}"
                blocks["only"][a,b]=dict(case_id=key, expected=10*(1+a), tick=10, unit="m")
                predictions[key] = dict(output='{"answer":'+str(11+10*a)+',"unit":"m"}')
        s = report_blocks(blocks,predictions)["summary"]
        self.assertEqual((s["target_change"],s["target_both"]),(2,0))
        self.assertEqual((s["neighbour_stable"],s["neighbour_both"],s["neighbour_stable_wrong"]),(2,0,2))
        for record in predictions.values():
            record["output"] = "?"
        s = report_blocks(blocks,predictions)["summary"]
        self.assertEqual((s["neighbour_stable"],s["target_change"],s["correct"]),(0,0,0))

    def test_same_inputs_across_checkpoints(self):
        reports = trace(ROOT)
        self.assertEqual([r["summary"]["target_both"] for r in reports.values()], [22,17,4,4])
        self.assertEqual([r["summary"]["correct"] for r in reports.values()], [46,41,23,23])
        self.assertEqual(reports["read"]["summary"]["neighbour_stable_wrong"], 11)

    def test_selection_requires_all_conditions(self):
        result = dict(original=dict(dev_ranking=["a"], checks={"a":{"eligible":True}}),
                      protection={"a":dict(schema=23,highest=4),"base":dict(highest=4)})
        evidence = {"a":dict(summary=dict(target_both=5,correct=24))}
        self.assertEqual(pick(result,evidence),"a")
        for table,key,value in ((result["original"]["checks"]["a"],"eligible",False),
                                (result["protection"]["a"],"schema",22),
                                (result["protection"]["a"],"highest",3),
                                (evidence["a"]["summary"],"correct",23),
                                (evidence["a"]["summary"],"target_both",4)):
            old=table[key]
            table[key]=value
            self.assertIsNone(pick(result,evidence))
            table[key]=old


if __name__=="__main__":
    unittest.main()
