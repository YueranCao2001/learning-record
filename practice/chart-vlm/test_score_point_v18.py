"""Unit tests of paired movement, missing values and metadata isolation."""
import json
from random import Random
import unittest

from score_point_v18 import MODELS, OFFSETS, SCENES, groups, summarize
from score_transfer_v6 import parse


def cases():
    rows = []
    for scene in SCENES:
        moving = "high" if scene % 2 else "low"
        for offset in OFFSETS:
            gap = 6 + scene + offset
            high = 90 + 3 * scene + (offset if moving == "high" else 0)
            low = high - gap
            image = f"{scene}-{offset}"
            for role, value in (("diff", gap), ("high", high), ("low", low)):
                q = dict(case_id=image+"-"+role, image_sha256=image, scene=scene, gap=gap, offset=offset,
                         moving=moving, value_labels=False, chart_type="bar", tick_step=20, top_tick=160,
                         values=[high, 20, low, 10, 55], unit="kg", answer_type="integer", expected=value,
                         question="ask "+role, task="difference" if role=="diff" else "read",
                         role=role, source_group="example", color="blue")
                if role == "diff":
                    q.update(indices=[0, 2], operands=[high, low], operand_labels=["A", "B"])
                else:
                    q["read_label"] = "A" if role == "high" else "B"
                rows.append(q)
    return rows


def evaluate(**overrides):
    data = {r["case_id"]: r for r in cases()}
    results = {}
    for arm in MODELS:
        predictions = {}
        for key, q in data.items():
            value = overrides.get(arm, {}).get(key, q["expected"])
            text = value if isinstance(value, str) else json.dumps(dict(answer=value, unit=q["unit"]))
            predictions[key] = dict(output=text)
        results[arm] = parse(data, predictions)
    rows = [dict(q, outputs={a: results[a][key] for a in MODELS}) for key, q in data.items()]
    Random(18).shuffle(rows)
    return summarize(rows)


class PointTests(unittest.TestCase):
    def test_signed_direction_and_absolute_level(self):
        # Scene 1 moves up, scene 2 moves down. Both track a step from the wrong level.
        r = evaluate(point={"1-0-high":90, "1-1-high":91, "2-0-low":91, "2-1-low":90,
                            "3-1-high":103, "4-1-low":94, "5-1-high":105})["arms"]["point"]["raw"]
        s = r["step1"]["moving"]
        self.assertEqual(s["exact"]["count"], 11)
        self.assertEqual(s["delta_only_ids"], [1, 2])
        self.assertEqual(s["direction"]["count"], 14)
        self.assertEqual(s["changed"]["count"], 15)
        self.assertEqual(r["step5"]["moving"]["exact"]["count"], 14)
        self.assertEqual(r["offsets"]["0"]["moving"]["mae"], 6 / 16)
        self.assertEqual(r["offsets"]["0"]["moving"]["bias"], 0)

    def test_stationary_and_joint(self):
        r = evaluate(point={"1-0-low":80, "1-1-low":80, "2-5-high":98,
                            "3-1-diff":11})["arms"]["point"]["raw"]
        step = r["step1"]
        self.assertEqual(step["stationary"]["delta_only_ids"], [1])
        self.assertEqual(step["stationary"]["direction"]["count"], 16)
        self.assertEqual(step["both_reads"]["count"], 15)
        self.assertEqual(step["joint"]["count"], 14)
        self.assertEqual(r["offsets"]["1"]["direct_wrong_both_reads"], [3])
        self.assertEqual(r["step5"]["stationary"]["changed"]["count"], 2)

    def test_invalid_values_do_not_count_as_stability(self):
        r = evaluate(point={"1-0-low":'{"answer":86,"unit":"other"}',
                            "2-1-high":"bad", "1-1-high":'\x60\x60\x60json\n{"answer":94,"unit":"kg"}\n\x60\x60\x60'})
        raw, formatted = (r["arms"]["point"][k] for k in ("raw", "formatted"))
        self.assertEqual(raw["step1"]["stationary"]["invalid_ids"], [1, 2])
        self.assertEqual(raw["step1"]["stationary"]["direction"]["count"], 14)
        self.assertEqual(raw["step1"]["moving"]["invalid_ids"], [1])
        self.assertEqual(formatted["step1"]["moving"]["exact"]["count"], 16)
        self.assertEqual(raw["offsets"]["1"]["moving"]["usable"], 15)
        self.assertEqual(raw["offsets"]["1"]["moving"]["mae"], 0)
        empty = evaluate(point={f"{i}-0-diff":"bad" for i in SCENES})
        self.assertIsNone(empty["arms"]["point"]["raw"]["offsets"]["0"]["direct"]["mae"])

    def test_opposite_changes_despite_equal_counts(self):
        r = evaluate(difference={"2-1-low":90}, point={"3-1-high":90})
        diff = r["comparisons"]["difference_to_point"]["raw"]["step1_moving_exact"]
        self.assertEqual(diff["net"], 0)
        self.assertEqual(diff["gained_ids"], [2])
        self.assertEqual(diff["lost_ids"], [3])

    def test_reject_corrupt_panels(self):
        for idx, key, bad in ((0, "scene", 2), (1, "role", "low"), (0, "moving", "low"),
                              (3, "gap", 9), (0, "indices", [-1, 2]), (6, "indices", [2, 0]),
                              (7, "read_label", "B"), (11, "top_tick", 190), (1, "offset", False),
                              (6, "question", "new"), (4, "expected", 112), (6, "value_labels", 1),
                              (5, "image_sha256", "1-5"), (5, "case_id", "1-1-diff")):
            rows = cases()
            rows[idx][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                groups(rows)
        rows = cases()
        for q in rows[3:6]:
            q["values"][1] += 1
        with self.assertRaisesRegex(ValueError, "intervention"):
            groups(rows)


if __name__ == "__main__":
    unittest.main()
