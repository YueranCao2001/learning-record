"""Synthetic tests of the v17 gap comparison. No model or image dependencies."""
import json
from random import Random
import unittest

from score_step_v17 import MODELS, groups, summarize
from score_transfer_v6 import parse


def cases():
    rows = []
    for scene in range(1, 13):
        moving = "high" if scene % 2 else "low"
        for flag in (False, True):
            for gap in (9, 10):
                h = 100 + 3 * scene + int(gap == 10 and moving == "high")
                low = h - gap
                image = f"{scene}-{'b' if flag else 'a'}-{gap}"
                for role, value in (("diff", gap), ("high", h), ("low", low)):
                    q = dict(case_id=image + "-" + role, image_sha256=image, scene=scene, gap=gap,
                             moving=moving, value_labels=flag, chart_type="bar", tick_step=20,
                             values=[h, 20, low], unit="kg", answer_type="integer", expected=value,
                             question="ask " + role, task="difference" if role=="diff" else "read",
                             role=role)
                    if role == "diff":
                        q.update(indices=[0, 2], operands=[h, low], operand_labels=["A", "B"])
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
    Random(17).shuffle(rows)
    return summarize(rows)


class StepTests(unittest.TestCase):
    def test_delta_without_correct_level(self):
        s = evaluate(paired={"1-a-9-diff":8, "1-a-10-diff":9, "2-b-9-diff":10,
                             "2-b-10-diff":9})["arms"]["paired"]["raw"]
        self.assertEqual(s["all_four"]["count"], 10)
        self.assertEqual(s["axis"]["diff"]["correct"], 22)
        self.assertEqual(s["axis"]["direct"]["exact"]["count"], 11)
        self.assertEqual(s["axis"]["direct"]["delta"]["count"], 12)
        self.assertEqual(s["axis"]["direct"]["delta_only_ids"], [1])
        self.assertEqual(s["labels"]["direct"]["delta"]["count"], 11)
        self.assertEqual(s["labels"]["gap9"]["count"], 11)
        self.assertEqual(s["labels"]["gap10"]["count"], 11)
        self.assertEqual(s["axis"]["direct_wrong_both_reads"], ["1-a-9-diff", "1-a-10-diff"])

    def test_moving_high_moving_low_and_stationary(self):
        s = evaluate(paired={"1-a-9-high":100, "1-a-10-high":101, "2-a-9-low":100, "2-a-10-low":99,
                             "2-a-9-high":111, "2-a-10-high":111, "3-a-10-high":108, "2-a-9-diff":8})
        v = s["arms"]["paired"]["raw"]["axis"]
        self.assertEqual(v["moving"]["delta_only_ids"], [1, 2])
        self.assertEqual(v["moving"]["delta"]["count"], 11)
        self.assertEqual(v["moving"]["exact"]["count"], 9)
        self.assertEqual(v["stationary"]["delta_only_ids"], [2])
        self.assertEqual(v["stationary"]["delta"]["count"], 12)
        self.assertEqual(v["both_reads"], 19)
        self.assertEqual(v["direct_wrong_both_reads"], [])

    def test_strict_usage_and_formatted_sanity(self):
        result = evaluate(repeat={"1-a-9-diff":'{"answer":9,"unit":"m"}',
                                  "2-a-9-diff":'\x60\x60\x60json\n{"answer":9,"unit":"kg"}\n\x60\x60\x60',
                                  "3-a-9-low":"not json"})
        arm = result["arms"]["repeat"]
        self.assertEqual(arm["raw"]["all_four"]["count"], 10)
        self.assertEqual(arm["formatted"]["all_four"]["count"], 11)
        self.assertEqual(arm["raw"]["axis"]["direct"]["invalid_ids"], [1, 2])
        self.assertEqual(arm["raw"]["axis"]["stationary"]["invalid_ids"], [3])
        self.assertEqual(arm["raw"]["axis"]["read"]["valid"], 47)

    def test_opposite_changes_survive_equal_totals(self):
        s = evaluate(repeat={"2-a-10-diff":9}, paired={"3-b-9-diff":10})
        diff = s["comparisons"]["repeat_to_paired"]["raw"]
        self.assertEqual(diff["all_four"]["gained_ids"], [2])
        self.assertEqual(diff["all_four"]["lost_ids"], [3])
        self.assertEqual(diff["all_four"]["net"], 0)
        self.assertEqual(diff["axis_diff"]["gained_ids"], ["2-a-10-diff"])
        self.assertEqual(diff["labels_direct_delta"]["lost_ids"], [3])

    def test_reject_corrupt_panels(self):
        for idx, key, bad in ((0, "scene", 2), (1, "role", "low"), (0, "moving", "low"),
                              (3, "gap", 9), (0, "indices", [-1, 2]), (6, "indices", [2, 0]),
                              (7, "read_label", "B"), (11, "top_tick", 190),
                              (6, "question", "new"), (4, "expected", 112), (6, "value_labels", 1),
                              (5, "image_sha256", "1-b-9"), (5, "case_id", "1-b-9-diff")):
            rows = cases()
            rows[idx][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                groups(rows)
        rows = cases()
        for q in rows[:12]:
            if q["gap"] == 10:
                q["values"][1] += 1
        with self.assertRaisesRegex(ValueError, "intervention"):
            groups(rows)


if __name__ == "__main__":
    unittest.main()
