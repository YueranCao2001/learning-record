"""Recompute the offset treatment and leakage checks from the original training cases."""
from collections import Counter, defaultdict
from copy import deepcopy
import unittest

from build_offset import OUT, build, disjoint, load_json
from train_unit_shift import prepare


class OffsetInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = prepare()[2]
        cls.saved = load_json(OUT / "inputs.json")
        cls.rows = build(saved=cls.saved)[2]

    def test_matched_questions_and_variants(self):
        old = self.original["train"]
        self.assertEqual(list(self.rows), list(old))
        variants, offsets = defaultdict(list), defaultdict(set)
        for key, case in self.rows.items():
            prior = old[key]
            difference = case["task"] == "difference"
            changes = {"values", "operands"} if difference else {"expected"}
            if not case["value_labels"]:
                changes |= {"image_sha256", "position"}
            else:
                self.assertEqual(case, prior)
            self.assertEqual(case.keys(), prior.keys())
            for field in case.keys() - changes:
                self.assertEqual(case[field], prior[field], (key, field))
            if not difference:
                continue
            sid = case["scene_id"]
            variants[sid].append(case["variant"])
            delta = case["operands"][0] - prior["operands"][0]
            offsets[sid].add(delta)
            self.assertEqual(delta == 0, case["value_labels"])
            self.assertEqual(case["image_sha256"] == prior["image_sha256"], delta == 0)
            expected = [n + delta if name in case["operand_labels"] else n
                        for name, n in zip(prior["labels"], prior["values"], strict=True)]
            self.assertEqual(case["values"], expected)
            for i, suffix in enumerate(("-high", "-low")):
                point = self.rows[key + suffix]
                self.assertEqual(point["image_sha256"], case["image_sha256"])
                self.assertEqual(point["expected"], case["operands"][i])
                self.assertEqual(point["expected"], old[key + suffix]["expected"] + delta)
                self.assertEqual(len(str(point["expected"])), len(str(old[key + suffix]["expected"])))
        self.assertEqual(len(variants), 16)
        for key, codes in variants.items():
            self.assertCountEqual(codes, ("00", "01", "10", "11"))
            self.assertEqual(len(offsets[key]), 1)

    def test_position_is_specific_to_each_read(self):
        for group, rows, expected in (("before", self.original["train"], (2, 2, 92)),
                                      ("after", self.rows, (2, 0, 94))):
            points = [(r["expected"], r["tick_step"]) for r in rows.values()
                      if r["task"] == "read" and not r["value_labels"]]
            bins = Counter("tick" if v % s == 0 else "midpoint" if v % s == s // 2 else "nonmidpoint"
                           for v, s in points)
            self.assertEqual(tuple(bins[k] for k in ("tick", "midpoint", "nonmidpoint")), expected)
            self.assertEqual(dict(bins), self.saved[group]["position"])

    def test_signed_neighbours_within_each_step(self):
        for step, count in ((10, 8), (20, 6)):
            values = [r["expected"] for r in self.rows.values() if r["task"] == "read"
                      and not r["value_labels"] and r["tick_step"] == step]
            self.assertEqual(len(values), 48)
            ends = Counter(v % 10 for v in values)
            self.assertEqual([ends[i] for i in (9, 1, 4, 6)], [count] * 4)
            ticks = Counter(v % step for v in values)
            self.assertEqual((ticks[step - 1], ticks[1]), (8, 8) if step == 10 else (2, 6))

    def test_reject_leaks_and_wrong_receipt(self):
        training = next(r for r in self.rows.values() if r["task"] == "difference")
        dev = next(r for r in self.original["micro"].values() if r["task"] == "difference")
        for field in ("source_group", "template_family", "question", "image_sha256", "values", "operands"):
            with self.assertRaisesRegex(ValueError, "overlap: " + field):
                disjoint([training], [dict(dev, **{field: training[field]})])
        bad = deepcopy(self.saved)
        bad["files"]["combined.jsonl"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "training manifest changed"):
            build(saved=bad)
