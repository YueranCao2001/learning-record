"""Check the paired experiment against the v19 input archive, without model outputs."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from random import Random
import unittest

from build_pair_v20 import ARMS, CELLS, all_pairs, design, prior_files, read, validate

V19 = Path(__file__).resolve().parent / "results/2026-12-17/layout-v19"


class PairDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms, cls.audit, _ = design(V19)
        cls.order = list(range(64))
        Random(608).shuffle(cls.order)

    def test_actual_training_order(self):
        repeat, pair = ([self.arms[k][i] for i in self.order] for k in ARMS)
        self.assertEqual(repeat[:32], pair[:32])
        self.assertEqual([q["case_id"] for q in repeat], [q["case_id"] for q in pair])
        self.assertEqual([q["scene"] for q in pair], list(range(1, 33))*2)
        self.assertEqual([q["value_labels"] for q in pair], [False]*32 + [True]*32)
        self.assertFalse(any(q["value_labels"] for q in repeat))
        self.assertEqual(len({q["image_path"] for q in pair}), 64)
        self.assertEqual(len({q["image_path"] for q in repeat}), 32)

    def test_ranks_and_gaps(self):
        rows = sorted((q for q in self.arms["pair"] if not q["second"]), key=lambda q: q["expected"])
        self.assertEqual([q["expected"] for q in rows], list(range(1, 33)))
        for i in range(0, 32, 4):
            block = rows[i:i+4]
            self.assertEqual({(r["chart_type"], r["tick_step"]) for r in block}, set(CELLS))
        self.assertEqual({(r["high_rank"], r["low_rank"]) for r in rows}, set(combinations(range(1, 6), 2)))
        self.assertEqual(sorted(Counter(q["source_group"] for q in rows).values()), [5, 5, 5, 5, 6, 6])
        self.assertEqual(rows[8]["operands"], [13, 4])
        self.assertEqual(rows[8]["chart_type"], "bar")

    def test_no_target_in_previous_charts_or_other_scenes(self):
        probe = read(V19/"probe/data/manifest.jsonl")
        rows = [q for q in self.arms["pair"] if not q["second"]]
        old = set()
        for path in prior_files() + [V19/"probe/data/manifest.jsonl", V19/"data/shift.jsonl"]:
            for q in read(path):
                if "values" in q:
                    old.update(all_pairs(q["values"]))
        targets = {tuple(r["operands"]) for r in rows}
        self.assertFalse(old & targets)
        self.assertFalse({r["question"] for r in rows} & {q["question"] for q in probe})
        for r in rows:
            self.assertEqual(all_pairs(r["values"]) & targets, {tuple(r["operands"])})

    def test_reject_early_label(self):
        arms = deepcopy(self.arms)
        arms["pair"][self.order[2]]["value_labels"] = True
        with self.assertRaisesRegex(ValueError, "first presentation"):
            validate(arms)

    def test_reject_changed_question_or_series(self):
        for k, value in (("question", "other"), ("values", [1, 2, 3, 4, 5])):
            arms = deepcopy(self.arms)
            arms["pair"][self.order[34]][k] = value
            with self.assertRaisesRegex(ValueError, "changed pair"):
                validate(arms)


if __name__ == "__main__":
    unittest.main()
