"""Check the frozen paired-digit design independently of the new logits and scorer."""

from collections import Counter
import json
import re
import unittest

from audit_unit_pixels import pairs
from build_unit_shift import ROOT
from train_unit_shift import prepare


def rows(path):
    return [json.loads(line) for line in (ROOT / path).read_bytes().splitlines()]


class DigitShiftCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = prepare()[2]["micro"]
        cls.edges = list(pairs({k: r for k, r in cls.cases.items() if r["task"] == "difference"}))
        cls.targets = [(kind, a, b) for kind, a, b in cls.edges if kind != "distractor"]

    def test_two_matched_controls_and_signed_truth(self):
        controls = {(a, b) for kind, a, b in self.edges if kind == "distractor"}
        uses = Counter()
        for kind, a, b in self.targets:
            role = self.cases[a]["target_role"]
            change = 1 if kind == "widen" else -1
            for key in a, b:
                control = (key[:-1] + "0", key[:-1] + "1")
                self.assertIn(control, controls)
                uses[control] += 1
            moves = (("", change), ("-high", change if role == "high" else 0),
                     ("-low", -change if role == "low" else 0))
            for suffix, delta in moves:
                group = [self.cases[k[:-1] + d + suffix] for k in (a, b) for d in "01"]
                self.assertEqual(len({r["question"] for r in group}), 1)
                start = group[0]["expected"]
                self.assertEqual([r["expected"] for r in group], [start, start, start + delta, start + delta])
        self.assertEqual(Counter(uses.values()), {4: 8, 2: 16})

    def test_frozen_digits_and_natural_prefix_coverage(self):
        prefix = '```json\n{\n  "answer": '
        compact = '```json\n{"answer": "'
        for arm, counts, matched in (("base", [128, 14, 2], [29, 21, 32]), ("unit", [132, 11, 1], [30, 22, 32])):
            predictions = rows(f"micro/{arm}/predictions.jsonl")
            self.assertCountEqual([r["case_id"] for r in predictions], list(self.cases))
            outputs = {r["case_id"]: r["output"] for r in predictions}
            openings = Counter(re.split("[0-9]", text, 1)[0] for text in outputs.values())
            self.assertEqual(openings, dict(zip([prefix, prefix + '"', compact], counts, strict=True)))
            coverage, positions = [0, 0, 0], Counter()
            for (kind, a, b), row in zip(self.edges, rows(f"scores/{arm}-pairs.jsonl"), strict=True):
                self.assertEqual([kind, a, b], [row["kind"], *row["case_ids"]])
                role = self.cases[a]["target_role"]
                self.assertEqual(row["target_role"], role)
                fixed = "-low" if role == "high" else "-high"
                for i, suffix in enumerate(("-" + role, fixed, "")):
                    ids = (a + suffix, b + suffix)
                    values = [self.cases[q]["expected"] for q in ids]
                    self.assertEqual(values, [t[i] for t in row["truth"]])
                    if kind == "distractor":
                        continue
                    x, y = map(str, values)
                    self.assertEqual(len(x), len(y))
                    pos = len(x) - 1 if i == 1 else next(j for j in range(len(x)) if x[j] != y[j])
                    positions[i, pos] += 1
                    if i == 0 and pos == 0:
                        self.assertEqual(values, [49, 50])
                    start = prefix + x[:pos]
                    coverage[i] += all(t.startswith(start) and t[len(start):len(start) + 1].isdigit()
                                       for t in (outputs[q] for q in ids))
            self.assertEqual(coverage, matched)
            self.assertEqual(positions, {(0, 0): 2, (0, 1): 30, (1, 1): 28, (1, 2): 4, (2, 0): 16, (2, 1): 16})


if __name__ == "__main__":
    unittest.main()
