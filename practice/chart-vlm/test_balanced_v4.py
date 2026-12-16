"""Exercise the balanced training design and exclusion checks without a GPU or test answers."""
from collections import Counter, defaultdict
from itertools import product
from types import SimpleNamespace
import unittest

import build_balanced_v4 as data


class BalancedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.colors = ("navy", "brick")
        sources = {
            chart: [SimpleNamespace(group=f"{chart}-{i}", labels=tuple("abcde"), unit="count")
                    for i in range(3)] for chart in data.CHARTS
        }
        self.index = {s.group: s for pool in sources.values() for s in pool}
        self.training = list(data.additions(sources, self.colors))

    def test_each_stratum_covers_all_gaps(self):
        summary = data.audit_scenes(self.training, self.index, self.colors)
        self.assertEqual(summary["scenes"], 32)
        self.assertEqual(summary["low_position"], dict(midpoint=16, other=16))
        for rep, kind, color, wording, tick in product(range(2), data.CHARTS, self.colors, range(2), data.STEPS):
            answers = [r["expected"] for r in self.training
                       if (r["repeat"], r["chart_type"], r["color"], r["wording"], r["tick_step"]) ==
                       (rep, kind, color, wording, tick)]
            self.assertEqual(sorted(answers), [tick // 2 - 1, tick // 2, tick - 1, tick, 2 * tick, 3 * tick])

    def test_fixed_points_and_membership(self):
        replay = data.read(data.ORIGINAL)
        self.assertEqual(data.sha(data.ORIGINAL), data.ORIGINAL_SHA)
        self.assertEqual(Counter(r["task"] for r in replay), dict(read=32, highest=16, difference=48))
        groups = defaultdict(list)
        for row in self.training:
            groups[row["scene"]].append(row)
        for rows in groups.values():
            fixed = {k for k in range(5) if len({r["values"][k] for r in rows}) == 1}
            self.assertEqual(len(fixed), 4)
            label = rows[0]["operand_labels"][0]
            self.assertNotIn(self.index[rows[0]["source_group"]].labels.index(label), fixed)
            for name in ("image_path", "case_id", "expected"):
                self.assertEqual(len({r[name] for r in rows}), 6)
            self.assertEqual(len({r["question"] for r in rows}), 1)
        self.assertEqual(Counter(r["repeat"] for r in self.training), {0: 96, 1: 96})
        self.assertEqual(len({tuple(r["values"]) for r in self.training + replay}), 192 + 72)

    def test_correlated_question_is_rejected(self):
        self.training[1]["wording"] = 1
        with self.assertRaisesRegex(ValueError, "unbalanced design"):
            data.audit_scenes(self.training, self.index, self.colors)

    def test_nuisance_movement_is_rejected(self):
        row = self.training[-1]
        indices = self.index[row["source_group"]].labels
        # Swap two non-queried points without changing the answer or chart limits.
        a, b = [i for i, label in enumerate(indices) if label not in row["operand_labels"]][:2]
        row["values"][a], row["values"][b] = row["values"][b], row["values"][a]
        with self.assertRaisesRegex(ValueError, "fixed point drift"):
            data.audit_scenes(self.training, self.index, self.colors)

    def test_split_leakage_fails_closed(self):
        original = {**self.training[0], "image_sha256": "original"}
        other = {k: "new" for k in ("case_id", "source_group", "template_family", "question", "image_sha256")}
        other["values"] = [1, 2, 3, 4, 5]
        self.assertFalse(any(data.isolation([original], [other]).values()))
        for name in other:
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "evaluation collision"):
                data.isolation([original], [{**other, name: original[name]}])


if __name__ == "__main__":
    unittest.main()
