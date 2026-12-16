"""Standard-library checks for v12 transfer inputs, independent of training and inference."""
from collections import Counter
from itertools import product
import unittest

from build_panel_v12 import design, exclude_seen, historical_pairs, history
from build_transfer_v6 import catalog, rank_order
from build_triangle_v11 import design as previous, read


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [dict(r, image_sha256=r["image_id"]) for r in design()]
        cls.old = [r for path in history() for r in read(path)]

    def test_balance_and_views(self):
        rows = self.rows
        self.assertEqual(len(rows), 192)
        self.assertEqual(len({r["case_id"] for r in rows}), 192)
        self.assertEqual(Counter(r["image_id"] for r in rows),
                         {f"triangle-v12-{i:02d}-{view}": 6 for i in range(1, 17) for view in "ab"})
        cells = Counter((r["chart_type"], r["tick_step"], r["value_labels"]) for r in rows[::6])
        self.assertEqual(cells, {k:4 for k in product(("bar", "line"), (10, 20), (False, True))})
        for i in range(0, len(rows), 12):
            left, right = rows[i:i+6], rows[i+6:i+12]
            for a, b in zip(left, right, strict=True):
                self.assertFalse(a["value_labels"])
                self.assertTrue(b["value_labels"])
                for k in ("pair_id", "question", "values", "chart_type", "color", "expected", "tick_step"):
                    self.assertEqual(a[k], b[k])

    def test_point_bindings(self):
        names = catalog()
        for i in range(0, len(self.rows), 6):
            group = self.rows[i:i+6]
            self.assertEqual([r["role"] for r in group], ["hl", "hm", "ml", "h", "m", "l"])
            h, m, l = group[0]["triplet"]
            self.assertGreater(h, m)
            self.assertGreater(m, l)
            self.assertEqual([r["expected"] for r in group], [h-l, h-m, m-l, h, m, l])
            for r in group:
                self.assertEqual(r["case_id"], r["image_id"] + "-" + r["role"])
                axis = names[r["source_group"]][2]
                if r["task"] == "read":
                    self.assertEqual(r["values"][axis.index(r["read_label"])], r["expected"])
                else:
                    self.assertEqual([r["values"][axis.index(k)] for k in r["operand_labels"]], r["operands"])

    def test_same_questions_new_values(self):
        short = 0
        for before, now in zip(previous(), self.rows, strict=True):
            self.assertEqual(before["question"], now["question"])
            self.assertEqual(rank_order(before), rank_order(now))
            self.assertTrue(all(a != b for a, b in zip(before["values"], now["values"], strict=True)))
            if now["task"] == "difference":
                self.assertEqual(now["expected"], before["expected"])
                short += now["expected"] < now["tick_step"]
        self.assertEqual(short, 76)

    def test_history_and_collisions(self):
        self.assertEqual(exclude_seen(self.rows, self.old),
                         dict(historical_pairs=883, new_pairs=48, new_series=16))
        for k in ("operands", "values", "image_sha256"):
            with self.subTest(field=k), self.assertRaises(ValueError):
                record = dict(task="read" if k == "values" else "difference", expected=8)
                record[k] = self.rows[0][k]
                exclude_seen(self.rows, [record])

    def test_legacy_operand_encodings(self):
        inputs = [dict(operands=[1, 4]), dict(task="operand_high", image_sha256="x", expected=17),
                  dict(task="operand_low", image_sha256="x", expected=12),
                  dict(values=[10, 20, 30], expected=10)]
        self.assertEqual(historical_pairs(inputs), {(4, 1), (17, 12), (20, 10), (30, 20)})


if __name__ == "__main__":
    unittest.main()
