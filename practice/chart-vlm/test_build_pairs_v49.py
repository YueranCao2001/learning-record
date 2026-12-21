"""Contract tests for four-view training. Pass --images ROOT for an actual PNG audit."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

import build_pairs_v49 as pairs


class TrainingPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visible, cls.blocked, cls.previous, _, _ = pairs.prior()
        cls.data = pairs.design(cls.blocked, cls.previous)
        cls.scenes = [cls.data[i:i+16] for i in range(0, len(cls.data), 16)]

    def test_cells(self):
        self.assertEqual(len(self.data), 1024)
        self.assertEqual(len({q["case_id"] for q in self.data}), 1024)
        self.assertEqual({q["split"] for q in self.data}, {"train"})
        self.assertEqual(len({q["image_path"] for q in self.data}), 256)
        self.assertEqual(len({q["unit"] for q in self.data[::16]}), 6)
        groups = Counter((q["tick_step"], q["chart_type"], q["value_labels"]) for q in self.data[::16])
        self.assertEqual(groups, {(s, k, a):4 if a else 12 for s, k, a in
                                  product((10, 20), ("line", "bar"), (False, True))})
        for step, gaps in pairs.GAPS.items():
            for kind in ("bar", "line"):
                self.assertCountEqual(gaps, [q["expected"] for q in self.data[::16]
                                             if q["tick_step"] == step and q["chart_type"] == kind])

    def test_training_order_and_ground_truth(self):
        for i in range(0, 1024, 4):
            group = self.data[i:i+4]
            q, high, low, top = group
            self.assertEqual([r["task"] for r in group], ["difference", "read", "read", "highest"])
            self.assertTrue(all(r["image_path"] == q["image_path"] for r in group))
            a, b = q["indices"]
            labels, values = q["labels"], q["values"]
            self.assertEqual(len(set(values)), 5)
            self.assertEqual(q["operands"], [values[a], values[b]])
            self.assertEqual(q["operand_labels"], [labels[a], labels[b]])
            self.assertEqual(q["expected"], values[a] - values[b])
            for j, pt in ((a, high), (b, low)):
                self.assertEqual([pt["point"],pt["read_label"],pt["expected"]], [j,labels[j],values[j]])
                self.assertIn(labels[j], pt["question"])
            self.assertEqual((top["unit"], top["answer_type"]), (None, "label"))
            self.assertEqual(top["expected"], labels[values.index(max(values))])

    def test_only_recolour_or_translate(self):
        for n, rows in enumerate(self.scenes, 1):
            a, b, c, d = rows[::4]
            self.assertTrue(all(q["scene"] == n for q in rows))
            self.assertEqual([(q["role"], q["view"]) for q in rows[::4]],
                             list(product(("original", "shifted"), ("a", "b"))))
            for view in (rows[4:8], rows[8:12], rows[12:]):
                self.assertEqual([q["question"] for q in view], [q["question"] for q in rows[:4]])
                self.assertEqual(view[0]["expected"], a["expected"])
                self.assertEqual(view[3]["expected"], rows[3]["expected"])
            for left, right in ((a,b), (c,d)):
                self.assertEqual(left["values"], right["values"])
                self.assertEqual(left["pair_id"], right["pair_id"])
                self.assertEqual((left["color"],right["color"]), pairs.COLORS)
            delta = [j-i for i,j in zip(a["values"], c["values"])]
            self.assertEqual({j for j,v in enumerate(delta) if v}, set(a["indices"]))
            self.assertEqual(len(set(delta)), 2)

    def test_target_disjointness(self):
        asked = {tuple(q["operands"]) for q in self.data[::4]}
        series = {tuple(q["values"]) for q in self.data}
        self.assertEqual(len(asked), 128)
        self.assertEqual(len(series), 128)
        self.assertFalse(asked & self.blocked)
        self.assertFalse(series & self.previous)
        self.assertLess(len(asked & self.visible), 128)
        self.assertEqual(len({p for q in self.data[::4] for p in zip(q["labels"],q["values"])}), 448)

    def test_exhausted_gap_rejected(self):
        gap = pairs.GAPS[10][0]
        blocked = {(i+gap,i) for i in range(80)}
        with self.assertRaisesRegex(ValueError, "no fresh pair"):
            pairs.allocate(blocked, Random(pairs.SEED))


def inspect_images(root):
    from PIL import Image, ImageColor
    from pixels_margin_v30 import XS, scan, y_at
    data = pairs.build(root, images=True)
    count = Counter()
    for q in data[::4]:
        with Image.open(root/"data"/q["image_path"]) as im:
            pairs.check(im.size == pairs.SIZE and im.mode == "RGB" and im.format == "PNG", "wrong PNG")
            color = ImageColor.getrgb(q["color"])
            for x, value in zip(XS, q["values"], strict=True):
                y = scan([im.getpixel((x, j)) for j in range(im.height)], q["chart_type"], color,
                         ImageColor.getrgb("#F9FBFF"))
                pairs.check(y == y_at(value, q["top_tick"]), "point moved in "+q["image_id"])
                count[q["chart_type"], q["value_labels"]] += 1
    pairs.check(sum(count.values()) == 1280, "incomplete pixel audit")
    return count


if __name__ == "__main__":
    if sys.argv[1:2] == ["--images"] and len(sys.argv) == 3:
        print(inspect_images(Path(sys.argv[2])))
    else:
        unittest.main()