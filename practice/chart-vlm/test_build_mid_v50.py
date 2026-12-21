"""Test v6 preservation and new midpoint operands. Use --images ROOT to inspect the actual PNGs."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

import build_mid_v50 as mid


class MidpointTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = mid.original()
        _, _, series, _, _ = mid.pairs.prior()
        series.update(tuple(q["values"]) for q in mid.read(mid.TRAIN49))
        cls.history = {tuple(sorted(vs)) for vs in series}
        cls.eligible = mid.allowed(cls.old)
        cls.new = mid.design(series, cls.eligible)

    def test_frozen_v6_input(self):
        self.assertEqual(mid.sha256(mid.lines(self.old)).hexdigest(), mid.FULL)
        self.assertEqual([r["task"] for r in self.old[:128]], ["difference"]*128)
        self.assertTrue(all(not r["value_labels"] for r in self.old[:128]))
        self.assertEqual(Counter(r["task"] for r in self.old[128:]),
                         {"difference":24, "read":32, "highest":16})
        self.assertEqual(len({r["image_sha256"] for r in self.old}), 168)
        self.assertEqual(len({r["case_id"] for r in self.old + self.new}), 264)

    def test_experimental_cells(self):
        self.assertEqual(len(self.new), 64)
        self.assertEqual({q["split"] for q in self.new}, {"train"})
        self.assertTrue(all(q["task"] == "difference" and not q["value_labels"] for q in self.new))
        groups = Counter((q["tick_step"], q["chart_type"], q["expected"]//q["tick_step"]) for q in self.new)
        self.assertEqual(groups, {k:4 for k in product((10,20), ("bar","line"), (1,2,3,4))})
        self.assertEqual(Counter(q["source_group"] for q in self.new), {f"pairs-source-{i}":8 for i in range(8)})
        self.assertEqual(Counter(q["color"] for q in self.new), {c:32 for c in mid.pairs.COLORS})

    def test_points_and_questions(self):
        for q in self.new:
            step, values, labels = q["tick_step"], q["values"], q["labels"]
            self.assertEqual(len(set(values)), 5)
            self.assertTrue(0 < min(values) < max(values) < 8*step == q["top_tick"])
            self.assertEqual(q["operands"], [values[j] for j in q["indices"]])
            self.assertEqual(q["operand_labels"], [labels[j] for j in q["indices"]])
            offset = {v % step for v in q["operands"]}
            if (step, q["expected"]) == (20, 60):
                self.assertEqual(q["position"], "equal_offset")
                self.assertEqual(len(offset), 1)
                self.assertFalse(offset & {0,step//2})
            else:
                self.assertEqual(q["position"], "midpoint_operands")
                self.assertEqual(offset, {step//2})
            self.assertTrue(all(v % 5 != 0 for v in values if v not in q["operands"]))
            hi, lo = q["operands"]
            self.assertEqual(q["expected"], hi-lo)
            self.assertTrue(all(word in q["question"] for word in [*q["operand_labels"], q["unit"]]))

    def test_no_new_series_or_midpoint_exposure(self):
        sets = {tuple(sorted(q["values"])) for q in self.new}
        self.assertEqual(len(sets), 64)
        self.assertFalse(sets & self.history)
        old_pairs = mid.targets(self.old)
        recent = [q for name in ("gap-v43", "dense-v44", "pairs-v49")
                  for q in mid.read(mid.pairs.DAY/name/"data/manifest.jsonl")]
        train = old_pairs | mid.visible(recent) | mid.targets(mid.read(mid.TRAIN3))
        self.assertTrue(mid.targets(self.new) <= train)
        covered = old_pairs | mid.visible(recent) | mid.visible(mid.read(mid.pairs.DAY/"adjacent-v41/data/manifest.jsonl"))
        for step in (10,20):
            grid = set(combinations(range(8*step-step//2, 0, -step), 2))
            self.assertFalse((mid.visible(self.new) & grid) - covered)

    def test_no_v3_to_v5_operand_pair_even_among_distractors(self):
        self.assertEqual(Counter(q["position"] for q in self.new),
                         {"midpoint_operands":56, "equal_offset":8})
        blocked = mid.exclusions()
        self.assertEqual(len(blocked), 39)
        self.assertFalse(mid.visible(self.new) & blocked)
        self.assertTrue(mid.targets(self.old) & blocked)

    def test_missing_endpoint_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "no protected midpoint"):
            mid.design(self.history, {p for p in self.eligible if p[0]-p[1] != 30})


def inspect(root):
    from PIL import Image, ImageColor
    from pixels_margin_v30 import XS, scan, y_at
    data = mid.build(root, images=True)
    count = Counter()
    for q in data[200:]:
        with Image.open(root/"data"/q["image_path"]) as im:
            mid.check(im.size == mid.pairs.SIZE and im.mode == "RGB" and im.format == "PNG", "PNG")
            for x, value in zip(XS, q["values"], strict=True):
                pixel = scan([im.getpixel((x,j)) for j in range(im.height)], q["chart_type"],
                             ImageColor.getrgb(q["color"]), ImageColor.getrgb("#F9FBFF"))
                mid.check(pixel == y_at(value, q["top_tick"]), "misplaced point "+q["image_id"])
                count[q["chart_type"], value in q["operands"]] += 1
    mid.check(sum(count.values()) == 320, "missing points")
    return count


if __name__ == "__main__":
    if sys.argv[1:2] == ["--images"] and len(sys.argv) == 3:
        print(inspect(Path(sys.argv[2])))
    else:
        unittest.main()
