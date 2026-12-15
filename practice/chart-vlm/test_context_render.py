"""Offline checks of the development-only background and static-axis controls."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from build_context_dev import audit, panel


class ContextPanel(unittest.TestCase):
    def test_layout_is_fixed_across_data_variants(self):
        _, scenes, cases = panel()
        self.assertEqual({tuple(s["layout"]["size"]) for s in scenes.values()}, {(812, 524)})
        self.assertEqual(len({s["layout"]["background"] for s in scenes.values()}), 1)
        for key, scene in scenes.items():
            variants = [r for r in cases.values() if r["scene_id"] == key]
            self.assertEqual(len({r["image_sha256"] for r in variants}), 4)
            for row in variants:
                self.assertEqual(row["labels"], scene["source"]["labels"])
                self.assertEqual(row["unit"], scene["source"]["unit"])
                self.assertEqual(row["tick_step"], scene["layout"]["step"])
                self.assertEqual(row["tick_step"] * 8, scene["layout"]["top_tick"])


@unittest.skipUnless(find_spec("PIL"), "pixel checks require the rendering environment")
class ContextPixels(unittest.TestCase):
    def setUp(self):
        from PIL import Image, ImageDraw

        self.layout = SimpleNamespace(size=(48, 44), plot=(6, 10, 41, 34), background="#F8FAFC")
        self.blank = Image.new("RGB", self.layout.size, self.layout.background)
        self.axes = self.blank.copy()
        draw = ImageDraw.Draw(self.axes)
        for y in range(10, 35, 3):
            draw.line((6, y, 41, y), fill="#C3CCD1")
        draw.line((6, 10, 6, 34, 41, 34), fill="#60717E", width=2)
        self.original = self.axes.copy()
        ImageDraw.Draw(self.original).rectangle((20, 19, 25, 33), fill="#22608F")
        audit(self.blank, self.axes, self.original, self.layout)

    def test_blank_rejects_a_single_mark(self):
        self.blank.putpixel((25, 27), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "nonblank"):
            audit(self.blank, self.axes, self.original, self.layout)

    def test_static_axes_reject_data_and_margin_changes(self):
        for point in ((23, 20), (19, 6), (30, 35), (5, 16)):
            with self.subTest(point=point), self.assertRaisesRegex(ValueError, "marks or changed"):
                altered = self.axes.copy()
                altered.putpixel(point, (0, 0, 0))
                audit(self.blank, altered, self.original, self.layout)

    def test_original_must_retain_its_data(self):
        with self.assertRaisesRegex(ValueError, "source has no data"):
            audit(self.blank, self.axes, self.axes.copy(), self.layout)


if __name__ == "__main__":
    unittest.main()
