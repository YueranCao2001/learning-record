"""Tests of ink localization on small synthetic chart fixtures."""
import unittest
from pathlib import Path
from unittest.mock import patch

from pixel_step_v17 import check_pair, verify_pixels


def fixture(kind, moving, labelled):
    from PIL import Image, ImageDraw

    images, rows = {}, []
    ink = "#184F79"
    for gap in (9, 10):
        high = 172 + (gap-9 if moving == "high" else 0)
        values = [high, 38, 114, 90, high-gap]
        row = dict(task="difference", scene=1, indices=[0, 4], color=ink, moving=moving, chart_type=kind,
                   question="test", tick_step=20, values=values, image_path=str(gap), value_labels=labelled, gap=gap)
        rows.append(row)
        image = Image.new("RGB", (752, 480), "white")
        draw = ImageDraw.Draw(image)
        points = [(x, 392-round(v*1.36)) for x, v in zip((157, 278, 400, 522, 643), values)]
        if kind == "line":
            draw.line(points, fill=ink, width=5)
        for x, y in points:
            if kind == "bar":
                draw.rectangle((x-32, y, x+32, 391), fill=ink)
            else:
                draw.ellipse((x-7, y-7, x+7, y+7), fill=ink, outline="white")
            if labelled:
                draw.rectangle((x-12, y-20, x+12, y-10), fill="black")
        images[Path(str(gap))] = image
    return images, rows


class PixelTest(unittest.TestCase):
    def test_duplicate_or_missing_scene(self):
        with self.assertRaisesRegex(ValueError, "scene grid"):
            verify_pixels(Path(), {"paired": []})

    def test_one_pixel_and_two_pixel_shifts(self):
        for kind in ("line", "bar"):
            for moving in ("high", "low"):
                for labelled in (True, False):
                    images, rows = fixture(kind, moving, labelled)
                    with self.subTest(kind=kind, moving=moving, labelled=labelled), patch(
                            "PIL.Image.open", side_effect=images.__getitem__):
                        y1, y2 = check_pair(Path(), *rows, labelled)
                        self.assertIn(y2-y1, (-1, -2) if moving == "high" else (1, 2))

    def test_changed_title(self):
        images, rows = fixture("line", "low", True)
        images[Path("10")].putpixel((451, 40), (77, 40, 0))
        with patch("PIL.Image.open", side_effect=images.__getitem__), self.assertRaisesRegex(ValueError, "outside"):
            check_pair(Path(), *rows, True)

    def test_unmoved_bar(self):
        images, rows = fixture("bar", "high", False)
        images[Path("10")] = images[Path("9")].copy()
        with patch("PIL.Image.open", side_effect=images.__getitem__), self.assertRaisesRegex(ValueError, "ink"):
            check_pair(Path(), *rows, False)


if __name__ == "__main__":
    unittest.main()
