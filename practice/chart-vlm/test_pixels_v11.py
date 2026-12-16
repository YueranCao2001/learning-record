"""In-memory chart tests for the pixel reader, without any fixture manifests."""
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import unittest

try:
    from PIL import Image
except ImportError:
    Image = None

FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
Q = "请算出「青玉」比「红宝石」多出的数量，单位为套。"
LABELS = ("石英", "红宝石", "云母", "石榴石", "青玉")


@unittest.skipUnless(Image and FONT.is_file(), "Requires Pillow and Microsoft YaHei")
class PixelTests(unittest.TestCase):
    @staticmethod
    def chart(kind="line", printed=False, step=13, labels=LABELS, values=(22,36,68,14,53)):
        from build_release_data import Layout, Source, render

        source = Source("local", "各款教学标本", "套", labels)
        layout = Layout("synthetic", (793,495), (93,129,739,396), step, 7*step, printed, False, "#FEFAF2")
        buf = BytesIO()
        render(buf, kind, source, layout, list(values), "#117766", FONT)
        buf.seek(0)
        with Image.open(buf) as im:
            return im.copy()

    @staticmethod
    def read(im, q=Q):
        from read_pixels_v11 import read_difference

        # Strip file handles, metadata, and locations before invoking the solver.
        pixels = Image.frombytes(im.mode, im.size, im.tobytes())
        return json.loads(json.dumps(read_difference(pixels, q, FONT)))

    def test_independent_grid_and_palette(self):
        for kind, printed, step in product(("line","bar"), (False,True), (13,17)):
            with self.subTest(kind=kind, printed=printed, step=step):
                im = self.chart(kind,printed,step)
                result = self.read(im)
                self.assertEqual(result["answer"],17)
                self.assertEqual(result["operands"],[53,36])
                self.assertEqual(result["unit"],"套")
                self.assertEqual((result["tick_step"],result["tick_count"]),(step,7))
                self.assertEqual(result["chart_type"],kind)
                self.assertEqual(result["value_labels"],printed)
                self.assertEqual(self.read(im,"图中「云母」和「石英」的差值是多少套？")["answer"],46)

    def test_moved_labels_and_one_unit_change(self):
        labels = ("红宝石", "青玉", "云母", "石榴石", "石英")
        for v in (36,37):
            result = self.read(self.chart(labels=labels, values=(22,v,68,14,53)))
            self.assertEqual(result["operands"],[v,22])
            self.assertEqual(result["answer"],v-22)

    def test_refuse_unknown_category_unit_or_question(self):
        im = self.chart()
        for q in (Q.replace("青玉","青石"), Q.replace("青玉","红宝石"), Q.replace("套","片"), "差多少？"):
            with self.subTest(question=q):
                self.assertIsNone(self.read(im,q)["answer"])
        dup = self.chart(labels=("青玉",)+LABELS[1:])
        self.assertIsNone(self.read(dup)["answer"])

    def test_refuse_missing_ticks_or_changed_plot(self):
        im = self.chart("bar",True)
        for patch in [(30,340,83,368), (402,291,410,302), (90,121,98,372)]:
            damaged = im.copy()
            damaged.paste((255,255,255),patch)
            self.assertIsNone(self.read(damaged)["answer"])
        self.assertIsNone(self.read(Image.new("RGB",im.size))["answer"])

    def test_existing_answer_and_uncertain_inputs(self):
        from verify_chart_v11 import verify_image

        im = self.chart()
        fixed = verify_image(im,Q,FONT,15,"套")
        self.assertEqual(fixed["model"]["answer"],15)
        self.assertEqual(fixed["final"]["answer"],17)
        self.assertEqual(fixed["verification"],"corrected")
        self.assertEqual(verify_image(im,Q,FONT,17,"套")["verification"],"confirmed")
        for q,unit in ((Q,"件"),(Q.replace("青玉","云母甲"),"套"),
                       ("图中「红宝石」和「青玉」的差值是多少套？","套")):
            out = verify_image(im,q,FONT,15,unit)
            self.assertEqual(out["final"],out["model"])
            self.assertEqual(out["verification"],"unchanged")

    def test_refuse_nonunique_integer_scale(self):
        im = self.chart("bar",False,40)
        self.assertIsNone(self.read(im)["answer"])


if __name__ == "__main__":
    unittest.main()
