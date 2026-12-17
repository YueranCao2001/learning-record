"""Test signed arithmetic, rejection, and optional in-memory PNG decoding on synthetic charts."""
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import unittest

from pixel_half_v32 import FONT, annotate, operands, read_number, recognize, validate, y_at


class DecodeTests(unittest.TestCase):
    def test_rounding_map(self):
        for limit in (200,240):
            for value in range(1,limit):
                self.assertEqual(read_number(y_at(value,limit),limit),value)

    def test_ambiguous_or_missing_height(self):
        with self.assertRaisesRegex(ValueError,"integer height"):
            read_number(391,500)
        with self.assertRaisesRegex(ValueError,"integer height"):
            read_number(10,200)

    def test_signed_order_and_rejection(self):
        text = "请算出「甲」比「乙」多出的数量，单位为个。"
        self.assertEqual(operands(text,["乙","甲"],"个",[90,13]),
                         dict(indices=[1,0],operands=[13,90],answer=-77,unit="个"))
        for labels,unit in ((["甲","甲","乙"],"个"),(["甲","丙"],"个"),(["甲","乙"],"张")):
            with self.assertRaises(ValueError):
                operands(text,labels,unit,[90,13])

    def test_decline_cannot_store_answer(self):
        q = dict(case_id="x",split="diagnostic",image_sha256="0"*64,question="question")
        r = dict(q,status="decline",reason="ambiguous integer height")
        validate(q,r)
        with self.assertRaisesRegex(ValueError,"must not guess"):
            validate(q,dict(r,answer=9))


FACE = Path("C:/Windows/Fonts/msyh.ttc")
RENDER = find_spec("PIL") is not None and FACE.is_file() and sha256(FACE.read_bytes()).hexdigest()==FONT


@unittest.skipUnless(RENDER,"requires the matching render font and Pillow")
class ImageTests(unittest.TestCase):
    def sample(self,kind,step):
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,render
        source = SOURCES["train"][kind][0]
        size,plot,bg,colors = GEOMETRY["train"]
        stream = BytesIO()
        layout = Layout("synthetic",size,plot,step,step*11,False,False,bg)
        # The signed gap of -53 is outside every training and probe condition.
        render(stream,kind,source,layout,[80,81,55,27,42],colors[1],FACE)
        question = f"请算出「{source.labels[3]}」比「{source.labels[0]}」多出的数量，单位为{source.unit}。"
        return stream.getvalue(),question

    def test_png_only_and_no_label_leakage(self):
        for kind,step in (("bar",10),("line",20)):
            png,question = self.sample(kind,step)
            result = recognize(png,question,FACE)
            self.assertEqual(result["status"],"ok")
            self.assertEqual(result["values"],[80,81,55,27,42])
            self.assertEqual(result["indices"],[3,0])
            self.assertEqual(result["answer"],-53)
            marked = annotate(png,result["values"],result["centers"],FACE)
            self.assertEqual(recognize(marked,question,FACE)["status"],"decline")

    def test_corruption_and_unsupported_prompt(self):
        from PIL import Image
        png,question = self.sample("line",10)
        buf = BytesIO()
        with Image.open(BytesIO(png)) as image:
            image.putpixel((0,0),(1,2,3))
            image.save(buf,format="PNG")
        for raw,ask in ((buf.getvalue(),question),(b"bad image",question),(png,"unsupported")):
            self.assertEqual(recognize(raw,ask,FACE)["status"],"decline")


if __name__=="__main__":
    unittest.main()
