import unittest
from xml.etree import ElementTree as ET

from plot_four_v28 import COLORS, svg


def scene(i, answer=20):
    def cell(value):
        return dict(values=dict(diff=value, high=50, low=30),
                    correct=dict(diff=value==20, high=True, low=True), both_reads=True)
    return dict(scene=i, tick_step=10, position="tick", operands=[50,30],
                expected=20, unit="盒", question="甲 & 乙", parent=dict(a=cell(20), b=cell(answer)))


class FourColourTest(unittest.TestCase):
    def setUp(self):
        self.left = [scene(i) for i in range(1,25)]
        self.right = [scene(1,None),scene(2,15),*self.left[2:]]

    def test_image(self):
        blob = svg(self.left,self.right)
        self.assertEqual(blob,svg(self.left,self.right))
        image = ET.fromstring(blob)
        self.assertEqual(image.get("width"),"840")
        values = list(image.itertext())
        for title in ("22 组","2 组","0 组","22 / 24","2 / 24","—"):
            self.assertIn(title,values)
        for _,color in COLORS:
            self.assertIn(color.encode(),blob)
        self.assertEqual(len(image.findall(".//{*}circle")),194)

    def test_reject_incomplete_unmatched_or_inconsistent(self):
        with self.assertRaises(ValueError):
            svg(self.left,self.right[:-1])
        with self.assertRaises(ValueError):
            svg(self.left,list(reversed(self.right)))
        self.right[0]["parent"]["b"]["correct"]["diff"] = True
        with self.assertRaises(ValueError):
            svg(self.left,self.right)
