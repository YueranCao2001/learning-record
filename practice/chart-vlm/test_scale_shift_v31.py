import unittest
from xml.etree.ElementTree import fromstring

from scale_shift_v31 import compare, MODELS, POSITIONS, summary, graphic


def records():
    for i in range(1,17):
        scale = 1 if i<=8 else 2
        for view in ("axis","labels"):
            for pos in POSITIONS:
                row = dict(scene=i,geometry=(i-1)%8+1,view=view,position=pos,tick_step=10*scale,
                           values=[v*scale for v in range(1,6)],operands=[5*scale,2*scale],
                           indices=[4,1],expected=3*scale,question="q",chart_type="bar",color="red",
                           case_id=f"{i}-{view}-{pos}")
                for m in MODELS:
                    row[m] = dict(values=dict(diff=(5 if view=="axis" else 3)*scale,high=5*scale,low=2*scale),
                                  manual=3*scale,all_three=view=="labels")
                yield row


class ScaleTest(unittest.TestCase):
    def test_degenerate_and_invalid(self):
        self.assertEqual(compare(3,6,3),"exact")
        self.assertEqual(compare(5,10,3),"doubled_wrong")
        self.assertEqual(compare(0,0,3),"unchanged")
        self.assertEqual(compare(3,3,3),"unchanged")
        self.assertEqual(compare(-2,-4,3),"other")
        self.assertEqual(compare(None,6,3),"invalid")
        self.assertEqual(compare(True,6,3),"invalid")

    def test_scaled_wrong_is_not_credit(self):
        report,pairs = summary(list(records()))
        self.assertEqual(len(pairs),48)
        axis = report["axis"]["models"]["margin"]
        self.assertEqual(axis["diff"]["doubled_wrong"],24)
        self.assertEqual((axis["all_three_exact"],axis["perfect_geometry"]),(0,0))
        self.assertEqual(report["labels"]["models"]["margin"]["perfect_geometry"],8)
        root = fromstring(graphic(pairs))
        self.assertEqual(root.attrib["viewBox"],"0 0 1120 684")

    def test_scale_mismatch(self):
        items = list(records())
        items[-1]["values"][-1] -= 1
        with self.assertRaisesRegex(ValueError,"bad scale match"):
            summary(items)
        with self.assertRaisesRegex(ValueError,"duplicate or missing"):
            summary(items[:-1])


if __name__=="__main__":
    unittest.main()
