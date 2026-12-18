"""Descriptive reports never change the primary gate."""
import unittest
from xml.etree import ElementTree as ET

from review_ticks_v38 import figure,patterns,detail,MODELS


def fixture():
    rows=[]
    for n in range(1,17):
        for key,value in [("inside",128),("tick",80),("mixed",48)]:
            rows.append(dict(scene=n,position=key,unit="个",chart_type="line" if n<=8 else "bar",
                             expected=value,outputs={m:dict(formatted=dict(observed=v))
                             for m,v in zip(MODELS,[value,120,140])}))
    return rows


class AuditTests(unittest.TestCase):
    def test_bin_and_rounding(self):
        data=detail(fixture())
        info=patterns(data)
        self.assertEqual(info["targets_multiple_of_five"],0)
        self.assertEqual(info["groups"]["parent"]["distance_le_two"],16)
        self.assertEqual(info["groups"]["repeat"]["same_interval"],16)
        self.assertEqual(info["groups"]["ticks"]["same_interval"],0)
        self.assertEqual(info["groups"]["ticks"]["multiple_of_five"],16)

    def test_missing_number(self):
        data=detail(fixture())
        data[0]["answers"]["ticks"]["inside"]=None
        self.assertEqual(patterns(data)["groups"]["ticks"]["n"],15)
        svg=figure(data)
        self.assertEqual(svg,figure(data))
        root=ET.fromstring(svg)
        self.assertEqual(root.get("viewBox"),"0 0 1060 816")
        self.assertIn("—",list(root.itertext()))

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError,"missing question"):
            detail(fixture()[1:])


if __name__=="__main__":
    unittest.main()
