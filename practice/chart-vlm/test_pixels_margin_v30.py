"""Synthetic checks of v30 geometry and replay guards without a rendering dependency."""
from itertools import combinations
import unittest

from pixels_margin_v30 import REGIMES, XS, grouped, scan, scene_record, ticks, y_at


def fixture():
    rows = []
    for scene in range(1,17):
        for regime,gap in zip(REGIMES,(3,10,25),strict=True):
            key = f"{scene}-{regime}"
            rows.append(dict(scene=scene,regime=regime,case_id=key,image_path=key+".png",
                             image_sha256=f"{len(rows):064x}",source_group="v3-bags",chart_type="bar",
                             unit="个",color="#184F79",indices=[0,1],operands=[40+gap,40],
                             operand_labels=["书包","帆布包"],question="读图计算，书包比帆布包多多少个？",
                             values=[40+gap,40,12,78,90],value_labels=False,tick_step=10,top_tick=120,
                             task="difference",expected=gap,template_family="v3-train-10-axis"))
    return rows


def geometry(trio):
    points = [[[x,y_at(v,120)] for x,v in zip(XS,q["values"],strict=True)] for q in trio]
    top = [pts[0][1] for pts in points]
    changes = {REGIMES[i]+"-"+REGIMES[j]:
               dict(box=[XS[0]-32,top[j],XS[0]+33,top[i]],pixels=65*(top[i]-top[j]))
               for i,j in combinations(range(3),2)}
    return points,changes


class MarginGeometryTests(unittest.TestCase):
    def test_out_of_order_and_bad_inputs(self):
        trios = grouped(fixture()[::-1])
        self.assertEqual(len(trios),16)
        self.assertEqual([q["regime"] for q in trios[0]],list(REGIMES))
        for key,value in (("values",[50,40,11,78,90]),("expected",9),("question","书包"),
                          ("indices",[1,0]),("top_tick",110),("color","#913D26"),
                          ("image_sha256","0"*64),("regime","sub")):
            rows = fixture()
            rows[1][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                grouped(rows)

    def test_synthetic_bar(self):
        column = [0]*200+[1]*192+[0]*88
        self.assertEqual(scan(column,"bar",1,0),200)
        column[250] = 0
        with self.assertRaises(ValueError):
            scan(column,"bar",1,0)

    def test_synthetic_line(self):
        column = [0]*480
        column[194:207] = [1]*13
        self.assertEqual(scan(column,"line",1,0),200)
        column[214:227] = [1]*13
        with self.assertRaises(ValueError):
            scan(column,"line",1,0)

    def test_rounded_centres_and_rectangle(self):
        trio = fixture()[:3]
        points,changes = geometry(trio)
        self.assertEqual(scene_record(trio,points,changes)["gaps"],[6,22,56])
        changes["sub-one"]["pixels"] -= 1
        with self.assertRaisesRegex(ValueError,"bar difference"):
            scene_record(trio,points,changes)
        points[2][0][1] += 1
        with self.assertRaisesRegex(ValueError,"centre"):
            scene_record(trio,points,changes)

    def test_line_change_envelope(self):
        trio = fixture()[:3]
        trio[0]["chart_type"] = "line"
        points,changes = geometry(trio)
        with self.assertRaisesRegex(ValueError,"line difference"):
            scene_record(trio,points,changes)

    def test_tick_clearance(self):
        ys = [y_at(i*10,190) for i in range(20)]
        boxes = [[55,y-6,84,y+7] for y in ys]
        report = ticks(10,190,boxes)
        self.assertEqual((report["min_spacing"],report["clearance"]),(14,1))
        boxes[0][1] -= 4
        with self.assertRaisesRegex(ValueError,"overlapping"):
            ticks(10,190,boxes)


if __name__=="__main__":
    unittest.main()
