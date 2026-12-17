"""Synthetic checks for translation, paired scale and the replayed pixel measurements."""
from itertools import product
import unittest

from pixels_shift_v31 import POSITIONS, ROLES, XS, groups, scale_pair, scene, summary, y_at


def panel():
    rows = []
    for i,pos,labels,role in product(range(1,17),POSITIONS,(False,True),ROLES):
        m = 1 if i<=8 else 2
        shift = (POSITIONS.index(pos)-1)*5*m
        values = [23*m,52*m+shift,77*m,48*m+shift,93*m]
        key = f"{i}-{pos}-{labels}"
        rows.append(dict(scene=i,position=pos,value_labels=labels,role=role,indices=[1,3],shift=shift,
                         values=values,expected={"diff":4*m,"high":values[1],"low":values[3]}[role],
                         operands=[values[1],values[3]],question=role,task="difference" if role=="diff" else "read",
                         source_group="bags",unit="个",color="blue",chart_type="bar",case_id=key+"-"+role,
                         tick_step=10*m,top_tick=170*m,image_path=key+".png",image_sha256=key))
    return rows


def measures(trio):
    centers = [[[x,y_at(v,q["top_tick"])] for x,v in zip(XS,q["values"])] for q,_ in trio]
    labels = [dict(boxes=[[x-12,y-22,x+13,y-9] for x,y in points],changed=[200]*5) for points in centers]
    return dict(centers=centers,labels=labels,changed=[1040,2080,1040])


class ShiftTests(unittest.TestCase):
    def test_true_translation(self):
        trios = groups(panel())
        scenes = [scene(t,measures(t)) for t in trios]
        for i in range(8):
            for (a,_),(b,_) in zip(trios[i],trios[i+8],strict=True):
                scale_pair(a,b)
        totals = summary(scenes)["all"]
        self.assertEqual(totals["adjacent_shifts"],{"8":64})
        self.assertEqual(totals["full_shifts"],{"16":32})
        self.assertEqual(totals["gap_range_counts"],{"0":16})
        self.assertEqual(totals["max_abs_rounding_error"],0)

    def test_wrong_role_or_shift(self):
        for key,value in (("shift",5),("question","wrong"),("role","high"),("operands",[47,42]),
                          ("expected",3),("tick_step",20),("top_tick",160)):
            with self.subTest(key=key):
                data = panel()
                data[0][key] = value
                with self.assertRaises(ValueError):
                    groups(data)

    def test_fixed_background_and_rank(self):
        for v in (24,44):
            with self.subTest(value=v):
                data = panel()
                for q in data[:6 if v==24 else 18]:
                    q["values"][0] = v
                with self.assertRaises(ValueError):
                    groups(data)

    def test_scale_pair(self):
        a,b = [groups(panel())[i][0][0] for i in (0,8)]
        scale_pair(a,b)
        b["values"][0] -= 1
        with self.assertRaises(ValueError):
            scale_pair(a,b)

    def test_pixel_mask_or_center_drift(self):
        trio = groups(panel())[0]
        data = measures(trio)
        data["changed"][2] += 1
        with self.assertRaisesRegex(ValueError,"bar area"):
            scene(trio,data)
        data["centers"][2][1][1] -= 1
        with self.assertRaisesRegex(ValueError,"centre"):
            scene(trio,data)

    def test_invalid_label(self):
        trio = groups(panel())[0]
        data = measures(trio)
        data["labels"][0]["changed"][1] = 0
        with self.assertRaisesRegex(ValueError,"annotation"):
            scene(trio,data)


if __name__=="__main__":
    unittest.main()
