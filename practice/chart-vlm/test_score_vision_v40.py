"""Test the parent-only comparator. A higher secondary result never decides the gate."""
import unittest
from score_vision_v40 import evaluate,MODELS


def fixture(gain=(1,2),lose_tick=False):
    rows=[]
    for i in range(1,17):
        for level,d in enumerate([4,10,16]):
            for role,y in (("inside",100+d),("tick",80),("diff",20+d)):
                x=y
                z=y
                if role=="inside" and i in gain and level==0:
                    x-=1
                if lose_tick and role=="tick" and i==1:
                    z+=1
                def output(v):
                    return dict(formatted=dict(observed=v,unit_correct=True,
                                               status="correct" if v==y else "wrong_numeric"))
                rows.append(dict(scene=i,chart_type="bar",level=level,role=role,expected=y,
                                 floor=100,offset=d,image_sha256=str((i,level)),
                                 outputs=dict(zip(MODELS,map(output,[x,y,z])))))
    return rows


class VisionDecisionTests(unittest.TestCase):
    def test_one_scene_not_enough(self):
        out=evaluate(fixture((1,)))
        self.assertEqual(out["delta"],1)
        self.assertFalse(out["passes_diagnostic"])
        self.assertEqual(out["leave_one_out"][0],0)

    def test_tick_is_hard_veto(self):
        out=evaluate(fixture(lose_tick=True))
        self.assertTrue(out["stable"])
        self.assertFalse(out["passes_diagnostic"])

    def test_paired_gain(self):
        out=evaluate(fixture())
        self.assertTrue(out["passes_diagnostic"])
        self.assertEqual(out["sweeps"]["parent"]["complete"],14)
        self.assertEqual(out["metrics"]["other"]["vision"]["n"],32)
        self.assertEqual(out["metrics"]["mid"]["vision"]["n"],16)

    def test_no_missing_scene(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            evaluate(fixture()[:-1])


if __name__=="__main__":
    unittest.main()
