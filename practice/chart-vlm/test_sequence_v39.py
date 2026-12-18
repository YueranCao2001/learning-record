"""Synthetic tests for paired order, complete sweeps and leave-one-scene-out vetoes."""
import unittest
from order_v39 import ARMS,chart_order,schedule
from score_sequence_v39 import evaluate,MODELS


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
                                 outputs=dict(zip(MODELS,map(output,[y,x,z])))))
    return rows


class PairTests(unittest.TestCase):
    def test_exact_steps(self):
        shuffled,seq=[chart_order(40,608,a) for a in ARMS]
        self.assertEqual(sorted(seq),sorted(shuffled))
        self.assertEqual(len(set(seq)),120)
        self.assertEqual([i for _,i in seq],[i for _,i in shuffled])
        self.assertEqual(sum(a[0]==b[0] for a,b in zip(seq,seq[1:])),80)
        self.assertTrue(all(a[0]!=b[0] for a,b in zip(shuffled,shuffled[1:])))
        self.assertEqual(sum(i==0 for _,i in seq[::3]),20)

    def test_schedule_rejects_drift(self):
        rows=fixture()
        self.assertEqual(len(list(schedule(rows,dict(seed=608,steps=48),"sequence"))),48)
        rows[1]["image_sha256"]="broken"
        with self.assertRaisesRegex(ValueError,"block"):
            list(schedule(rows,dict(seed=608,steps=48),"shuffled"))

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
        self.assertEqual(out["sweeps"]["shuffled"]["complete"],14)
        self.assertEqual(out["metrics"]["other"]["sequence"]["n"],32)
        self.assertEqual(out["metrics"]["mid"]["sequence"]["n"],16)

    def test_no_missing_scene(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            evaluate(fixture()[:-1])


if __name__=="__main__":
    unittest.main()
