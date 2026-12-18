"""Synthetic CPU checks for scene-level effects, ties and exact exchanges."""
from collections import Counter
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from build_paired_v34 import panel
from test_score_paired_v34 import reply
import scene_effect_v34 as s


def probe():
    rows = []
    for i,(group,step,band) in enumerate(product(("v3-bags","v3-shift"),(10,20),s.paired.REGIMES),1):
        high,low = {"short":(41,39), "half":(41+step//2,41),
                    "tick":(3*step,2*step),"multi":(72,37)}[band]
        block = panel("diagnostic",i,group,step,band,[high,low,13,86,129],0,1)
        for q in block:
            q["image_sha256"] = q["image_id"]
            for m in s.paired.ARMS:
                reply(q,m,q["expected"])
        if i==1:  # Two gains, but only one independently sign-flipped scene.
            for k in (0,3):
                reply(block[k],"direct",0)
        if i==2:  # One gain and one loss cancel at the scene level.
            reply(block[0],"direct",0)
            reply(block[3],"joint",0)
            reply(block[1],"parent",None)
            reply(block[2],"joint",0)
        rows.extend(block)
    return s.paired.summarize(rows)[0]


class SceneEffectTest(unittest.TestCase):
    def test_exact_distribution_and_zero_weight(self):
        for ds in ([0,0,0], [1,2,-3,4,0], [-2,1,2,0,-2,-1]):
            expected = Counter(sum(i*j for i,j in zip(ds,signs,strict=True))
                               for signs in product((-1,1),repeat=len(ds)))
            result = s.signs(ds)
            self.assertEqual(dict(result["distribution"]),expected)
            self.assertEqual(result["at_least_abs"],sum(n for k,n in expected.items() if abs(k)>=abs(sum(ds))))
        self.assertEqual(s.signs([0]*16)["fraction"],1)

    def test_ties_counts_and_one_influential_scene(self):
        result = s.compare(probe())
        r = result["direct_to_joint"]["direct_correct"]
        self.assertEqual((r["n"],r["gained"],r["lost"],r["net"]),(32,3,1,2))
        self.assertEqual(r["scenes"],dict(won=1,tied=15,lost=0))
        self.assertEqual(r["leave_one_out"],dict(min=0,max=2))
        self.assertEqual(r["rows"][0]["net_without_scene"],0)
        self.assertEqual(r["rows"][1]["net"],0)
        self.assertEqual(r["rows"][1]["gained"],1)
        self.assertEqual(r["sign_flips"]["distribution"],[[-2,32768],[2,32768]])
        self.assertEqual(result["direct_to_joint"]["both_correct"]["net"],1)
        alt = result["parent_to_joint"]
        self.assertEqual(alt["direct_correct"]["net"],-1)
        self.assertEqual(alt["high_correct"]["net"],1)
        self.assertEqual(alt["low_correct"]["net"],-1)
        self.assertEqual(alt["read_correct"]["n"],64)
        self.assertEqual(alt["read_correct"]["scenes"]["tied"],16)

    def test_reject_panel_or_count_drift(self):
        for k in ("balance","direct","transition","order"):
            case = probe()
            if k=="balance":
                case["scenes"][0]["regime"] = "multi"
            elif k=="direct":
                case["scenes"][0]["joint"]["a"]["direct_correct"] = False
            elif k=="transition":
                case["groups"]["all"]["comparisons"]["parent_to_joint"]["read_correct"]["gained"] = 8
            else:
                case["scenes"].reverse()
            with self.subTest(k=k),self.assertRaises(ValueError):
                s.compare(case)

    def test_replay_is_mandatory_and_fit_is_unused(self):
        root = Path("synthetic")
        report = dict(panels=dict(probe=probe()))
        old = Path.read_bytes
        def read(path):
            return s.encode(report) if path==root/"scores/paired.json" else old(path)
        with patch.object(s.paired,"score",return_value=report) as replay, \
                patch.object(Path,"read_bytes",read),patch.object(s,"archive") as save:
            result = s.score(root,False)
            replay.assert_called_once_with(root,True)
            self.assertEqual(s.score(root,True),result)
            save.assert_called_with(root/"scores",{"scenes.json":s.encode(result)},True)


if __name__=="__main__":
    unittest.main()
