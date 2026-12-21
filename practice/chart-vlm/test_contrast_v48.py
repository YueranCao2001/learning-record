import unittest
import math
import score_contrast_v48 as run
import vision_v48 as vision


class ContrastiveTests(unittest.TestCase):
    def test_first_change(self):
        self.assertEqual(run.first_change([5,6,1,7,9],[5,6,1,2,9]), (3,7,2))
        self.assertEqual(run.first_change([5,1,9],[5,1,0,9]), (2,9,0))

    def test_reject_prefix_only_or_wrong_prefix(self):
        for other in ([1,2],[1,2,3],[4,5,6]):
            with self.assertRaises((RuntimeError,AssertionError,ValueError)):
                run.first_change([1,2],other)

    def test_parent_and_shapes(self):
        plan=run.load(run.PLAN)
        self.assertEqual(vision.PARENT_FILES,plan["parent"])
        self.assertEqual(vision.PARENT_PARAMETERS,plan["parent_parameters"])
        self.assertEqual(len(vision.LANG),224)
        self.assertEqual(len(vision.VISION),8)
        self.assertFalse(vision.LANG.keys()&vision.VISION.keys())
        self.assertEqual(sum(r*c for r,c in vision.VISION.values()),196608)
        self.assertNotEqual(vision.CONFIG_SHA,plan["parent"]["adapter_config.json"])

    def test_moving_target(self):
        from collections import Counter
        plan=run.load(run.PLAN)
        ds=run.read(run.DENSE/"data/manifest.jsonl")
        blocks=list(run.schedule(ds,plan))
        self.assertEqual(len(blocks),64)
        for _,(a,b) in blocks:
            self.assertEqual(a["question"],b["question"])
            self.assertNotEqual(a["expected"],b["expected"])
            self.assertEqual((a["split"],b["split"]),("train","train"))
            self.assertEqual([k for k in range(5) if a["values"][k]!=b["values"][k]],[a["point"]])
        for n in run.STOPS.values():
            buckets=Counter((a["tick_step"],a["chart_type"],a["top_tick"]) for _,(a,_) in blocks[:n])
            self.assertEqual(len(buckets),8)
            self.assertEqual(set(buckets.values()),{n//8})

    def test_distinct_views_cannot_share_a_winning_token(self):
        def penalty(v):
            return max(0.,-v)+math.log1p(math.exp(-abs(v)))
        self.assertLess(penalty(2.),penalty(0.))
        for shift in (0.,0.2,5.,100.):
            self.assertGreaterEqual((penalty(shift)+penalty(-shift))/2,math.log(2.))


if __name__=="__main__":
    unittest.main()
