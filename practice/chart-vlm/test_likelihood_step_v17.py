import math
import unittest

from likelihood_step_v17 import margin, summarize
from recheck_step_v17 import equal_except


class LikelihoodChecks(unittest.TestCase):
    def test_through_comma(self):
        # The first digit alone prefers 10, but a low comma probability reverses it.
        score = margin({"10,\n":[-0.5,-0.25,-3.0],"9,\n":[-2,-0.25]})
        self.assertEqual(score,-1.5)
        for suffix in ([-2.0],[-1.0,0.01],[-1.0,math.nan],[-1.0,-math.inf]):
            with self.assertRaises(ValueError):
                margin({"10,\n":[-1,-2,-3],"9,\n":suffix})
        with self.assertRaises(ValueError):
            margin({"10,":[-1,-2,-3],"9,":[-1,-2]})

    def test_ties_and_offsets(self):
        values = {(s,i,v,g):1.0 for s,n in (("train",8),("probe",12)) for i in range(1,n+1)
                  for v in (False,True) for g in (9,10)}
        for i,before in enumerate((-1,0,0.5,2),1):
            values["probe",i,True,9] = before
        r = summarize(values)["probe"]["labels"]
        self.assertEqual((r["positive"],r["switches"],r["both10"],r["zero"]),(3,1,10,8))

    def test_replay_does_not_ignore_predictions(self):
        before = dict(output="10",generation_seconds=1)
        equal_except(before,dict(before,generation_seconds=2),{"generation_seconds"})
        with self.assertRaises(ValueError):
            equal_except(before,dict(before,output="9"),{"generation_seconds"})


if __name__=="__main__":
    unittest.main()
