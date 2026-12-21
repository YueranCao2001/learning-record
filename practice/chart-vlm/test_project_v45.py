"""Test the one-sided projection, corruption checks and paired sampling."""
import unittest
from collections import Counter

import score_project_v45 as proj


class Projection(unittest.TestCase):
    def test_negative_dot(self):
        direct=(3.,4.)
        read=(1.,-2.)
        xy=sum(a*b for a,b in zip(direct,read))
        xx=sum(a*a for a in direct)
        factor=proj.coefficient(xy,xx)
        vector=[y-factor*x for x,y in zip(direct,read)]
        self.assertAlmostEqual(sum(a*b for a,b in zip(direct,vector)),0)
        self.assertAlmostEqual(vector[0],1.6)
        self.assertAlmostEqual(vector[1],-1.2)

    def test_aligned(self):
        self.assertEqual(proj.coefficient(7.,2.),0.)

    def test_zero(self):
        self.assertEqual(proj.coefficient(0.,0.),0.)
        proj.validate_projection(dict(dot=0.,gap_sq=0.,read_sq=5.,projection=0.))

    def test_negative_norm(self):
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            proj.coefficient(0.,-1.)

    def test_tamper(self):
        for xy,scale in ((-2.,0.),(100.,0.),(-2.,1.),(float("nan"),0.)):
            with self.subTest(xy=xy,scale=scale):
                with self.assertRaises((AssertionError,ValueError,RuntimeError)):
                    proj.validate_projection(dict(dot=xy,gap_sq=4.,read_sq=5.,projection=scale))


class Rehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,cls.rows,_=proj.inputs(proj.DENSE.parent/"project-v45")
        cls.updates=list(proj.schedule(cls.rows,cls.plan))

    def test_coverage(self):
        self.assertEqual(len(self.updates),64)
        self.assertEqual(Counter(q["case_id"] for _,batch in self.updates for q in batch),
                         Counter(q["case_id"] for q in self.rows))
        self.assertEqual({q["split"] for q in self.rows},{"train"})

    def test_two_pairs(self):
        for _,(a,b,c,d) in self.updates:
            self.assertEqual((a["task"],b["task"],c["task"],d["task"]),
                             ("difference","difference","read","read"))
            self.assertEqual(a["values"],b["values"])
            self.assertEqual(a["expected"],b["expected"])
            self.assertNotEqual(a["value_labels"],b["value_labels"])
            self.assertEqual(c["question"],d["question"])
            self.assertNotEqual(c["expected"],d["expected"])

    def test_both_prefixes(self):
        for stop in proj.STOPS.values():
            for part in (0,2):
                buckets=Counter((pair[part].get("band",pair[part]["top_tick"]),
                                 pair[part]["tick_step"],pair[part]["chart_type"])
                                for _,pair in self.updates[:stop])
                self.assertEqual(len(buckets),8)
                self.assertEqual(set(buckets.values()),{stop//8})


if __name__=="__main__":
    unittest.main()
