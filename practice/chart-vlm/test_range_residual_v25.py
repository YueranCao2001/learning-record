import unittest
from range_residual_v25 import ARMS, compare, coverage, split


class Ranges(unittest.TestCase):
    def test_boundary(self):
        for step in (10,20):
            cap = 8*step
            self.assertEqual(coverage(dict(task="read",expected=cap,tick_step=step)),0)
            self.assertEqual(coverage(dict(task="read",expected=cap+1,tick_step=step)),1)
            for n,pair in enumerate([[cap,1],[cap+1,2],[cap+2,cap+1]]):
                q = dict(task="difference",operands=pair,expected=pair[0]-pair[1],tick_step=step)
                self.assertEqual(coverage(q),n)

    def test_retained_ids(self):
        out = {arm:dict(formatted=dict(status="correct" if arm!="parent" else "wrong_numeric"))
               for arm in ARMS}
        q = dict(case_id="q1",outputs=out,task="read",value_labels=False)
        r = compare([q])
        self.assertEqual(r["relative_to_base"]["kept"],1)
        self.assertEqual(r["relative_to_parent"]["gained_ids"],["q1"])
        with self.assertRaises(ValueError):
            compare([q,q])
        with self.assertRaises(ValueError):
            split([q])


if __name__=="__main__":
    unittest.main()
