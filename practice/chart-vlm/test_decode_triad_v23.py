import unittest
from copy import deepcopy

from decode_triad_v23 import PREFIX, validate


class NativeDecode(unittest.TestCase):
    def setUp(self):
        self.record = dict(output=PREFIX["plain"]+"4,", generated_tokens=17,
                           digits=[0,1,2,3,5,4,3,2,1,0], first=4)

    def test_generation_identity(self):
        self.assertTrue(validate("triad",self.record, self.record))
        for pred in [dict(self.record,generated_tokens=19),dict(self.record,output="4")]:
            self.assertFalse(validate("triad",self.record,pred))

    def test_reject_bad_scores(self):
        with self.assertRaises(ValueError):
            validate("base",self.record,self.record)
        for value in (6,float("nan"),float("inf")):
            bad = deepcopy(self.record)
            bad["digits"][7] = value
            with self.assertRaises(ValueError):
                validate("triad",bad,self.record)


if __name__=="__main__":
    unittest.main()
