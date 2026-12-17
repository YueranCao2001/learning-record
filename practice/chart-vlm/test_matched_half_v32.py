import unittest
from matched_half_v32 import compare, routes


class MatchedRunTest(unittest.TestCase):
    def test_swaps_and_losses(self):
        change = compare({"a":True,"b":False,"c":True},{"a":False,"b":True,"c":True})
        self.assertEqual(change,dict(kept=1,gained=["b"],lost=["a"],net=0))
        with self.assertRaisesRegex(ValueError,"unpaired"):
            compare({"a":True},{"b":True})

    def test_cancellation_never_counts_as_two_correct_reads(self):
        rows = [dict(case_id=str(i),a=dict(strict=i==0,computed=True,both_reads=i==0)) for i in (0,1)]
        result = routes(rows,"a")
        self.assertEqual((result["both"],result["cancelled"],result["calculated"]),(1,1,2))
        rows[0]["a"]["computed"] = False
        with self.assertRaisesRegex(ValueError,"two good reads"):
            routes(rows,"a")


if __name__=="__main__":
    unittest.main()
