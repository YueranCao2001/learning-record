import unittest
from score_scale_v25 import compare


def item(k,old,new):
    def answer(x):
        return {"base":{"formatted":dict(observed=x,unit_correct=x is not None,
                                         status="correct" if x==12 else "error")}}
    return dict(case_id=k,old=answer(old),new=answer(new),expected=12)


class Scale(unittest.TestCase):
    def test_stable_count_can_hide_both_directions(self):
        d = compare([item("q",12,11),item("r",10,12),item("s",8,8)],"base")
        self.assertEqual((d["old"],d["new"],d["changed_numbers"]),(1,1,2))
        self.assertEqual(d["changes"]["lost_ids"],["q"])
        self.assertEqual(d["changes"]["gained_ids"],["r"])
        self.assertEqual(d["errors"]["new"],dict(valid=3,absolute_sum=5,within_one=2))

    def test_invalid_excluded_from_distance_only(self):
        d = compare([item("q",12,None)],"base")
        self.assertEqual(d["changes"]["lost"],1)
        self.assertEqual(d["errors"]["new"]["valid"],0)
        with self.assertRaises(ValueError):
            compare([item("q",12,None)]*2,"base")


if __name__=="__main__":
    unittest.main()
