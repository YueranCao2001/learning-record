import unittest

from resolution_shift_v31 import summary


class ResolutionTest(unittest.TestCase):
    def test_scale_specific_and_invalid(self):
        row = dict(geometry=3,operands=[25,20],expected=5,margin=dict(
            values=dict(high=25,low=None,diff=10),correct=dict(high=True,low=False,diff=False)))
        data = [dict(row,tick_step=step) for step in (10,20)]
        reads = summary(data,"margin",("high","low"))
        self.assertEqual((reads["aligned"],reads["off_grid"],reads["invalid"]),(3,1,2))
        self.assertEqual((reads["aligned_correct"],reads["off_grid_correct"]),(1,1))
        self.assertEqual((reads["predicted_multiple"],reads["correct_geometries"]),(1,[3]))
        gaps = summary(data,"margin",("diff",))
        self.assertEqual((gaps["predicted_multiple"],gaps["aligned"],gaps["off_grid_correct"]),(2,1,0))
        self.assertEqual(gaps["correct_geometries"],[])

    def test_reject_inconsistent_hit(self):
        item = dict(geometry=1,tick_step=10,operands=[14,9],expected=5,
                    margin=dict(values=dict(diff=0),correct=dict(diff=True)))
        with self.assertRaisesRegex(ValueError,"inconsistent target"):
            summary([item],"margin",("diff",))


if __name__=="__main__":
    unittest.main()
