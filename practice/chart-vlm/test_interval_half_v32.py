import unittest

from interval_half_v32 import possibilities, resolve, y_at


class IntervalTest(unittest.TestCase):
    def test_non_target_ambiguity(self):
        result = resolve([[2,3],[240],[234]],1,2,"units")
        self.assertEqual(result["ambiguous_points"],[0])
        self.assertEqual((result["status"],result["answer"]),("exact",6))

    def test_no_sign_or_positive_prior(self):
        result = resolve([[10,11],[11,12]],0,1,"units")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["possible_differences"],[-2,-1,0])
        self.assertEqual(resolve([[7],[9]],0,1,"units")["answer"],-2)
        with self.assertRaises(ValueError):
            resolve([[7],[9]],0,0,"units")

    def test_true_pixel_collision(self):
        a = y_at(267,340)
        self.assertEqual(a,y_at(268,340))
        self.assertEqual(possibilities(a,340),[267,268])
        self.assertEqual(possibilities(y_at(240,340),340),[240])
        with self.assertRaises(ValueError):
            possibilities(-1,340)


if __name__=="__main__":
    unittest.main()
