import unittest

from bias_adjacent_v41 import breakdown


def row(scene, expected, answer, both=False):
    return dict(scene=scene, truth={"diff": expected},
                models={"m":{"values":{"diff":answer}, "both":both}})


class BiasTests(unittest.TestCase):
    def test_sign_and_clusters(self):
        g = breakdown([row(1,1,2,True), row(1,3,4), row(1,3,5), row(2,7,7), row(2,8,5)], "m")
        self.assertEqual([g[k] for k in ("over","exact","under")], [3,1,1])
        self.assertEqual(g["over_despite_both"],1)
        self.assertEqual(g["scenes_all_over"],1)
        self.assertEqual(g["absolute_sum"],7)

    def test_missing_is_not_zero(self):
        with self.assertRaisesRegex(ValueError, "missing direct"):
            breakdown([row(1,1,None)],"m")


if __name__ == "__main__":
    unittest.main()
