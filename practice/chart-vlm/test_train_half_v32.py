import unittest
from train_half_v32 import locations, reference, schedule, swaps, target


def row(winner):
    return [float(k==winner) for k in range(11)]


def ideal(nums):
    return [[row(k) for k in target(n)] for n in nums]


class HalfSwapTest(unittest.TestCase):
    def test_first_unshared_position(self):
        self.assertEqual(list(locations([9,10,11])),[(0,1,0,9,1),(0,2,0,9,1),(1,2,1,0,1)])
        for nums in ([4,5,6],[9,10,11]):
            self.assertEqual(swaps(ideal(nums),nums),[2,2,2])

    def test_constant_preferences_do_not_discriminate(self):
        data = ideal([4,5,6])
        original = reference(data,[4,5,6])
        for r in data:
            r[0][5] += 200
        self.assertEqual(reference(data,[4,5,6]),original)
        self.assertEqual(reference([data[0]]*3,[4,5,6])[0],[0,0,0])
        self.assertGreater(reference(list(reversed(data)),[4,5,6])[1],original[1])

    def test_wrong_shape_and_nonfinite(self):
        data = ideal([9,10,11])
        with self.assertRaisesRegex(ValueError,"bad logits"):
            reference(data,[4,5,6])
        data[2][1][3] = float("nan")
        with self.assertRaisesRegex(ValueError,"bad logits"):
            reference(data,[9,10,11])

    def test_schedule_and_prefix(self):
        cases = [dict(scene=scene,question=str(scene),regime=regime,expected=k+4,
                      tick_step=10,image_sha256=f"{scene}/{k}")
                 for scene in range(3) for k,regime in enumerate(("below","half","above"))]
        plan = dict(seed=608,epochs=2,steps=6)
        records = list(schedule(cases,plan))
        for epoch in (1,2):
            self.assertEqual(sorted(r[0]["scene"] for e,r in records if e==epoch),[0,1,2])
        cases[1]["question"] = "different"
        with self.assertRaisesRegex(ValueError,"unmatched triple"):
            list(schedule(cases,plan))


if __name__=="__main__":
    unittest.main()
