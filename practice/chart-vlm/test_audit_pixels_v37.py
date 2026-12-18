"""Synthetic cases only, deliberately independent of the v37 answers."""
import unittest

from audit_pixels_v37 import inverse, inspect_case, v


class PixelTests(unittest.TestCase):
    def fixture(self):
        values = [43, 65, 122, 159, 202]
        q = dict(values=values, top_tick=400, task="difference", value_labels=False,
                 indices=[4, 0], expected=159, case_id="synthetic", scene=0, operands=[202, 43],
                 outputs={"base": {"formatted": {"status": "correct"}}})
        return q, dict(points=[(10*i,v.y_at(a,400)) for i,a in enumerate(values)])

    def test_denser_axis_is_injective(self):
        self.assertTrue(all(inverse(i,200)==[i] for i in range(1,200)))

    def test_alternate_difference_preserves_positions(self):
        q, chart = self.fixture()
        r = inspect_case(q, chart)
        self.assertEqual(r["alternatives"], [[201,202],[43]])
        self.assertEqual(r["differences"], [158,159])
        self.assertEqual(r["ambiguous_ends"], 1)

    def test_disallow_labelled(self):
        q, chart = self.fixture()
        q["value_labels"] = True
        with self.assertRaisesRegex(ValueError, "wrong inputs"):
            inspect_case(q, chart)

    def test_disallow_wrong_pixel(self):
        q, chart = self.fixture()
        chart["points"][3] = (30, 0)
        with self.assertRaisesRegex(ValueError, "wrong geometry"):
            inspect_case(q, chart)


if __name__ == "__main__":
    unittest.main()
