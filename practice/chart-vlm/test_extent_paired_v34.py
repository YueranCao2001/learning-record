import unittest

from extent_paired_v34 import select


class ExtentTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(scene=i, view=view, role=role, tick_step=20, top_tick=240,
                          bins=12, values=[14, 52, 125, 107, 221], value_labels=False, split="diagnostic")
                     for i in range(8) for view in ("a", "b") for role in ("diff", "high", "low")]

    def test_design(self):
        self.assertEqual(select(self.rows+[dict(tick_step=10)]), self.rows)

    def test_no_other_source(self):
        for k,v in (("split","train"), ("value_labels",True), ("top_tick",320), ("bins",16)):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError,"source drift"):
                select([dict(self.rows[0],**{k:v})]+self.rows[1:])

    def test_one_missing_or_duplicated_view(self):
        with self.assertRaisesRegex(ValueError,"scope"):
            select(self.rows[:-3])
        with self.assertRaisesRegex(ValueError,"incomplete"):
            select(self.rows[:-3]+self.rows[-6:-3])

    def test_changed_point(self):
        self.rows[2]["values"] = [14, 52, 125, 106, 221]
        with self.assertRaisesRegex(ValueError,"source drift"):
            select(self.rows)


if __name__ == "__main__":
    unittest.main()
