import unittest

from audit_coverage_v34 import coverage


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.train = [dict(tick_step=10, top_tick=180, case_id="a", task="read",
                           question="x", expected=180, unit="u")]
        self.rows = [dict(self.train[0], case_id=str(i), expected=180+i, top_tick=200,
                          value_labels=bool(i), outputs={m:dict(formatted=dict(status="correct"))
                                                        for m in ("base", "joint")}) for i in (0,1)]

    def test_boundary_and_duplicate(self):
        out = coverage(self.train, self.rows)
        self.assertEqual(out["overlap"], {"0":["a"]})
        self.assertEqual(out["strata"]["10_axis"]["within"]["n"], 1)
        self.assertEqual(out["strata"]["10_labels"]["beyond_ids"], ["1"])
        self.assertEqual(out["filtered_reads"]["correct"], {"base":1,"joint":1})

    def test_different_unit(self):
        self.rows[0]["unit"] = "v"
        self.assertEqual(coverage(self.train,self.rows)["overlap"], {})

    def test_incomparable_scales(self):
        self.train.append(dict(self.train[0], top_tick=160))
        with self.assertRaisesRegex(ValueError, "incomparable"):
            coverage(self.train, self.rows)


if __name__ == "__main__":
    unittest.main()
