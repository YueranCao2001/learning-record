"""Test conditional last-digit diagnostics without loading a model."""
import unittest

from digits_axis_v26 import ARMS, PLAIN, summarize


class DigitTests(unittest.TestCase):
    def setUp(self):
        self.ids = list(range(10, 20))
        self.tasks = {"q": dict(prefix=PLAIN + "8", expected=85, labels=False,
                                native={"parent": 5, "axis": 4})}
        self.data = {"q": {}}
        for arm in ARMS:
            vals = [0.0] * 10
            vals[4], vals[5] = (4.0, 5.0) if arm == "parent" else (6.0, 3.0)
            self.data["q"][arm] = dict(top=10 + vals.index(max(vals)), peak=max(vals), digits=vals)

    def test_common_prefix_and_sign(self):
        summary = summarize(self.tasks, self.data, self.ids)
        self.assertEqual(summary["groups"]["axis"]["median"], dict(parent=1, repeat=-3, axis=-3))
        self.assertEqual(summary["native_mismatch"], dict(parent=[], axis=[]))
        self.tasks["q"]["prefix"] = PLAIN + "9"
        result = summarize(self.tasks, self.data, self.ids)
        self.assertFalse(result["items"]["q"]["eligible"])
        self.assertEqual(result["groups"], {})

    def test_non_digit_peak_flagged(self):
        self.data["q"]["axis"].update(top=23, peak=10.0)
        summary = summarize(self.tasks, self.data, self.ids)
        self.assertEqual(summary["native_mismatch"]["axis"], ["q"])
        self.assertIsNone(summary["items"]["q"]["top"]["axis"])

    def test_no_partial_cells_or_impossible_scores(self):
        self.data["q"]["parent"]["peak"] = 1.0
        with self.assertRaises(ValueError):
            summarize(self.tasks, self.data, self.ids)
        del self.data["q"]["parent"]
        with self.assertRaises(ValueError):
            summarize(self.tasks, self.data, self.ids)


if __name__ == "__main__":
    unittest.main()
