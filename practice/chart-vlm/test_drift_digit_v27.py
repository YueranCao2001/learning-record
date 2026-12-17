"""Conditional shifts are descriptive and never replace decoded answers."""
import unittest

from drift_digit_v27 import summarize


class DriftTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(digits=list(range(20,30)), temperature=2.)
        self.tasks, self.records = {}, {}
        for name in ("train","seen"):
            self.tasks[name] = dict(pool=name, teacher=[2.]+[0.]*9, expected=30,
                                    decoded=dict(plain=29,digit=30))
            self.records[name] = dict(plain=dict(top=21,peak=1.,logits=[0.,1.]+[0.]*8),
                                      digit=dict(top=20,peak=2.,logits=[2.]+[0.]*9))

    def test_closeness_and_prefix_changes(self):
        out = summarize(self.meta,self.tasks,self.records)
        self.assertEqual(out["groups"]["train"]["closer"],1)
        self.assertEqual(out["groups"]["seen"]["arms"]["plain"]["prefix_changes"],["seen"])
        self.assertEqual(out["groups"]["seen"]["arms"]["plain"]["discrepancies"],[])
        self.assertEqual(out["items"]["seen"]["digit"]["scaled_kl"],0)

    def test_same_prefix_but_different_decoded_suffix(self):
        self.tasks["train"]["decoded"]["digit"] = 31
        out = summarize(self.meta,self.tasks,self.records)
        self.assertEqual(out["groups"]["train"]["arms"]["digit"]["discrepancies"],["train"])
        self.assertEqual(out["groups"]["train"]["arms"]["digit"]["prefix_changes"],[])

    def test_score_and_coverage_checks(self):
        self.records["seen"]["plain"]["peak"] = -1.
        with self.assertRaises(ValueError):
            summarize(self.meta,self.tasks,self.records)
        del self.records["seen"]
        with self.assertRaises(ValueError):
            summarize(self.meta,self.tasks,self.records)


if __name__ == "__main__":
    unittest.main()
