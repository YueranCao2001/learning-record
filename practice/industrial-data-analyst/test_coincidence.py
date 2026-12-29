"""Regression tests for the separate, post-hoc counterexample archive."""
import unittest

from audit_coincidence import ARCHIVE, BASE, CHANGES, diagnose, perturb, read, reference


class Counterexamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = diagnose()
        cls.cases = cls.data["cases"]
        cls.events = read(BASE / cls.data["fixture"])

    def test_archive_replays_without_rescoring(self):
        self.assertEqual(self.data, read(ARCHIVE))
        self.assertEqual(set(self.cases), {"H25", "H29", "H31"})
        for case in self.cases.values():
            self.assertTrue(case["original"]["match"])
            self.assertFalse(case["variant"]["match"])
            self.assertNotEqual(case["original"]["fingerprint"], case["variant"]["fingerprint"])

    def test_only_one_row_changes_each_time(self):
        for uid in CHANGES:
            variant, delta = perturb(self.events, uid)
            self.assertEqual(len(self.events), len(variant))
            self.assertEqual(delta, self.cases[uid]["change"])
            i = delta["index_zero_based"]
            self.assertEqual(variant[i], delta["after"])
            self.assertNotEqual(delta["before"], delta["after"])
            variant[i] = delta["before"]
            self.assertEqual(variant, self.events)
        self.assertEqual(read(BASE / self.data["fixture"]), self.events)

    def test_order_only(self):
        case = self.cases["H25"]["variant"]
        self.assertEqual(case["expected"], [["A", 26], ["C", 25]])
        self.assertEqual(case["actual"], case["expected"][::-1])

    def test_out_of_scope_cause(self):
        case = self.cases["H29"]["variant"]
        self.assertEqual(case["expected"], [["换型调整"], ["机械故障"], ["点检"], ["等待物料"]])
        self.assertEqual(case["actual"], self.cases["H29"]["original"]["actual"])
        self.assertIn(["电气故障"], case["actual"])

    def test_two_same_cause_records_must_remain_distinct(self):
        case = self.cases["H31"]["variant"]
        self.assertEqual(case["expected"], [["机械故障", 119], ["机械故障", 27]])
        self.assertEqual(case["actual"], [["机械故障", 146]])
        variant, _ = perturb(self.events, "H31")
        self.assertEqual(reference("H31", variant[::-1]), case["expected"])


if __name__ == "__main__":
    unittest.main()
