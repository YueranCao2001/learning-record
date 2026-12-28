"""Pin the paired development replay and its scoring boundaries."""

import unittest

from compare_dashboard import ARMS, PATH, audit_query, read, report


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report()
        cls.cases = cls.data["cases"]

    def test_frozen_dev_replay(self):
        self.assertEqual(self.data, read(PATH))
        self.assertEqual(list(self.cases), [f"D{i:02}" for i in range(1, 25)])
        summary = self.data["summary"]
        for metric in ("original", "common", "with_units"):
            self.assertEqual([summary[a][metric] for a in ARMS], [3, 8, 12, 9, 16, 16, 16])
        self.assertEqual([summary[a]["both"] for a in ARMS], [2, 7, 12, 9, 16, 16, 16])
        self.assertEqual(self.cases["D02"]["direct"]["variant"], "values")
        self.assertEqual(self.cases["D16"]["hint"]["variant"], "values")

    def test_paired_differences_account_for_every_case(self):
        for pair in self.data["pairs"].values():
            for kind, group in pair.items():
                ids = [uid for uid, case in self.cases.items() if case["kind"] == kind]
                self.assertCountEqual([uid for bucket in group.values() for uid in bucket], ids)
        pairs = self.data["pairs"]
        self.assertEqual(pairs["hint_to_view"]["query"]["lost"], ["D12"])
        self.assertEqual(pairs["view_to_native"]["query"]["gained"], ["D12"])
        self.assertEqual(pairs["view_to_native"]["query"]["lost"], ["D03", "D05", "D09", "D16"])
        self.assertEqual(pairs["view_to_final"]["query"]["gained"], ["D12", "D13", "D14", "D15"])
        self.assertEqual(pairs["view_to_final"]["query"]["lost"], [])

    def test_route_and_missing_information_are_distinct(self):
        self.assertEqual(self.data["pairs"]["view_to_native"]["clarify"]["lost"], ["D19"])
        for uid in ("D17", "D18"):
            self.assertEqual(self.cases[uid]["native"]["common"], "match")
            self.assertFalse(self.cases[uid]["native"]["target_ok"])
        for uid in (f"D{i}" for i in range(17, 25)):
            self.assertTrue(self.cases[uid]["final"]["target_ok"])
        for arm in ARMS:
            self.assertEqual(self.data["summary"][arm]["refuse"], 4)

    def test_equal_numbers_do_not_verify_units(self):
        q = {"columns": ["stops"], "rows": [[1]], "ordered": True}
        r = {"status": "correct", "width": 1, "rows": [[1]]}
        for sql, label in [("SELECT 1 AS stops", "unknown"), ("SELECT SUM(minutes) AS stops", "wrong")]:
            audit = audit_query(q, r, sql)
            self.assertEqual(audit["common"], "match")
            self.assertEqual(audit["units"], label)
        tool = audit_query(q, dict(r, columns=["minutes"]))
        self.assertEqual(tool["common"], "match")
        self.assertEqual(tool["units"], "wrong")

    def test_empty_is_not_zero_or_no_result(self):
        q = {"columns": ["line"], "rows": [], "ordered": True}
        r = {"status": "correct", "rows": [], "columns": ["line"]}
        self.assertEqual(audit_query(q, r)["common"], "match")
        self.assertEqual(audit_query(q, dict(r, columns=["line", "cause"]))["common"], "width")
        self.assertEqual(audit_query(q, dict(r, rows=[[0]]))["common"], "values")
        self.assertEqual(audit_query(q, {"status": "blocked"})["common"], "no_result")

    def test_order_and_duplicates(self):
        q = {"columns": ["line"], "rows": [["A"], ["A"], ["B"]], "ordered": True}
        r = {"status": "order", "columns": ["line"], "rows": [["A"], ["B"], ["A"]]}
        self.assertEqual(audit_query(q, r)["common"], "order")
        self.assertEqual(audit_query(dict(q, ordered=False), r)["common"], "match")
        self.assertEqual(audit_query(q, dict(r, rows=[["A"], ["B"]]))["common"], "values")


if __name__ == "__main__":
    unittest.main()
