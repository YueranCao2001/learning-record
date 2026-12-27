"""Guard the evaluation denominator and verify published evidence offline."""
import json
import sqlite3
import unittest
from collections import Counter

from evaluate import BASE, DATA, RUN, execute, query, score, witness
from run_dev import sha


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = json.loads((DATA / "dev_events.json").read_text(encoding="utf8"))

    def test_snapshot_and_view(self):
        for events, n in ((self.events, 32), (witness(self.events), 27)):
            self.assertEqual(execute("SELECT COUNT(*) FROM weekly", events, True), (1, [[n]]))
        self.assertEqual(execute("SELECT SUM(minutes),SUM(active_to-active_from) FROM weekly",
                                 self.events, True)[1], [[1475, 1475]])
        self.assertEqual(execute("SELECT line FROM weekly WHERE start_min < :lo",
                                 self.events, True)[1], [["A"]])

    def test_scope_and_budget(self):
        for sql, view in (("SELECT line FROM downtime", True), ("SELECT 1; SELECT 2", False),
                          ("CREATE TABLE unused(x)", False),
                          ("SELECT a.line FROM downtime a CROSS JOIN downtime b", False)):
            with self.subTest(sql=sql), self.assertRaises((sqlite3.Error, ValueError)):
                execute(sql, self.events, view)

    def test_empty_result_is_not_a_zero_or_a_wrong_schema(self):
        q = {"columns": ["line"], "ordered": True, "rows": []}
        for sql, status in (("SELECT line FROM downtime WHERE 0", "correct"),
                            ("SELECT COUNT(*) FROM downtime WHERE 0", "values"),
                            ("SELECT line, cause FROM downtime WHERE 0", "columns")):
            self.assertEqual(query(q, sql, self.events)["status"], status)

    def test_order_and_multiplicity(self):
        q = {"columns": ["line"], "ordered": True, "rows": [["A"], ["B"]]}
        sql = "SELECT 'B' UNION ALL SELECT 'A'"
        self.assertEqual(query(q, sql, self.events)["status"], "order")
        q["ordered"] = False
        self.assertEqual(query(q, sql, self.events)["status"], "correct")
        self.assertEqual(query(q, sql + " UNION ALL SELECT 'A'", self.events)["status"], "values")

    def test_replay_and_denominators(self):
        evidence = score(RUN)
        self.assertEqual(evidence, json.loads((RUN / "scores.json").read_text(encoding="utf8")))
        self.assertEqual(set(evidence["summary"]), {"direct", "hint", "view"})
        for arm, summary in evidence["summary"].items():
            self.assertEqual(sum(summary.get(k, 0) for k in
                                 ("values", "order", "columns", "correct", "truncated", "error", "no_query")), 16)
            routes = [r for r in evidence["details"] if r["arm"] == arm and r["status"].startswith("route")]
            self.assertEqual(Counter(row["action"] for row in routes), {"query": 3, "clarify": 1, "refuse": 4})

    def test_snapshot_fingerprints(self):
        entries = (RUN / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
        seen = set()
        for row in entries:
            digest, name = row.split("  ", 1)
            self.assertEqual(sha((BASE / name).read_bytes()), digest, name)
            seen.add(name)
        self.assertTrue({"data/dev.json", "data/dev_events.json", "data/holdout.json",
                         "data/holdout_events.json", "data/write_probes.json"} <= seen)


if __name__ == "__main__":
    unittest.main()
