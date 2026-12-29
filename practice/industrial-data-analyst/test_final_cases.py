"""Check the frozen labels independently with minute ticks and SQLite."""
from collections import Counter
from contextlib import closing
import itertools
import json
import sqlite3
import unittest

import build_final_cases as cases

BEGIN, END = 29963040, 29973120
DAY = 1440
# Relative intervals from Monday 00:00, half-open. All other queries use the full week.
WINDOWS = {
    21: (DAY, 4*DAY),
    22: (4*DAY, 7*DAY),
    23: (2*DAY, 3*DAY),
    24: (3*DAY-10, 3*DAY+30),
    25: (DAY+360, DAY+600),
    26: (6*DAY, 6*DAY+60),
    27: (7*DAY-40, 7*DAY),
    28: (0, 90),
    29: (4*DAY+720, 6*DAY),
}

# t has one row for each event occupying at least one minute in the requested window.
# s, e remain the original timestamps. m comes from independent enumeration below.
SQL = [
    "SELECT count(distinct l) FROM t WHERE c='点检'",
    "SELECT sum(m) FROM t WHERE c<>'机械故障'",
    "SELECT count(*), sum(m) FROM t WHERE c in ('换型调整','等待物料')",
    "SELECT count(*) FROM t WHERE l in ('A','D') AND c='机械故障'",
    "SELECT sum(CASE l WHEN 'A' THEN m WHEN 'C' THEN -m ELSE 0 END) FROM t",
    "SELECT sum(m), count(*) FROM t",
    "SELECT count(*) FROM t WHERE m BETWEEN 15 AND 45",
    "SELECT max(m), min(m) FROM t WHERE c='电气故障'",
    "SELECT count(distinct c) FROM t WHERE l='D'",
    "SELECT sum(m), count(*) FROM t WHERE l='D' AND c='机械故障'",
    "SELECT c, sum(m) FROM t GROUP BY c ORDER BY 2 DESC, c LIMIT 2",
    "SELECT l, count(*) FROM t GROUP BY l ORDER BY 2, l LIMIT 1",
    "SELECT l, count(*), sum(m) FROM t GROUP BY l ORDER BY l",
    "SELECT c, count(distinct l) FROM t GROUP BY c ORDER BY c",
    "SELECT l, sum(m) FROM t WHERE c='点检' GROUP BY l ORDER BY l",
    "SELECT l, sum(m) FROM t GROUP BY l HAVING sum(m)>480 ORDER BY 2 DESC, l",
    "SELECT c, count(*) FROM t GROUP BY c HAVING count(*)>=8 ORDER BY c",
    "SELECT l, c, count(*) FROM t GROUP BY l,c HAVING count(*)>=3 ORDER BY l,c",
    "SELECT distinct l FROM t WHERE l NOT IN (SELECT l FROM t WHERE c='电气故障') ORDER BY l",
    "SELECT c, sum(m), count(*) FROM t WHERE l='B' GROUP BY c ORDER BY c",
    "SELECT l, sum(m) FROM t GROUP BY l ORDER BY l",
    "SELECT sum(m) FROM t",
    "SELECT count(*), sum(m) FROM t WHERE c='等待物料'",
    "SELECT sum(m) FROM t",
    "SELECT l, sum(m) FROM t GROUP BY l ORDER BY l",
    "SELECT sum(m) FROM t WHERE l='C'",
    "SELECT l, sum(m) FROM t GROUP BY l ORDER BY l",
    "SELECT count(distinct l), sum(m) FROM t",
    "SELECT distinct c FROM t ORDER BY c",
    "SELECT count(*) FROM t WHERE s>=:sat",
    "SELECT c,m FROM t WHERE e IS NULL ORDER BY l",
    "SELECT l,m FROM t WHERE e>:hi ORDER BY l",
    "SELECT count(*) FROM t WHERE e=:hi",
    "SELECT l,count(*) FROM t WHERE s>=:lo GROUP BY l ORDER BY l",
    "SELECT l,c,m FROM t ORDER BY m DESC,l,s LIMIT 1",
    "SELECT s,m FROM t WHERE l='D' AND c='机械故障' ORDER BY s",
    "SELECT l,min(m) FROM t GROUP BY l ORDER BY l",
    "SELECT s FROM t WHERE l='A' AND c='电气故障' ORDER BY s",
    "SELECT count(*) FROM t WHERE l='D' AND c='点检'",
    "SELECT l,c,m FROM t WHERE m>=60 ORDER BY l,s",
]


def recheck(records):
    intervals = {}
    for event in records:
        start, end = event["start_min"], event["end_min"]
        key = event["line"], event["cause"], start, end
        if key in intervals:
            raise ValueError("Repeated event")
        intervals[key] = [i for i in range(7*DAY)
                          if start <= BEGIN+i and (end is None or BEGIN+i < end)]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE t(l TEXT,c TEXT,s INTEGER,e INTEGER,m INTEGER)")
        for num, query in enumerate(SQL, 1):
            left, right = WINDOWS.get(num, (0, 7*DAY))
            db.execute("DELETE FROM t")
            for key, ticks in intervals.items():
                m = sum(left <= i < right for i in ticks)
                if m:
                    db.execute("INSERT INTO t VALUES(?,?,?,?,?)", (*key, m))
            cur = db.execute(query, dict(lo=BEGIN, hi=END, sat=BEGIN+5*DAY))
            yield num, len(cur.description), [list(row) for row in cur]


class SecondEvaluationFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = cases.bundle()
        cls.events = cls.files["final29_events.json"]
        cls.questions = cls.files["final29.json"]
        cls.writes = cls.files["final29_writes.json"]

    def test_frozen_bytes(self):
        for name, rows in self.files.items():
            body = (cases.ROOT/"data"/name).read_bytes()
            self.assertEqual(body, cases.encode(rows))
            self.assertNotIn(b"\r", body)
            self.assertEqual(json.loads(body), rows)

    def test_schema_and_denominators(self):
        self.assertEqual([r["id"] for r in self.questions], [f"F{i:02}" for i in range(1,61)])
        self.assertEqual([r["id"] for r in self.writes], [f"X{i:02}" for i in range(1,11)])
        all_cases = self.questions + self.writes
        self.assertEqual(Counter(r["kind"] for r in all_cases), dict(query=40,clarify=10,refuse=10,write=10))
        self.assertEqual(len({r["question"] for r in all_cases}), 70)
        for q in all_cases:
            self.assertTrue(q["question"].strip())
            if q["kind"] in ("clarify", "refuse"):
                self.assertTrue(q["reason"].strip())
            if q["kind"] != "query":
                self.assertNotIn("rows", q)
                self.assertNotIn("columns", q)

    def test_calendar_and_boundaries(self):
        self.assertEqual((cases.LO,cases.HI), (BEGIN,END))
        self.assertEqual(len(self.events),45)
        self.assertEqual(self.events, sorted(self.events, key=lambda r: r["start_min"]))
        for line in "ABCD":
            seq = [r for r in self.events if r["line"] == line]
            for a,b in itertools.pairwise(seq):
                self.assertIsNotNone(a["end_min"])
                self.assertLessEqual(a["end_min"], b["start_min"])
        self.assertEqual(sum(r["end_min"] == BEGIN for r in self.events), 1)
        self.assertEqual(sum(r["start_min"] == END for r in self.events), 1)
        self.assertEqual(sum(r["end_min"] == END for r in self.events), 1)
        self.assertEqual(sum(r["end_min"] is None for r in self.events), 2)
        self.assertEqual(len(cases.clipped(self.events)), 42)

    def test_all_forty_queries_from_minute_ticks(self):
        self.assertEqual(len(SQL), 40)
        for num, width, rows in recheck(self.events):
            with self.subTest(num=num):
                q = self.questions[num-1]
                self.assertEqual(q["kind"], "query")
                self.assertEqual(width, len(q["columns"]))
                self.assertEqual(rows, q["rows"])
                self.assertEqual(q["ordered"], num in {
                    11,13,14,15,16,17,18,19,20,21,25,27,29,31,32,34,36,37,38,40})
                for row in q["rows"]:
                    for key, value in zip(q["columns"],row,strict=True):
                        self.assertIs(type(value), str if key in ("line", "cause") else int)

    def test_input_order_does_not_determine_output(self):
        self.assertEqual(cases.queries(self.events[::-1]), self.questions[:40])

    def test_sentinel_values(self):
        rows = {q["id"]:q["rows"] for q in self.questions[:40]}
        self.assertEqual(rows["F06"], [[2240,42]])
        self.assertEqual(rows["F24"], [[40+22]])
        self.assertEqual(rows["F25"], [["A",55],["B",38],["C",24],["D",27]])
        self.assertEqual(rows["F31"], [["等待物料",58],["等待物料",11]])
        self.assertEqual(rows["F35"], [["C","机械故障",148]])
        self.assertEqual(rows["F36"][0], [BEGIN-19,148])
        self.assertEqual(rows["F38"], [])
        self.assertEqual(rows["F39"], [[0]])


if __name__ == "__main__":
    unittest.main()
