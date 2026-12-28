"""Offline regression checks for the synthetic reporting database."""
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from sql_runtime import ReadOnlyDB, guard_sql


DATA = Path(__file__).resolve().parent / "data"
PARAMS = {"lo": 29963040, "hi": 29973120}
WINDOW = "start_min < :hi AND (end_min IS NULL OR end_min > :lo)"
MINUTES = "MIN(COALESCE(end_min, :hi), :hi) - MAX(start_min, :lo)"


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = json.loads((DATA / "dev_events.json").read_text(encoding="utf8"))

    def test_grouped_report_and_bound_values(self):
        with ReadOnlyDB(self.events) as db:
            before = db.fingerprint()
            totals = db.execute(
                f"SELECT COUNT(*), COALESCE(SUM({MINUTES}), 0), COUNT(DISTINCT line),"
                f" COUNT(DISTINCT cause) FROM downtime WHERE {WINDOW}", PARAMS)
            self.assertEqual(totals, [[32, 1475, 4, 5]])
            sql = (f"SELECT line, COUNT(*) AS stops, MAX({MINUTES}) AS longest"
                   f" FROM downtime WHERE {WINDOW} AND line IN (:line0,:line1)"
                   " GROUP BY line ORDER BY 2 DESC, 1 ASC LIMIT :top")
            self.assertEqual(db.execute(sql, {**PARAMS, "line0": "B", "line1": "C", "top": 1}),
                             [["B", 10, 65]])
            self.assertEqual(db.executions, 2)
            self.assertEqual(before, db.fingerprint())

    def test_positive_intersection_and_empty_result(self):
        sql = (f"SELECT DISTINCT line FROM downtime WHERE {WINDOW} AND "
               f"({MINUTES}) > :threshold ORDER BY 1 ASC")
        with ReadOnlyDB(self.events) as db:
            self.assertEqual(db.execute(sql, {**PARAMS, "threshold": 120}), [["A"]])
            self.assertEqual(db.execute(sql, {**PARAMS, "threshold": 720}), [])

    def test_ast_rejections_do_not_reach_sqlite(self):
        with ReadOnlyDB(self.events) as db:
            before = db.fingerprint()
            for sql in ("", "UPDATE downtime SET line = line WHERE 0",
                        "SELECT line FROM downtime; SELECT cause FROM downtime",
                        "SELECT * FROM downtime", "SELECT cost FROM downtime",
                        "SELECT line FROM other_table", "SELECT lower(line) FROM downtime",
                        "SELECT COUNT(*) FROM (SELECT line FROM downtime)",
                        "SELECT line FROM downtime " + " " * 8192):
                with self.subTest(sql=sql[:60]), self.assertRaises(ValueError):
                    db.execute(sql)
            self.assertEqual(db.executions, 0)
            self.assertEqual(before, db.fingerprint())

    def test_sqlite_independent_readonly_layers(self):
        with ReadOnlyDB(self.events) as db:
            before = db.fingerprint()
            self.assertTrue(db.readonly_probe())
            # Verify file mode without installing the AST guard or authorizer.
            with closing(sqlite3.connect(db._uri, uri=True)) as readonly:
                with self.assertRaises(sqlite3.OperationalError) as err:
                    readonly.execute("UPDATE downtime SET line = line WHERE 0")
                self.assertEqual(err.exception.sqlite_errorcode, sqlite3.SQLITE_READONLY)
            self.assertEqual(db.fingerprint(), before)

    def test_row_budget_and_recovery(self):
        with ReadOnlyDB(self.events, max_rows=2) as db:
            with self.assertRaisesRegex(ValueError, "budget"):
                db.execute("SELECT line FROM downtime")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM downtime"), [[35]])

    def test_step_budget_stops_query(self):
        with ReadOnlyDB(self.events, max_steps=1) as db:
            with self.assertRaisesRegex(ValueError, "interrupted"):
                db.execute("SELECT COUNT(*) FROM downtime")

    def test_deadline_and_recovery(self):
        with ReadOnlyDB(self.events, timeout_ms=250) as db:
            with patch("sql_runtime.time.monotonic", side_effect=[0.0, 1.0]):
                with self.assertRaisesRegex(ValueError, "budget|interrupted"):
                    db.execute("SELECT COUNT(*) FROM downtime")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM downtime"), [[35]])

    def test_bindings_and_limits(self):
        guard_sql("SELECT COUNT(*) FROM downtime WHERE line = :line0")
        with ReadOnlyDB(self.events) as db:
            with self.assertRaises(ValueError):
                db.execute("SELECT COUNT(*) FROM downtime WHERE line = :line0", {})
        for field in ("max_steps", "max_rows", "timeout_ms"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ReadOnlyDB(self.events, **{field: 0})


if __name__ == "__main__":
    unittest.main()
