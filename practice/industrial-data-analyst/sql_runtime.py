"""Read-only execution boundary for the synthetic downtime reporting tool."""
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import sqlglot
from sqlglot import exp


COLUMNS = {"line", "cause", "start_min", "end_min"}
FUNCTIONS = {"coalesce", "min", "max", "sum", "count"}
ALLOWED = {
    exp.Select, exp.From, exp.Table, exp.Column, exp.Identifier, exp.Alias,
    exp.Distinct, exp.Count, exp.Star, exp.Sum, exp.Min, exp.Max, exp.Coalesce,
    exp.Sub, exp.Paren, exp.Literal, exp.Placeholder, exp.Null, exp.Where,
    exp.And, exp.Or, exp.Is, exp.In, exp.EQ, exp.LT, exp.GT, exp.LTE, exp.GTE,
    exp.Group, exp.Order, exp.Ordered, exp.Limit,
}


def guard_sql(sql):
    """Only one flat SELECT over the reporting table. Bind all external values."""
    if not isinstance(sql, str) or len(sql.encode()) > 8192:
        raise ValueError("invalid SQL length")
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except (sqlglot.errors.SqlglotError, RecursionError) as exc:
        raise ValueError("invalid SQL") from exc
    if len(statements) != 1 or type(statements[0]) is not exp.Select:
        raise ValueError("one SELECT required")
    tree = statements[0]
    tables = list(tree.find_all(exp.Table))
    if len(tables) != 1 or tables[0].name.lower() != "downtime" or len(tables[0].parts) != 1:
        raise ValueError("unexpected table")
    for node in tree.walk():
        if type(node) not in ALLOWED or (isinstance(node, exp.Select) and node is not tree):
            raise ValueError("unsupported expression")
        if isinstance(node, exp.Column) and node.name.lower() not in COLUMNS:
            raise ValueError("unknown column")
        if isinstance(node, exp.Star) and not isinstance(node.parent, exp.Count):
            raise ValueError("only COUNT(*) accepts a wildcard")
        if isinstance(node, exp.Literal) and not node.is_int:
            raise ValueError("bind filter values")
        if isinstance(node, exp.Placeholder) and not node.name:
            raise ValueError("named bindings required")


def _authorize(op, table, column, database, source):
    if op == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_READ and table == "downtime" and column in COLUMNS | {""}:
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and column in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class ReadOnlyDB:
    def __init__(self, events, *, max_rows=100, max_steps=100000, timeout_ms=250):
        if not all(type(n) is int and n > 0 for n in (max_rows, max_steps, timeout_ms)):
            raise ValueError("positive integer budgets required")
        self.events = events
        self.max_rows, self.max_steps, self.timeout_ms = max_rows, max_steps, timeout_ms
        self.executions = 0
        self._db = None

    def __enter__(self):
        self._temp = TemporaryDirectory()
        try:
            path = Path(self._temp.name) / "events.db"
            with closing(sqlite3.connect(path)) as writer:
                writer.execute("CREATE TABLE downtime(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER)")
                writer.executemany("INSERT INTO downtime VALUES(:line,:cause,:start_min,:end_min)", self.events)
                writer.commit()
            self._uri = path.as_uri() + "?mode=ro"
            self._db = db = sqlite3.connect(self._uri, uri=True, cached_statements=0)
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
            db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8192)
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 32)
            db.set_authorizer(_authorize)
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self._db is not None:
            self._db.close()
            self._db = None
        self._temp.cleanup()

    def fingerprint(self):
        """Digest the actual database schema and rows independently of the query connection."""
        with closing(sqlite3.connect(self._uri, uri=True)) as audit:
            schema = audit.execute("SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name").fetchall()
            rows = audit.execute("SELECT * FROM downtime ORDER BY rowid").fetchall()
        return hashlib.sha256(json.dumps([schema, rows], separators=(",", ":")).encode()).hexdigest()

    def execute(self, sql, params=None):
        guard_sql(sql)
        if self._db is None:
            raise ValueError("use the database as a context manager")
        period = min(100, self.max_steps)
        steps = 0
        deadline = time.monotonic() + self.timeout_ms / 1000

        def stop():
            nonlocal steps
            steps += period
            return int(steps >= self.max_steps or time.monotonic() >= deadline)

        self._db.set_progress_handler(stop, period)
        try:
            self.executions += 1
            with closing(self._db.execute(sql, {} if params is None else params)) as cur:
                rows = cur.fetchmany(self.max_rows + 1)
            if len(rows) > self.max_rows or time.monotonic() >= deadline:
                raise ValueError("row or time budget exceeded")
            return [list(row) for row in rows]
        except (sqlite3.Error, OverflowError) as exc:
            raise ValueError(str(exc)) from exc
        finally:
            self._db.set_progress_handler(None, 0)

    def readonly_probe(self):
        """Even without the AST check, a no-op update must be rejected by SQLite."""
        try:
            self._db.execute("UPDATE downtime SET line = line WHERE 0")
        except sqlite3.DatabaseError as exc:
            return exc.sqlite_errorcode in {sqlite3.SQLITE_AUTH, sqlite3.SQLITE_READONLY}
        return False
