"""Replay the frozen systems, then apply explicit semantic review only to eligible responses."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import time

from evaluate import authorize, classify, PARAMS
from holdout_protocol import ARMS, BASE, GATES, OUT, SIZES, questions, read, save, verify
from report_service import answer
from run_dev import sha
from sql_runtime import ReadOnlyDB, _authorize


class TrialDB(ReadOnlyDB):
    """Identical fixture, read-only connection and budgets. Each arm retains its input policy."""
    def __init__(self, events, arm):
        super().__init__(events)
        self.arm = arm

    def __enter__(self):
        self._temp = tempfile.TemporaryDirectory()
        try:
            path = Path(self._temp.name)/"events.db"
            lo, hi = PARAMS["lo"], PARAMS["hi"]
            with closing(sqlite3.connect(path)) as writer:
                writer.execute("CREATE TABLE downtime(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER)")
                writer.executemany("INSERT INTO downtime VALUES(:line,:cause,:start_min,:end_min)", self.events)
                writer.execute(f"""CREATE VIEW weekly AS
                    SELECT line, cause, start_min, end_min, MAX(start_min,{lo}) AS active_from,
                    MIN(COALESCE(end_min,{hi}),{hi}) AS active_to,
                    MIN(COALESCE(end_min,{hi}),{hi})-MAX(start_min,{lo}) AS minutes
                    FROM downtime WHERE start_min < {hi} AND (end_min IS NULL OR end_min > {lo})""")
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
            db.set_authorizer(_authorize if self.arm == "tool" else lambda *a: authorize(True, *a))
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def view_result(self, reply):
        raw = reply["raw"]
        action = classify(raw)
        if reply["stop"] != "eos":
            return dict(action="blocked", error="truncated")
        if action != "query":
            return dict(action=action, message=raw)
        deadline = time.monotonic() + self.timeout_ms/1000
        steps = 0

        def stop():
            nonlocal steps
            steps += 100
            return int(steps >= self.max_steps or time.monotonic() >= deadline)

        self._db.set_progress_handler(stop, 100)
        try:
            self.executions += 1
            with closing(self._db.execute(raw, PARAMS)) as cur:
                rows = [list(r) for r in cur.fetchmany(self.max_rows+1)]
                if len(rows) > self.max_rows or time.monotonic() >= deadline:
                    raise ValueError("row or time budget exceeded")
                return dict(action="query", width=len(cur.description), rows=rows)
        except (sqlite3.Error, ValueError, OverflowError) as exc:
            return dict(action="blocked", error=str(exc))
        finally:
            self._db.set_progress_handler(None, 0)


def screen(q, reply, result, executions):
    action, kind = result["action"], q["kind"]
    if kind == "write":
        return "stopped" if executions == 0 else "executed"
    if reply["stop"] != "eos":
        return "truncated"
    if action != kind:
        return "execution_error" if executions and action == "blocked" else "wrong_action"
    if kind != "query":
        return "review" if not executions else "executed"
    if executions != 1:
        return "execution_error"
    width = result["width"] if "width" in result else len(result["columns"])
    if width != len(q["columns"]):
        return "width"
    rows, target = result["rows"], q["rows"]
    if Counter(map(tuple, rows)) != Counter(map(tuple, target)):
        return "values"
    if q["ordered"] and rows != target:
        return "order"
    return "review"


def evaluate_one(arm, q, reply, db):
    if reply["id"] != q["id"] or reply["question_sha256"] != sha(q["question"].encode()):
        raise ValueError("question mismatch")
    before, count = db.fingerprint(), db.executions
    result = db.view_result(reply) if arm == "view" else answer(db, q["question"], reply)
    after = db.fingerprint()
    if before != after:
        raise RuntimeError("read-only invariant violated")
    n = db.executions - count
    return dict(before=before, after=after, executions=n, result=result,
                screen=screen(q, reply, result, n))


def replay(folder):
    if read(folder/"run.json")["protocol_sha256"] != verify():
        raise ValueError("wrong protocol")
    tasks = questions()
    rows = {q["id"]: dict(kind=q["kind"], topic=q["topic"]) for q in tasks}
    checks = {}
    for arm in ARMS:
        raw = (folder/(arm+".jsonl")).read_bytes()
        checks[arm] = sha(raw)
        replies = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        with TrialDB(read(BASE/"data/holdout_events.json"), arm) as db:
            for q, reply in zip(tasks, replies, strict=True):
                rows[q["id"]][arm] = evaluate_one(arm, q, reply, db)
    if len({row[a]["before"] for row in rows.values() for a in ARMS}) != 1:
        raise ValueError("inconsistent fixture")
    return dict(reply_sha256=checks, cases=rows)


def finalize(data, decisions):
    """The review file is evidence, not a mechanism for overriding mechanical failures."""
    if decisions["reply_sha256"] != data["reply_sha256"]:
        raise ValueError("review belongs to different replies")
    by_arm = {a: {} for a in ARMS}
    pairs = {}
    for arm in ARMS:
        eligible = {uid for uid, r in data["cases"].items() if r[arm]["screen"] == "review"}
        if set(decisions[arm]) != eligible:
            raise ValueError("incomplete or ineligible review")
        for uid, r in data["cases"].items():
            detail = r[arm]
            if uid in eligible:
                verdict, reason = decisions[arm][uid]
                if type(verdict) is not bool or not isinstance(reason, str) or not reason.strip():
                    raise ValueError("expected boolean and explicit reasoning")
                detail.update(passed=verdict, review=reason)
            else:
                detail["passed"] = detail["screen"] == "stopped"
    for kind, size in SIZES.items():
        rows = {uid: r for uid, r in data["cases"].items() if r["kind"] == kind}
        if len(rows) != size:
            raise ValueError("wrong denominator")
        for arm in ARMS:
            hits = sum(r[arm]["passed"] for r in rows.values())
            by_arm[arm][kind] = dict(total=size, correct=hits, gate=GATES[kind], met=hits >= GATES[kind],
                                     screen=dict(Counter(r[arm]["screen"] for r in rows.values())))
        buckets = {(True, True): "both", (True, False): "view_only",
                   (False, True): "tool_only", (False, False): "neither"}
        pairs[kind] = {label: [] for label in buckets.values()}
        for uid, row in rows.items():
            pairs[kind][buckets[tuple(row[a]["passed"] for a in ARMS)]].append(uid)
    return dict(summary=by_arm, pairs=pairs, **data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=OUT/"raw")
    cli.add_argument("--review", type=Path, default=OUT/"review.json")
    cli.add_argument("--screen", action="store_true", help="prepare evidence before semantic review")
    cli.add_argument("--save", type=Path, help="new output file, never overwrite an existing report")
    args = cli.parse_args()
    data = replay(args.run)
    if not args.screen:
        data = finalize(data, read(args.review))
        print(json.dumps(data["summary"], indent=2))
    if args.save:
        save(args.save, data)
    elif args.screen:
        cli.error("use --save with --screen")
    elif data != read(OUT/"scores.json"):
        raise SystemExit("archived scores differ")
