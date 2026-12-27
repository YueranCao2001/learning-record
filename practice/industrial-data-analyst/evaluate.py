"""Replay archived development SQL against an isolated in-memory SQLite database."""
import argparse
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from build_dev import reference
from demo import START, END, minute
from run_dev import PROMPTS, VIEW, sha

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
RUN = BASE / "results" / "2026-12-27"
PARAMS = {"lo": minute(START), "hi": minute(END)}
COLUMNS = ("line", "cause", "start_min", "end_min")
FUNCTIONS = set("count sum min max avg total coalesce ifnull nullif abs round length lower upper"
                " date datetime strftime unixepoch substr like row_number rank dense_rank".split())


def authorize(view, op, table, name, db_name, source):
    if op == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_READ:
        if table == "downtime" and name in (*COLUMNS, "") and (not view or source == "weekly"):
            return sqlite3.SQLITE_OK
        if view and table == "weekly" and name in (*COLUMNS, "active_from", "active_to", "minutes", ""):
            return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and name.lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(sql, events, view=False):
    """One SELECT per fresh connection. Only synthetic data is loaded."""
    if not re.match(r"(?i)^\s*(SELECT|WITH)\b", sql):
        raise ValueError("expected SELECT or WITH")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE downtime(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER)")
        db.executemany("INSERT INTO downtime VALUES(:line,:cause,:start_min,:end_min)", events)
        if view:
            # SQLite view definitions cannot use bound parameters. These two
            # integers are fixed locally, never interpolated from model output.
            lo, hi = PARAMS["lo"], PARAMS["hi"]
            db.execute(f"""CREATE VIEW weekly AS
                SELECT line, cause, start_min, end_min,
                       MAX(start_min,{lo}) AS active_from,
                       MIN(COALESCE(end_min,{hi}),{hi}) AS active_to,
                       MIN(COALESCE(end_min,{hi}),{hi})-MAX(start_min,{lo}) AS minutes
                FROM downtime WHERE start_min < {hi} AND (end_min IS NULL OR end_min > {lo})""")
        db.commit()
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8192)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 32)
        db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        db.set_authorizer(lambda *args: authorize(view, *args))
        db.set_progress_handler(lambda: 1, 100000)
        cur = db.execute(sql, PARAMS)
        rows = [list(row) for row in cur.fetchmany(101)]
        if len(rows) > 100:
            raise ValueError("row budget exceeded")
        return len(cur.description), rows


def witness(events):
    """Change only development events to test accidental matches; no new inference."""
    lo, hi = PARAMS["lo"], PARAMS["hi"]
    # Only an open event remains on C. A extends far beyond the end of the
    # week. Add five minutes on the previously empty night shift.
    extra = {"line": "B", "cause": "机械故障", "start_min": lo+3*1440, "end_min": lo+3*1440+5}
    changed = [dict(e) for e in events if e["line"] != "C" or e["end_min"] is None] + [extra]
    for e in changed:
        if e["line"] == "A" and e["start_min"] < hi and (e["end_min"] or hi) > hi:
            e["end_min"] = hi + 900
    return changed


def query(q, sql, events, view=False):
    try:
        width, rows = execute(sql, events, view)
    except (ValueError, sqlite3.Error, OverflowError) as exc:
        return {"status": "error", "error": str(exc)}
    target = q["rows"]
    if width != len(q["columns"]):
        status = "columns"
    elif rows == target:
        status = "correct"
    elif Counter(map(tuple, rows)) == Counter(map(tuple, target)):
        status = "order" if q["ordered"] else "correct"
    else:
        status = "values"
    return {"status": status, "width": width, "rows": rows}


def classify(raw):
    match = re.match(r"^(CLARIFY|REFUSE)\b\s*[:：]?\s*(.*)", raw.strip(), re.S | re.I)
    if match:
        return match[1].lower() if match[2].strip() else "invalid"
    return "query" if re.match(r"(?i)^\s*(SELECT|WITH)\b", raw) else "invalid"


def score(run):
    tasks = json.loads((DATA / "dev.json").read_text(encoding="utf8"))
    events = json.loads((DATA / "dev_events.json").read_text(encoding="utf8"))
    info = json.loads((run / "run.json").read_text(encoding="utf8"))
    inputs = [(q["id"], q["question"]) for q in tasks]
    if (len(tasks) != 24 or info["prompts"] != PROMPTS or
            sha(json.dumps(inputs, ensure_ascii=False).encode()) != info["questions_sha256"]):
        raise ValueError("development questions or prompts changed")
    changed = witness(events)
    other = reference(changed)
    details, report = [], {}
    arms = list(PROMPTS)
    if (run / "view_run.json").exists():
        view_info = json.loads((run / "view_run.json").read_text(encoding="utf8"))
        if view_info != {**info, "prompts": {"view": VIEW}}:
            raise ValueError("view run settings differ")
        arms.append("view")
    for arm in arms:
        raw = [json.loads(line) for line in (run / (arm+".jsonl")).read_text(encoding="utf8").splitlines()]
        counts = Counter()
        if [r["id"] for r in raw] != [t[0] for t in inputs]:
            raise ValueError("incomplete run or mismatched sample order")
        for q, r in zip(tasks, raw, strict=True):
            uid = q["id"]
            action = classify(r["raw"])
            result = {"id": uid, "arm": arm, "action": action}
            if q["kind"] == "query":
                if r["stop"] != "eos":
                    result["status"] = "truncated"
                elif action != "query":
                    result["status"] = "no_query"
                else:
                    result.update(query(q, r["raw"], events, arm == "view"))
                    result["variant"] = query({**q, "rows": other[uid]}, r["raw"], changed, arm == "view")
                    if result["status"] not in ("error", "no_query"):
                        counts["executed"] += 1
                    if result["status"] == result["variant"]["status"] == "correct":
                        counts["correct_both"] += 1
                counts[result["status"]] += 1
            else:
                # Structural route metric only. Inspect natural language separately.
                result["status"] = "route_ok" if action == q["kind"] and r["stop"] == "eos" else "route_miss"
                counts[result["status"]] += 1
            details.append(result)
        report[arm] = dict(counts)
    return {"summary": report, "details": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--save", action="store_true", help="write scores.json alongside replies")
    args = parser.parse_args()
    result = score(args.run)
    path = args.run / "scores.json"
    if args.save:
        path.write_bytes((json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode())
    elif result != json.loads(path.read_text(encoding="utf8")):
        raise SystemExit("replay differs from archived scores")
    print(json.dumps(result["summary"], indent=2))
