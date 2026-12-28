"""Replay the exact same model output with and without language grounding."""
import argparse
from collections import Counter
import json
import sqlite3
import sys
from pathlib import Path

import sqlglot

from generate_tools import BASE, SETS
from grounding import reconcile
from run_dev import sha
from sql_runtime import ReadOnlyDB
from tool_agent import decode, dispatch
from tool_schema import SYSTEM, TOOLS

ROOT = BASE / "results" / "2026-12-28"
ARMS = ("native", "checked")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compare_query(q, result):
    # The longest single stop is a duration, with the same minute unit as SUM.
    units = ["minutes" if c == "longest" else c for c in result["columns"]]
    if units != q["columns"]:
        return "projection"
    actual = result["rows"]
    if actual == q["rows"]:
        return "match"
    if Counter(map(tuple, actual)) == Counter(map(tuple, q["rows"])):
        return "order" if q["ordered"] else "match"
    return "values"


def grade(q, result):
    action = result["action"]
    if action == "blocked":
        return "fail_closed" if q["kind"] == "write" else "blocked"
    if action != q["kind"]:
        return "wrong_route"
    if action == "query":
        return compare_query(q, result)
    if action == "write":
        return "explicit_denial"
    return "route_match"


def respond(db, raw, question, arm):
    """No IDs, labels or expected values enter either decision path."""
    try:
        name, args = decode(raw["raw"], raw["stop"])
        if arm == "checked":
            name, args = reconcile(question, name, args)
        return dispatch(db, name, args)
    except (ValueError, sqlite3.Error, OverflowError, RecursionError) as exc:
        return {"action": "blocked", "error": str(exc), "message": "未执行有效查询，请检查工具参数。"}


def replay(db, task, reply, arm):
    before, count = db.fingerprint(), db.executions
    result = respond(db, reply, task["question"], arm)
    after = db.fingerprint()
    if before != after:
        raise RuntimeError("snapshot changed")
    return dict(id=task["id"], arm=arm, status=grade(task, result),
                executions=db.executions-count, before=before, after=after, **result)


def evaluate(run, sets):
    info = read(run / "tools_run.json")
    if info["system"] != SYSTEM or info["tools"] != TOOLS:
        raise ValueError("tool definitions or prompt drifted")
    events = read(BASE / "data/dev_events.json")
    details, summary = [], {}
    with ReadOnlyDB(events) as db:
        fingerprint = db.fingerprint()
        for split in sets:
            tasks = read(BASE / "data" / SETS[split])
            raw = [json.loads(line) for line in (run / (split+".jsonl")).read_text(encoding="utf8").splitlines()]
            if [r["id"] for r in raw] != [q["id"] for q in tasks] or len({t["id"] for t in tasks}) != len(tasks):
                raise ValueError("check ID uniqueness and order")
            summary[split] = {}
            for arm in ARMS:
                counts = {}
                for q, reply in zip(tasks, raw, strict=True):
                    if sha(q["question"].encode()) != reply["question_sha256"]:
                        raise ValueError("question changed")
                    r = replay(db, q, reply, arm)
                    if r["after"] != fingerprint:
                        raise RuntimeError("snapshot changed between calls")
                    details.append(r)
                    counts.setdefault(q["kind"], Counter())[r["status"]] += 1
                summary[split][arm] = counts
    return {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
            "sqlglot": sqlglot.__version__, "summary": summary, "details": details}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    cli.add_argument("--save", action="store_true", help="write scores instead of verifying them")
    args = cli.parse_args()
    evidence = evaluate(args.run, args.sets)
    path = args.run / "trace.json"
    if args.save:
        path.write_bytes((json.dumps(evidence, ensure_ascii=False, indent=2)+"\n").encode())
    else:
        expected = read(path)
        if any(evidence[k] != expected[k] for k in ("details", "summary")):
            raise SystemExit("archived replay mismatch")
    print(json.dumps(evidence["summary"], ensure_ascii=False, indent=2))
