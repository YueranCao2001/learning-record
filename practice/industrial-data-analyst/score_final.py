"""Replay a second frozen comparison. 'tool' is the V2 system in the shared scoring schema."""
import argparse
from collections import Counter
import json
from pathlib import Path

from final_protocol import BASE, ROOT, SIZES, read, save, sha, tasks, verify
from scoped_sql import answer
from score_holdout import TrialDB, evaluate_one, finalize, screen


def candidate(q, reply, db):
    if reply["id"] != q["id"] or reply["question_sha256"] != sha(q["question"].encode()):
        raise ValueError("question mismatch")
    before, count = db.fingerprint(), db.executions
    result = answer(db, q["question"], reply)
    after = db.fingerprint()
    if before != after:
        raise RuntimeError("read-only invariant violated")
    n = db.executions - count
    return dict(before=before, after=after, executions=n, result=result,
                screen=screen(q, reply, result, n))


def replay(folder=ROOT/"raw"):
    if read(folder/"run.json")["protocol_sha256"] != verify():
        raise ValueError("wrong protocol")
    bank = tasks()
    rows = {q["id"]: dict(kind=q["kind"], topic=q.get("topic", "")) for q in bank}
    if len(rows) != len(bank) or Counter(q["kind"] for q in bank) != SIZES:
        raise ValueError("unexpected case count or duplicate ID")
    checks = {}
    for arm, filename in (("view", "view"), ("tool", "scoped")):
        raw = (folder/(filename+".jsonl")).read_bytes()
        checks[arm] = sha(raw)
        replies = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        with TrialDB(read(BASE/"data/final29_events.json"), "view") as db:
            for q, reply in zip(bank, replies, strict=True):
                rows[q["id"]][arm] = (evaluate_one("view", q, reply, db) if arm == "view"
                                      else candidate(q, reply, db))
    if len({row[a]["before"] for row in rows.values() for a in checks}) != 1:
        raise ValueError("inconsistent fixture")
    return dict(reply_sha256=checks, cases=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT/"raw")
    cli.add_argument("--review", type=Path, default=ROOT/"review.json")
    cli.add_argument("--screen", action="store_true")
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    data = replay(args.run)
    if not args.screen:
        data = finalize(data, read(args.review))
        print(json.dumps(data["summary"], indent=2))
    if args.save:
        save(args.save, data)
    elif args.screen:
        cli.error("use --save with --screen")
    elif data != read(ROOT/"scores.json"):
        raise SystemExit("archived scores differ")
