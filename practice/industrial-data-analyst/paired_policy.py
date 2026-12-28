"""Compare a raw tool call, initial check and revised scope on identical replies."""
import argparse
from collections import Counter
from pathlib import Path
import json

from build_dev import reference
from evaluate import witness
from generate_tools import SETS, BASE
from replay_tools import ROOT, grade, read, replay, sha, SYSTEM, TOOLS
from scope_policy import scoped
from sql_runtime import ReadOnlyDB

ARMS = ("native", "checked", "scoped")
DATA = BASE / "data"


def score_set(tasks, events, replies):
    if len(tasks) != len({q["id"] for q in tasks}):
        raise ValueError("duplicate task id")
    summary, rows = {}, []
    with ReadOnlyDB(events) as db:
        original = db.fingerprint()
        for arm in ARMS:
            counts = {}
            for q, reply in zip(tasks, replies, strict=True):
                if q["id"] != reply["id"] or sha(q["question"].encode()) != reply["question_sha256"]:
                    raise ValueError("task and reply do not match")
                if arm == "scoped":
                    before, n = db.fingerprint(), db.executions
                    answer = scoped(db, q["question"], reply)
                    record = dict(id=q["id"], arm=arm, status=grade(q, answer),
                                  executions=db.executions-n, before=before, after=db.fingerprint(), **answer)
                else:
                    record = replay(db, q, reply, arm)
                if record["before"] != original or record["after"] != original:
                    raise RuntimeError("schema or content changed")
                counts.setdefault(q["kind"], Counter())[record["status"]] += 1
                rows.append(record)
            summary[arm] = counts
    return summary, rows


def report(run):
    info = read(run / "tools_run.json")
    if info["system"] != SYSTEM or info["tools"] != TOOLS:
        raise ValueError("protocol changed")
    dev = read(DATA / "dev_events.json")
    groups = {}
    for split, filename in {**SETS, "check": "check28.json"}.items():
        tasks = read(DATA / filename)
        replies = [json.loads(line) for line in (run / (split+".jsonl")).read_text(encoding="utf8").splitlines()]
        events = read(DATA / "check28_events.json") if split == "check" else dev
        summary, rows = score_set(tasks, events, replies)
        groups[split] = {"summary": summary, "details": rows}
        if split == "dev":
            variant = witness(dev)
            targets = reference(variant)
            pairs = [({**q, "rows": targets[q["id"]]}, r) for q, r in zip(tasks, replies, strict=True)
                     if q["kind"] == "query"]
            s, d = score_set([q for q, _ in pairs], variant, [r for _, r in pairs])
            groups["variant"] = {"summary": s, "details": d}
    with ReadOnlyDB(dev) as db:
        before = db.fingerprint()
        rejected = db.readonly_probe()
        after = db.fingerprint()
        if not rejected or before != after:
            raise RuntimeError("read-only probe failed")
    return {"groups": groups, "readonly": {"before": before, "after": after, "probe_denied": rejected}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    results = report(args.run)
    path = args.run / "paired.json"
    if args.save:
        path.write_bytes((json.dumps(results, ensure_ascii=False, indent=2)+"\n").encode())
    elif results != read(path):
        raise SystemExit("replay mismatch")
    for name, group in results["groups"].items():
        print(name, json.dumps(group["summary"]))
