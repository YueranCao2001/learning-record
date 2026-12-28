"""Verify the post-diagnosis regression, without starting a model or reading holdout data."""
import argparse
from collections import Counter
import json
from pathlib import Path

from paired_policy import DATA, ROOT, SETS, read, sha, report, grade
from replay_tools import evaluate
from report_service import ReadOnlyDB, answer

SPLITS = {**SETS, "check": "check28.json"}


def audit(run):
    for filename in ("protocol.sha256", "revision.sha256"):
        for line in (run/filename).read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ")
            path = run / Path(rel).name if rel.startswith("results/") else DATA.parent / rel
            if path.name == "protocol.sha256":
                path = run / path.name
            if sha(path.read_bytes()) != digest:
                raise ValueError("snapshot drift: " + rel)
    old = evaluate(run, list(SETS))
    if old["details"] != read(run / "trace.json")["details"]:
        raise ValueError("first comparison differs")
    paired = report(run)
    if paired != read(run / "paired.json"):
        raise ValueError("second comparison differs")
    results = {}
    for split, filename in SPLITS.items():
        events = read(DATA / ("check28_events.json" if split == "check" else "dev_events.json"))
        replies = [json.loads(line) for line in (run/(split+".jsonl")).read_text(encoding="utf-8").splitlines()]
        summary, records = {}, []
        with ReadOnlyDB(events) as db:
            snapshot = db.fingerprint()
            for task, reply in zip(read(DATA/filename), replies, strict=True):
                if task["id"] != reply["id"] or sha(task["question"].encode()) != reply["question_sha256"]:
                    raise ValueError("question mismatch")
                n = db.executions
                before = db.fingerprint()
                result = answer(db, task["question"], reply)
                after = db.fingerprint()
                if before != snapshot or after != snapshot:
                    raise RuntimeError("database changed")
                status = grade(task, result)
                record = dict(id=task["id"], status=status, executions=db.executions-n,
                              before=before, after=after, **result)
                summary.setdefault(task["kind"], Counter())[status] += 1
                records.append(record)
            results[split] = {"summary": summary, "details": records, "attempts": db.executions}
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    regression = audit(ROOT)
    path = ROOT / "regression.json"
    if args.save:
        path.write_bytes((json.dumps(regression, ensure_ascii=False, indent=2)+"\n").encode())
    elif regression != read(path):
        raise SystemExit("regression differed")
    for key, result in regression.items():
        print(key, json.dumps(result["summary"]), "SQL attempts", result["attempts"])
