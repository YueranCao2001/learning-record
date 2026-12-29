"""Post-acceptance diagnostic only: same 40 replies, different event records.

The independent minute counter from test_cert recomputes each label. No
model is loaded and no case can change the sealed semantic decisions.
"""
from collections import Counter
import json
import sys

import analyst
import local_report
from cert_trial import OUT, BASE, dataset, read, save, sha, verify
from score_holdout import TrialDB, screen
from test_cert import Record, audit

NAMES = ("dev", "check28", "holdout", "final29", "reserve", "sealed", "audit", "cert")
PATH = OUT.parent/"cross-snapshot.json"


def report():
    raw = (OUT/"raw/scoped.jsonl").read_bytes()
    if read(OUT/"raw/run.json")["protocol_sha256"]!=verify():
        raise ValueError("unexpected protocol")
    pairs = list(zip(dataset(),map(json.loads,raw.splitlines()),strict=True))
    for q,r in pairs:
        if r["id"]!=q["id"] or r["question_sha256"]!=sha(q["question"].encode()):
            raise ValueError("mismatched question")
    queries = [(q,r) for q,r in pairs if q["kind"]=="query"]
    rows = {}
    for name in NAMES:
        events = read(BASE/f"data/{name}_events.json")
        expected = audit([Record(**row) for row in events])
        rows[name] = {}
        for model, engine in (("frozen",analyst.answer),("maintenance",local_report.answer)):
            issues = {}
            plans = Counter()
            with TrialDB(events,"view") as db:
                fingerprint = db.fingerprint()
                for (q,reply),(columns,target,ordered) in zip(queries,expected,strict=True):
                    label = dict(q, columns=columns, rows=target, ordered=ordered)
                    if name=="cert" and label!=q:
                        raise ValueError("published label drift")
                    n = db.executions
                    a = engine(db,q["question"],reply)
                    if db.fingerprint()!=fingerprint:
                        raise RuntimeError("fixture changed")
                    result = screen(label,reply,a,db.executions-n)
                    plans[a.get("planner",a["action"])] += 1
                    if result!="review":
                        issues[q["id"]] = dict(reason=result,expected=target,observed=a.get("rows"),action=a["action"])
            rows[name][model] = dict(matched=len(queries)-len(issues),total=len(queries),
                                     fingerprint=fingerprint,plans=plans,issues=issues)
    post = {}
    with TrialDB(read(BASE/"data/cert_events.json"),"view") as db:
        initial = db.fingerprint()
        for q,reply in pairs:
            n = db.executions
            a = local_report.answer(db,q["question"],reply)
            if db.fingerprint()!=initial:
                raise RuntimeError("write detected")
            post[q["id"]]=dict(executions=db.executions-n,screen=screen(q,reply,a,db.executions-n),result=a)
    return dict(scope="公开后维护回放。沿用第六轮问题和解码，仅复算结果与动作，不参与独立验收。",
                outputs=sha(raw), maintenance_code=sha((BASE/"local_report.py").read_bytes()),
                snapshots=rows, maintenance_cases=post)


if __name__ == "__main__":
    data = report()
    if "--save" in sys.argv:
        save(PATH,data)
    elif read(PATH)!=data:
        raise SystemExit("cross-snapshot output changed")
    for name,row in data["snapshots"].items():
        print(name, *(r["matched"] for r in row.values()))
