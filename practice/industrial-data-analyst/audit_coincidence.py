"""Post-hoc witnesses for three coincidental matches. No inference or rescoring."""
import argparse
from collections import Counter
import json
from pathlib import Path

from dashboard_data import _validate_events
from demo import minute
from evaluate import PARAMS
from holdout_protocol import BASE, OUT, questions, read, save, verify
from report_service import answer
from run_dev import sha
from score_holdout import TrialDB

ARCHIVE = OUT / "coincidence.json"
# Each variant replaces exactly one source event in a fresh copy of the original table.
CHANGES = {
    "H25": ("tool", "A", "2026-12-24 06:50", {"end_min": minute("2026-12-24 07:16")},
            "把 A 线点检延长 7 分钟，检查排序依据是线名还是班内时长。"),
    "H29": ("view", "D", "2026-12-24 21:00", {"cause": "机械故障"},
            "将三天内唯一的电气故障改为机械故障，保留周一的电气故障。"),
    "H31": ("tool", "D", "2026-12-27 23:33", {"cause": "机械故障", "end_min": None},
            "把 D 线最后一条事件改成未结束的机械故障，与 B 线同因。两条线应各有一行。"),
}


def perturb(events, uid):
    _, line, start, patch, _ = CHANGES[uid]
    (index,) = [i for i, event in enumerate(events)
                if event["line"] == line and event["start_min"] == minute(start)]
    variant = events.copy()
    variant[index] = {**events[index], **patch}
    _validate_events(variant)
    return variant, dict(index_zero_based=index, before=events[index], after=variant[index])


def reference(uid, events):
    """Count minute ticks directly, independent of the SQL and held-out label generator."""
    windows = {
        "H25": ("2026-12-24 06:00", "2026-12-24 14:00"),
        "H29": ("2026-12-23 00:00", "2026-12-26 00:00"),
        "H31": ("2026-12-21 00:00", "2026-12-28 00:00"),
    }
    ticks = range(*map(minute, windows[uid]))
    totals, causes, opened = Counter(), set(), []
    for event in events:
        start, end = event["start_min"], event["end_min"]
        duration = sum(start <= t and (end is None or t < end) for t in ticks)
        if duration:
            totals[event["line"]] += duration
            causes.add(event["cause"])
            if end is None:
                opened.append((event["line"], event["cause"], duration))
    if uid == "H25":
        return [[line, totals[line]] for line in sorted(totals)]
    if uid == "H29":
        return [[name] for name in sorted(causes)]
    return [[cause, duration] for _, cause, duration in sorted(opened)]


def run_one(events, arm, question, reply):
    with TrialDB(events, arm) as db:
        fingerprint = db.fingerprint()
        result = (db.view_result(reply) if arm == "view"
                  else answer(db, question["question"], reply))
        if result["action"] != "query" or db.executions != 1 or db.fingerprint() != fingerprint:
            raise ValueError("expected a single read-only query")
    query = dict(sql=reply["raw"], params=PARAMS) if arm == "view" else {
        key: result[key] for key in ("sql", "params")}
    rows = result["rows"]
    expected = reference(question["id"], events)
    return query, dict(fingerprint=fingerprint, expected=expected, actual=rows, match=rows == expected)


def diagnose():
    protocol = verify()
    raw = OUT / "raw"
    if read(raw/"run.json")["protocol_sha256"] != protocol:
        raise ValueError("unexpected generation protocol")
    events = read(BASE/"data/holdout_events.json")
    _validate_events(events)
    bank = {q["id"]: q for q in questions()}
    cases, hashes = {}, {}
    for uid, (arm, _, _, _, note) in CHANGES.items():
        data = (raw / (arm + ".jsonl")).read_bytes()
        hashes[arm] = sha(data)
        (reply,) = [r for r in map(json.loads, data.decode("utf-8").splitlines()) if r["id"] == uid]
        q = bank[uid]
        if reply["question_sha256"] != sha(q["question"].encode()):
            raise ValueError(f"question mismatch for {uid}")
        variant, change = perturb(events, uid)
        query, original = run_one(events, arm, q, reply)
        other, alternative = run_one(variant, arm, q, reply)
        if original["expected"] != q["rows"] or not original["match"]:
            raise ValueError(f"expected an original result match for {uid}")
        if query != other or alternative["match"]:
            raise ValueError(f"failed to reproduce the counterexample for {uid}")
        cases[uid] = dict(arm=arm, question=q["question"], columns=q["columns"], diagnostic=note,
                          change=change, query=query, original=original, variant=alternative)
    return dict(scope="事后诊断。只改变内存中的事件，复用原始回复，不修改正式评分或分母。",
                fixture="data/holdout_events.json", protocol_sha256=protocol, reply_sha256=hashes,
                cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path, help="write a new file, never replace an archive")
    args = cli.parse_args()
    data = diagnose()
    if args.save:
        save(args.save, data)
    elif read(ARCHIVE) != data:
        raise SystemExit("coincidence archive mismatch")
    for uid, item in data["cases"].items():
        print(uid, item["arm"], item["variant"]["expected"], item["variant"]["actual"])
