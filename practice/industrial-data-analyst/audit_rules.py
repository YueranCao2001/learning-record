"""Isolate the effect of reconciliation on saved calls. No new inference or scoring changes."""
import argparse
import json

from holdout_protocol import BASE, OUT, read, save, verify
from score_holdout import TrialDB, evaluate_one, screen
from tool_agent import decode, dispatch

ARCHIVE = OUT/"rules.json"


def compare(split, path):
    questions = read(BASE/"data"/(split+".json"))
    events = read(BASE/"data"/(split+"_events.json"))
    calls = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    details = {}
    with TrialDB(events, "tool") as db:
        original = db.fingerprint()
        for q, reply in zip(questions, calls[:len(questions)], strict=True):
            if q["kind"] != "query":
                continue
            uid = q["id"]
            n = db.executions
            try:
                result = dispatch(db, *decode(reply["raw"], reply["stop"]))
            except (ValueError, RecursionError, OverflowError) as exc:
                result = dict(action="blocked", error=str(exc))
            direct = screen(q, reply, result, db.executions-n)
            final = evaluate_one("tool", q, reply, db)
            if db.fingerprint() != original:
                raise RuntimeError("snapshot changed")
            details[uid] = dict(direct=direct, reconciled=final["screen"], direct_result=result,
                                reconciled_result=final["result"])
    pairs = {"both": [], "gained": [], "lost": [], "neither": []}
    for uid, d in details.items():
        a, b = d["direct"] == "review", d["reconciled"] == "review"
        group = ("both" if a else "gained") if b else ("lost" if a else "neither")
        pairs[group].append(uid)
    return dict(total=len(details), pairs=pairs, details=details)


def run():
    return dict(scope="事后诊断。只比较列数、返回行、重数和必要排序。未做语义复核，不计入正式分数。",
                protocol=verify(), dev=compare("dev", BASE/"results/2026-12-28/dev.jsonl"),
                holdout=compare("holdout", OUT/"raw/tool.jsonl"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    data = run()
    if cli.parse_args().save:
        save(ARCHIVE, data)
    elif read(ARCHIVE) != data:
        raise SystemExit("rule diagnostic replay mismatch")
    for split in ("dev", "holdout"):
        print(split, data[split]["pairs"])
