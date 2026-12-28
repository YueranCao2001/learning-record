"""Replay D01–D24 only. Compare output shape and rows, then audit units separately."""

import argparse
import json

import sqlglot

from evaluate import RUN, reference, score, witness
from paired_policy import score_set
from replay_tools import BASE, ROOT, SYSTEM, TOOLS, compare_query, grade, read
from report_service import ReadOnlyDB, answer

SQL = ("direct", "hint", "view")
ARMS = (*SQL, "native", "checked", "scoped", "final")
PATH = ROOT / "dashboard_comparison.json"
# Reviewed outer projections in the SQL archive. Unknown expressions stay unknown.
# This checks the result type, not the correctness of filters or aggregates.
UNITS = {
    "COUNT(*)": "stops", "COUNT(DISTINCT line)": "lines", "line": "line",
    "cause": "cause", "SUM(minutes)": "minutes", "MAX(minutes)": "minutes",
    "SUM(COALESCE(MIN(end_min, :hi), :hi) - MAX(start_min, :lo))": "minutes",
}
# These refer to the missing information in the eight development prompts.
TARGETS = dict(zip((f"D{i}" for i in range(17, 25)), (
    "metric", "metric", "threshold", "lines", "work_order", "staff", "cost", "production"
), strict=True))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def tool_rows(tasks, events, replies):
    _, rows = score_set(tasks, events, replies)
    with ReadOnlyDB(events) as db:
        before = db.fingerprint()
        for q, reply in zip(tasks, replies, strict=True):
            result = answer(db, q["question"], reply)
            rows.append(dict(id=q["id"], arm="final", status=grade(q, result), **result))
            if db.fingerprint() != before:
                raise RuntimeError("database changed")
    return {(r["arm"], r["id"]): r for r in rows}


def audit_query(q, record, sql=None):
    out = {"original": record["status"]}
    if "rows" not in record:
        return dict(out, common="no_result")
    rows = record["rows"]
    if sql is None:
        columns = record["columns"]
        width = len(columns)
    else:
        width = record["width"]
        stmt = sqlglot.parse_one(sql, read="sqlite")
        out["expressions"] = [c.unalias().sql() for c in stmt.expressions]
        columns = [UNITS.get(c) for c in out["expressions"]]
    # Mask both sides' labels only for the width-and-rows comparison. Keep the
    # actual labels for a separate audit, including when the result has no rows.
    common = compare_query({**q, "columns": [None]*len(q["columns"])},
                           {"columns": [None]*width, "rows": rows})
    units = "ok"
    if None in columns:
        units = "unknown"
    elif compare_query(q, {"columns": columns, "rows": rows}) == "projection":
        units = "wrong"
    return dict(out, common="width" if common == "projection" else common,
                columns=columns, rows=rows, units=units)


def audit_route(q, record, raw):
    out = dict(original=record["status"], action=record["action"],
               common="match" if record["status"] in ("route_ok", "route_match") else "miss")
    if raw is not None:
        if record["action"] in ("clarify", "refuse"):
            out["message"] = raw
    else:
        args = record.get("args", {})
        key = "slot" if q["kind"] == "clarify" else "field"
        out.update(target=args.get(key), target_ok=out["common"] == "match"
                   and args.get(key) == TARGETS[q["id"]])
        if "message" in record:
            out["message"] = record["message"]
    return out


def summarize(cases):
    by_kind = {k: [uid for uid, c in cases.items() if c["kind"] == k]
               for k in ("query", "clarify", "refuse")}
    summary, pairs = {}, {}
    for arm in ARMS:
        rows = {uid: c[arm] for uid, c in cases.items()}
        queries = [rows[uid] for uid in by_kind["query"]]
        hits = [r for r in queries if r["common"] == "match"]
        summary[arm] = dict(
            original=sum(r["original"] in ("correct", "match") for r in queries),
            common=len(hits), with_units=sum(r["units"] == "ok" for r in hits),
            both=sum(r["variant"] == "match" and r["units"] == "ok" for r in hits))
        for kind in ("clarify", "refuse"):
            group = [rows[uid] for uid in by_kind[kind]]
            summary[arm][kind] = sum(r["common"] == "match" for r in group)
            if arm not in SQL:
                summary[arm][kind+"_target"] = sum(r["target_ok"] for r in group)
    for left, right in [*zip(ARMS, ARMS[1:]), ("view", "final"), ("direct", "final")]:
        pair = pairs[f"{left}_to_{right}"] = {}
        for kind, ids in by_kind.items():
            changes = pair[kind] = {"gained": [], "lost": [], "both_correct": [], "both_wrong": []}
            for uid in ids:
                a, b = (cases[uid][arm]["common"] == "match" for arm in (left, right))
                key = ("both_correct" if a else "both_wrong") if a == b else ("lost" if a else "gained")
                changes[key].append(uid)
    return summary, pairs


def report():
    tasks, events = (read(BASE / "data" / name) for name in ("dev.json", "dev_events.json"))
    kinds = ["query"]*16 + ["clarify"]*4 + ["refuse"]*4
    if [(q["id"], q["kind"]) for q in tasks] != list(zip(
            (f"D{i:02}" for i in range(1, 25)), kinds, strict=True)):
        raise ValueError("expected exactly D01–D24 in order")
    if reference(events) != {q["id"]: q["rows"] for q in tasks if q["kind"] == "query"}:
        raise ValueError("reference rows differ from dev events")
    old, new = read(RUN / "run.json"), read(ROOT / "tools_run.json")
    shared = {k: v for k, v in old.items() if k not in ("prompts", "questions_sha256")}
    if any(new[k] != v for k, v in {**shared, "system": SYSTEM, "tools": TOOLS}.items()):
        raise ValueError("incompatible generation settings or tool interface")
    baseline = score(RUN)
    if baseline != read(RUN / "scores.json"):
        raise ValueError("SQL replay mismatch")
    raw = {(arm, r["id"]): r["raw"] for arm in SQL for r in jsonl(RUN / (arm+".jsonl"))}
    results = {(r["arm"], r["id"]): r for r in baseline["details"]}
    replies = jsonl(ROOT / "dev.jsonl")
    results.update(tool_rows(tasks, events, replies))
    changed = witness(events)
    targets = reference(changed)
    altered = [{**q, "rows": targets[q["id"]]} for q in tasks if q["kind"] == "query"]
    variant = tool_rows(altered, changed, replies[:len(altered)])
    cases = {}
    for q in tasks:
        uid = q["id"]
        case = cases[uid] = dict(kind=q["kind"], question=q["question"])
        if q["kind"] == "query":
            case.update(columns=q["columns"], rows=q["rows"], variant_rows=targets[uid])
        else:
            case.update(reason=q["reason"], target=TARGETS[uid])
        for arm in ARMS:
            key = arm, uid
            r = results[key]
            if q["kind"] != "query":
                case[arm] = audit_route(q, r, raw.get(key))
                continue
            check = case[arm] = audit_query(q, r, raw.get(key))
            if arm in SQL:
                other = r.get("variant", r)
                check["variant"] = "match" if other["status"] == "correct" else other["status"]
            else:
                other = variant[key]
                check["variant"] = other["status"]
            if "rows" in other:
                check["variant_rows"] = other["rows"]
    summary, pairs = summarize(cases)
    return dict(questions_sha256=old["questions_sha256"], generation=shared,
                summary=summary, pairs=pairs, cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    data = report()
    if cli.parse_args().save:
        PATH.write_bytes((json.dumps(data, ensure_ascii=False, indent=2)+"\n").encode())
    elif read(PATH) != data:
        raise SystemExit("comparison replay mismatch")
    print(json.dumps(data["summary"], indent=2))
