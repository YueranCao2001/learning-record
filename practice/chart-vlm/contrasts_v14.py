"""Paired v14 development diagnostics only. Selection stays with score_response_v4."""
from hashlib import sha256
from itertools import combinations
import json

from build_short_contrast import V3, check, read
from score_dev import score_answer

DEV = "fdb5b11006eb9fbb6a9e99d4b9bc5514a132edc5d56ad5e7ec5561e5b3cfeec8"
ARMS = ("base", "local", "control", "balanced")
FIELDS = ("pair_id", "task", "value_labels", "expected", "unit")


def _verified(rows):
    main, probes = (V3/"data/dev"/f for f in ("manifest.jsonl", "probes.jsonl"))
    check(sha256(main.read_bytes() + probes.read_bytes()).hexdigest() == DEV, "dev archive drift")
    archive = {case["case_id"]: (case, probe) for probe, path in ((False, main), (True, probes))
               for case in read(path)}
    by_id = {row["case_id"]: row for row in rows}
    check(len(rows) == 48 and by_id.keys() == archive.keys(), "missing, extra or duplicate dev ID")
    for key, (case, probe) in archive.items():
        row = by_id[key]
        check(row.get("probe") is probe and all(
            type(row.get(k)) is type(case[k]) and row[k] == case[k] for k in FIELDS
        ), "dev metadata drift: " + key)
        check(set(row["outputs"]) == set(ARMS), "dev arms: " + key)
        for arm, out in row["outputs"].items():
            status = out["strict"]
            if status in ("invalid_json", "invalid_schema", "invalid_type"):
                valid = out["answer"] is None and out["unit"] is None
            else:
                decoded = json.dumps(dict(answer=out["answer"], unit=out["unit"]))
                valid = score_answer(decoded, case)[0] == status
            check(valid, f"dev strict mismatch: {key} {arm}")
        yield row


def _group(row):
    if row["probe"]:
        return "probes"
    if row["task"] == "difference":
        return {9: "nine", 10: "ten"}.get(row["expected"], "other")
    return row["task"]


def _counts(rows, paired):
    correct = {arm: sum(r["outputs"][arm]["strict"] == "correct" for r in rows) for arm in ARMS}
    result = dict(n=len(rows), correct=correct)
    if paired:
        # Group within the target gap. Both 05 colours must pass; 01-b and 06-b have other gaps.
        pairs = {}
        for key in sorted({r["pair_id"] for r in rows}):
            group = [r for r in rows if r["pair_id"] == key]
            pairs[key] = dict(case_ids=[r["case_id"] for r in group], correct={
                arm: all(r["outputs"][arm]["strict"] == "correct" for r in group) for arm in ARMS})
        result.update(pairs=pairs, complete_pairs={
            arm: sum(p["correct"][arm] for p in pairs.values()) for arm in ARMS})
    return result


def _changes(rows, before, after):
    result = dict(changed=[], gained=[], lost=[], wrong_to_wrong=[], raw_only=[])
    for row in rows:
        key = row["case_id"]
        a, b = (row["outputs"][arm] for arm in (before, after))
        if all(a[k] == b[k] for k in ("answer", "unit", "strict")):
            if a["raw"] != b["raw"]:
                result["raw_only"].append(key)
            continue
        result["changed"].append(key)
        kind = "lost" if a["strict"] == "correct" else "gained" if b["strict"] == "correct" else "wrong_to_wrong"
        result[kind].append(key)
    return result


def summarize(rows):
    """Accept screen's paired JSONL bytes or decoded rows. Return IDs in frozen dev order."""
    if isinstance(rows, (bytes, str)):
        rows = [json.loads(line) for line in rows.splitlines()]
    rows = list(_verified(list(rows)))
    groups = {name: _counts([r for r in rows if _group(r) == name], name in ("nine", "ten"))
              for name in ("nine", "ten", "other", "read", "highest", "probes")}
    changes = {f"{a}_to_{b}": {
        "main": _changes([r for r in rows if not r["probe"]], a, b),
        "probes": _changes([r for r in rows if r["probe"]], a, b),
    } for a, b in combinations(ARMS[1:], 2)}
    return dict(groups=groups, changes=changes)
