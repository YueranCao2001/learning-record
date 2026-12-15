"""Separate observed operand mistakes, response consistency, and true differences."""
from collections import Counter
from joint_response import parse_joint

ORDERS = ("reads_first", "answer_first")
METHODS = ("direct", "separate", *ORDERS)


def classify(case, output, order):
    row = parse_joint(output, order, case["unit"])
    high, low, answer = row["high"], row["low"], row["answer"]
    valid = row["valid"]
    truth = case["expected"]
    if case["operands"][0] - case["operands"][1] != truth:
        raise ValueError("inconsistent truth")
    computed = high - low if valid else None
    exact = valid and answer == truth
    reads = valid and [high, low] == case["operands"]
    follows = valid and computed == answer
    if not valid:
        category = "invalid"
    elif reads:
        category = "all_correct" if exact else "correct_reads_wrong_gap"
    elif follows:
        category = "offset_cancelled" if exact else "wrong_reads_consistent"
    else:
        category = "right_gap_inconsistent" if exact else "wrong_reads_inconsistent"
    return dict(**row, computed=computed, reads_correct=reads, consistent=follows, correct=exact,
                all_correct=reads and exact, group=category,
                read_residual=computed - truth if valid else None,
                arithmetic_residual=answer - computed if valid else None)


def value(row, key):
    if key == "direct":
        return row["direct"]
    if key == "separate":
        return row["separate"]["computed"]
    item = row[key]
    return item["answer"] if item["valid"] else None


def score_pair(left, right, key):
    a, b = left["truth"][2], right["truth"][2]
    x, y = value(left, key), value(right, key)
    valid = x is not None and y is not None
    return dict(valid=valid, change=y - x if valid else None,
                tracks=valid and y - x == b - a, stable=valid and y == x, both=x == a and y == b)


def pair_rows(questions, pairs):
    return [dict(kind=kind, ids=[a, b], true_change=questions[b]["truth"][2] - questions[a]["truth"][2],
                 **{name: score_pair(questions[a], questions[b], name) for name in METHODS})
            for kind, a, b in pairs]


def totals(rows, edges):
    movements = [e for e in edges if e["kind"] != "distractor"]
    controls = [e for e in edges if e["kind"] == "distractor"]
    summary = dict(questions=len(rows), moves=len(movements), controls=len(controls))
    for name in METHODS:
        hits = [value(r, name) == r["truth"][2] for r in rows]
        d = summary[name] = dict(
            correct=sum(hits), invalid=sum(value(r, name) is None for r in rows),
            gained=sum(ok and r["direct"] != r["truth"][2] for r, ok in zip(rows, hits)),
            lost=sum(not ok and r["direct"] == r["truth"][2] for r, ok in zip(rows, hits)),
            track=sum(e[name]["tracks"] for e in movements),
            both=sum(e[name]["both"] for e in movements),
            invalid_pairs=sum(not e[name]["valid"] for e in movements),
            stable=sum(e[name]["stable"] for e in controls),
            stable_correct=sum(e[name]["both"] for e in controls))
        if name in ORDERS:
            results = [r[name] for r in rows]
            d.update({field: sum(r[field] for r in results) for field in
                      ("raw_valid", "format_valid", "unit_correct", "reads_correct", "consistent", "all_correct")})
            d["groups"] = dict(Counter(r["group"] for r in results))
            d["errors"] = dict(Counter(r["error"] for r in results if r["error"]))
            d["recomputed_correct"] = sum(r["computed"] == q["truth"][2] for r, q in zip(results, rows))
        if name == "separate":
            d["reads_correct"] = sum(r[name]["reads_correct"] for r in rows)
    return summary


def panel(questions, edges):
    if (len(questions), len(edges), len({tuple(e["ids"]) for e in edges})) != (24, 28, 28):
        raise ValueError("incomplete panel")
    result = dict(all=totals(list(questions.values()), edges), scenes={})
    for scene in sorted({v["scene"] for v in questions.values()}):
        rows = {k: v for k, v in questions.items() if v["scene"] == scene}
        selected = [e for e in edges if all(k in rows for k in e["ids"])]
        stats = totals(list(rows.values()), selected)
        if [stats[k] for k in ("questions", "moves", "controls")] != [6, 4, 3]:
            raise ValueError("unexpected scene")
        result["scenes"][scene] = stats
    result["changes"] = {}
    for name in ORDERS:
        result["changes"][name] = {
            "recovered": [k for k, v in questions.items() if v["direct"] != v["truth"][2] and v[name]["correct"]],
            "lost": [k for k, v in questions.items() if v["direct"] == v["truth"][2] and not v[name]["correct"]]}
    a, b = ORDERS
    result["order"] = dict(
        same_reads=sum(q[a]["valid"] and q[b]["valid"] and
                       (q[a]["high"], q[a]["low"]) == (q[b]["high"], q[b]["low"]) for q in questions.values()),
        reads_only=sum(q[a]["correct"] and not q[b]["correct"] for q in questions.values()),
        answer_only=sum(q[b]["correct"] and not q[a]["correct"] for q in questions.values()),
        both=sum(q[a]["correct"] and q[b]["correct"] for q in questions.values()))
    return result


def read_pair(left, right, name):
    """How can a correct change coexist with two wrong answers? Use operand order, not rank sorting."""
    a, b = left[name], right[name]
    dx = [new - old for old, new in zip(left["truth"][:2], right["truth"][:2])]
    if sum(map(abs, dx)) != 1:
        raise ValueError("single target movement required")
    moving = 0 if dx[0] else 1
    fixed = 1 - moving
    x, y = ([item["high"], item["low"]] for item in (a, b))
    if not (a.get("valid", None not in x) and b.get("valid", None not in y)):
        return {"valid": False}
    tracked = score_pair(left, right, name)["tracks"]
    same = x[fixed] == y[fixed]
    same_wrong = same and x[fixed] != left["truth"][fixed]
    return dict(valid=True, point_tracked=y[moving] - x[moving] == dx[moving], fixed_stable=same,
                fixed_exact=same and not same_wrong, tracked_with_wrong_fixed=tracked and same_wrong,
                tracked_despite_errors=tracked and not (a["reads_correct"] and b["reads_correct"]),
                both_all_correct=all(v.get("all_correct", v["reads_correct"]) for v in (a, b)))


def read_summary(questions, edges):
    result = {}
    for method in ("separate", *ORDERS):
        items = [read_pair(*(questions[k] for k in edge["ids"]), method)
                 for edge in edges if edge["kind"] != "distractor"]
        result[method] = {k: sum(item.get(k, False) for item in items) for k in
                          ("valid", "point_tracked", "fixed_stable", "fixed_exact", "tracked_with_wrong_fixed",
                           "tracked_despite_errors", "both_all_correct")}
    return result


def decision(plain):
    a, b = plain["all"]["reads_first"], plain["all"]["direct"]
    return dict(more_correct=a["correct"] > b["correct"], more_tracking=a["track"] > b["track"],
                no_scene_loss=all(s["reads_first"]["correct"] >= s["direct"]["correct"]
                                  for s in plain["scenes"].values()))
