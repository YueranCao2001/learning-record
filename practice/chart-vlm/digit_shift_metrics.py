"""Paired next-digit effects. No model or external dependencies."""
from collections import Counter


def first_difference(x, y):
    a, b = str(x), str(y)
    if len(a) != len(b) or a == b:
        raise ValueError("expected different, equally long positive integers")
    return next(i for i in range(len(a)) if a[i] != b[i])


def suffixes(role):
    if role not in ("high", "low"):
        raise ValueError(role)
    return ("-" + role, "-low" if role == "high" else "-high", "")


def margins(values, old, new):
    a, b = values
    if old == new:  # No new candidate on an unchanged read.
        return [v[old] - max(v[:old] + v[old + 1:]) for v in (a, b)]
    return [v[new] - v[old] for v in (a, b)]


def matched(m, controls, changed):
    delta = m[1] - m[0]
    bound = max(abs(x) for x in controls)
    return dict(delta=delta, control_shifts=controls, exceeds=abs(delta) > bound,
                adjusted_gain=changed and delta > bound,
                flipped=changed and m[0] < 0 < m[1])


def compare(edge, index, traces):
    a, b = edge["case_ids"]
    suffix = suffixes(edge["target_role"])[index]
    x, y = [row[index] for row in edge["truth"]]
    first, second = [row[index] for row in edge["observed"]]
    changed = x != y
    pos = first_difference(x, y) if changed else len(str(x)) - 1
    old, new = int(str(x)[pos]), int(str(y)[pos])

    def get(key):
        return traces[key + suffix][pos]

    def scores(keys):
        return margins([get(key)["logits"] for key in keys], old, new)

    # Change only the nuisance point at the old and new target values.
    # Do not reselect different comparison digits on the control edges.
    shifts = []
    if edge["kind"] != "distractor":
        for key in (a, b):
            left, right = scores([key[:-1] + s for s in "01"])
            shifts.append(right - left)
    views = [get(k) for k in (a, b)]
    choices = [v["top"] - 15 if 15 <= v["top"] <= 24 else None for v in views]
    valid = first is not None and second is not None
    m = scores([a, b])
    row = dict(position=pos, digits=[old, new], margins=m, top_digits=choices,
               natural=all(v["on_path"] for v in views),
               both_top=choices == [old, new], top_changed=views[0]["top"] != views[1]["top"],
               top_tie=any(v["ties"] > 1 for v in views),
               free=[first, second], unchanged=valid and first == second,
               both_correct=first == x and second == y, delta_correct=valid and second - first == y - x)
    if shifts:
        row.update(matched(m, shifts, changed))
    else:
        row["delta"] = m[1] - m[0]
    return row


def evaluate(edge, traces):
    item = {k: edge[k] for k in ("scene_id", "kind", "case_ids", "value_labels", "target_role", "truth")}
    for i, role in enumerate(("target", "fixed", "direct")):
        item[role] = compare(edge, i, traces)
    if edge["kind"] != "distractor":
        fixed = item["fixed"]
        item["fixed_stable"] = fixed["unchanged"] and not fixed["exceeds"]
        item["pass_pair"] = (item["fixed_stable"] and item["target"]["adjusted_gain"]
                             and item["direct"]["adjusted_gain"])
    return item


def count(rows, role):
    series = [r[role] for r in rows]
    keys = ["natural", "both_top", "top_changed", "top_tie", "unchanged", "both_correct", "delta_correct"]
    result = {k: sum(v[k] for v in series) for k in keys}
    if rows[0]["kind"] != "distractor":
        result["exceeds"] = sum(v["exceeds"] for v in series)
        if role != "fixed":
            result.update(increase=sum(v["delta"] > 0 for v in series), flat=sum(v["delta"] == 0 for v in series),
                          adjusted=sum(v["adjusted_gain"] for v in series),
                          flip=sum(v["flipped"] for v in series),
                          natural_adjusted=sum(v["natural"] and v["adjusted_gain"] for v in series),
                          adjusted_flip=sum(v["flipped"] and v["adjusted_gain"] for v in series))
    return result


def report(rows):
    if not rows:
        return {"n": 0}
    result = dict(n=len(rows), **{r: count(rows, r) for r in ("target", "fixed", "direct")})
    if rows[0]["kind"] != "distractor":
        result.update(fixed_stable=sum(r["fixed_stable"] for r in rows),
                      both_adjusted=sum(r["target"]["adjusted_gain"] and r["direct"]["adjusted_gain"]
                                        for r in rows),
                      pass_pair=sum(r["pass_pair"] for r in rows))
    return result


def partition(rows):
    def groups(key):
        return {k: report([r for r in rows if key(r) == k]) for k in sorted({key(r) for r in rows})}

    return dict(all=report(rows), scene=groups(lambda r: r["scene_id"]), gap=groups(lambda r: r["kind"]),
                move=groups(lambda r: "up" if r["truth"][1][0] > r["truth"][0][0] else "down"),
                direct_unchanged=report([r for r in rows if r["direct"]["unchanged"]]),
                digit={name: groups(lambda r: str(r[name]["position"])) for name in ("target", "direct")})


def eligible(panel):
    scenes = panel["scene"]
    return (panel["all"]["n"] == 16 and panel["all"]["pass_pair"] >= 12 and len(scenes) == 4
            and all(s["n"] == 4 and s["pass_pair"] >= 2 for s in scenes.values()))


def summarize(rows):
    controls = [r for r in rows if r["kind"] == "distractor"]
    edits = [r for r in rows if r["kind"] != "distractor"]
    if len(controls) != 24 or len(edits) != 32 or len({tuple(r["case_ids"]) for r in rows}) != 56:
        raise ValueError("incomplete or duplicate pairs")
    if Counter(r["value_labels"] for r in edits) != {True: 16, False: 16}:
        raise ValueError("label strata")
    panels = {}
    for labelled, name in ((False, "plain"), (True, "labelled")):
        panels[name] = partition([r for r in edits if r["value_labels"] == labelled])
        panels[name]["controls"] = report([r for r in controls if r["value_labels"] == labelled])
    panels["eligible"] = eligible(panels["plain"])
    return panels
