"""Paired strict-score diagnostics on a three-point chart panel. No selection rules."""
from collections import Counter

from score_operand_v9 import check, transition

# Fixed in v12 from the original v6 training differences, never re-ranked on this panel.
TOP_FIVE = (20, 4, 9, 40, 10)


def _frequent_error(output):
    value = output["observed"]
    return not output["correct"] and type(value) is int and value in TOP_FIVE


def _summary(rows, before, after):
    pairs = [(r["outputs"][before], r["outputs"][after]) for r in rows]
    moves = transition(pairs)
    correct, errors = {}, {}
    for arm in (before, after):
        outputs = [r["outputs"][arm] for r in rows]
        counts = Counter(o["observed"] for o in outputs if _frequent_error(o))
        correct[arm] = sum(o["correct"] for o in outputs)
        errors[arm] = dict(wrong=len(rows)-correct[arm], in_top_five=sum(counts.values()),
                           by_value={str(k): counts[k] for k in TOP_FIVE})

    delta = Counter()
    changes = dict(corrected=0, other_wrong=0, still_top_five=0)
    new = 0
    for row, (a, b) in zip(rows, pairs, strict=True):
        delta[row["scene"]] += b["correct"] - a["correct"]
        if _frequent_error(a):
            outcome = "corrected" if b["correct"] else "still_top_five" if _frequent_error(b) else "other_wrong"
            changes[outcome] += 1
        elif _frequent_error(b):
            new += 1
    scenes = dict(won=sum(x > 0 for x in delta.values()), tied=sum(x == 0 for x in delta.values()),
                  lost=sum(x < 0 for x in delta.values()))
    return dict(**moves, net=moves["gained"]-moves["lost"], scenes=scenes,
                scene_net={str(k):delta[k] for k in sorted(delta)}, correct=correct, errors=errors,
                from_top_five=changes, new_top_five=new)


def analyze(rows, before, after):
    """Return counts, including zeroes. Errors use strict correctness, so unit errors count too."""
    rows = list(rows)
    check(before != after, "expected two different arms")
    check(len(rows) == len({r["case_id"] for r in rows}) == 192, "expected 192 unique questions")
    expected = {(scene, labels, task):3 for scene in range(1, 17) for labels in (False, True)
                for task in ("difference", "read")}
    check(Counter((r["scene"], r["value_labels"], r["task"]) for r in rows) == expected,
          "expected three questions per task, view and scene")
    ticks = {(r["scene"], r["tick_step"]) for r in rows}
    check(Counter(step for _, step in ticks) == {10:8, 20:8}, "inconsistent scene ticks")
    for row in rows:
        check(type(row["value_labels"]) is bool and type(row["expected"]) is int, "invalid question")
        for arm in (before, after):
            out = row["outputs"].get(arm, {})
            check(type(out.get("correct")) is bool and "observed" in out, "missing paired output")
            check(not out["correct"] or out["observed"] == row["expected"], "incorrect success flag")

    diff = [r for r in rows if r["task"] == "difference"]
    groups = dict(all=diff, probes=[r for r in rows if r["task"] == "read"],
                  axis=[r for r in diff if not r["value_labels"]], labels=[r for r in diff if r["value_labels"]],
                  short=[r for r in diff if r["expected"] < r["tick_step"]],
                  regular=[r for r in diff if r["expected"] >= r["tick_step"]],
                  target_in=[r for r in diff if r["expected"] in TOP_FIVE],
                  target_out=[r for r in diff if r["expected"] not in TOP_FIVE])
    return {name:_summary(items, before, after) for name, items in groups.items()}
