"""Descriptive paired contrasts on the v12 panel. No model selection or gate changes."""
from collections import Counter

from score_operand_v9 import check, transition

ARMS = ("base", "control", "ten", "twenty", "both")


def _paired(rows, before):
    """Pool both renderings of a series before counting scene wins and losses."""
    pairs = [(r["outputs"][before], r["outputs"]["both"]) for r in rows]
    moves = transition(pairs)
    delta = Counter()
    for row, (a, b) in zip(rows, pairs, strict=True):
        delta[row["scene"]] += b["correct"] - a["correct"]
    scenes = dict(won=sum(x > 0 for x in delta.values()), tied=sum(x == 0 for x in delta.values()),
                  lost=sum(x < 0 for x in delta.values()))
    return dict(**moves, net=moves["gained"] - moves["lost"], scenes=scenes,
                value_changed=sum(a["observed"] != b["observed"] for a, b in pairs))


def _summary(rows):
    # Effects are signed differences in strict-correct counts on the same questions.
    correct = {arm: sum(r["outputs"][arm]["correct"] for r in rows) for arm in ARMS}
    c, t, w, b = (correct[k] for k in ("control", "ten", "twenty", "both"))
    factorial = dict(ten_minus_control=t-c, both_minus_twenty=b-w, twenty_minus_control=w-c,
                     both_minus_ten=b-t, interaction=(b-w)-(t-c))
    return dict(n=len(rows), correct=correct, base_to_both=_paired(rows, "base"),
                control_to_both=_paired(rows, "control"), factorial=factorial)


def effects(rows):
    """Summarize all five arms. Tick slices refer to evaluation charts, not training arms."""
    rows = list(rows)
    check(len(rows) == len({r["case_id"] for r in rows}) == 192, "expected 192 unique questions")
    expected = {(s, flag, task): 3 for s in range(1, 17) for flag in (False, True)
                for task in ("read", "difference")}
    check(Counter((r["scene"], r["value_labels"], r["task"]) for r in rows) == expected,
          "expected three questions per scene, view and task")
    ticks = {(r["scene"], r["tick_step"]) for r in rows}
    check(Counter(step for _, step in ticks) == {10: 8, 20: 8}, "inconsistent scene ticks")
    for r in rows:
        check(set(r["outputs"]) == set(ARMS) and all(type(o["correct"]) is bool and "observed" in o
              for o in r["outputs"].values()), "incomplete paired outputs")

    diff = [r for r in rows if r["task"] == "difference"]
    short = [r for r in diff if r["expected"] < r["tick_step"]]
    groups = dict(difference=diff, probes=[r for r in rows if r["task"] == "read"], short=short,
                  regular=[r for r in diff if r["expected"] >= r["tick_step"]])
    for group, subset in (("", diff), ("_short", short)):
        for view, flag in (("axis", False), ("labels", True)):
            groups[view + group] = [r for r in subset if r["value_labels"] == flag]
        for tick in (10, 20):
            groups[f"tick{tick}{group}"] = [r for r in subset if r["tick_step"] == tick]
    return {name: _summary(group) for name, group in groups.items()}
