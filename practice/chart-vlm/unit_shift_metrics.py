"""Paired responses to +/-1 target changes and unchanged-target controls."""

from hashlib import sha256
from pathlib import Path

from score_dev import read_cases


SOURCE = Path(__file__).resolve().parent / "results/2026-12-14/v3-points/data/manifest.jsonl"
SOURCE_SHA = "6279b6dad41e0da05219fb23b34c60a0e89917b88dc8915385190508cd4777ed"
FIXED = ("split", "task", "answer_type", "labels", "operand_labels", "target_role", "distractor_label",
         "chart_type", "tick_step", "value_labels", "question", "unit", "color", "source_group")
GAP_CHANGE = {"0": 0, "1": 1, "2": -1}
EDGES = {
    "widen": (("00", "10"), ("01", "11")),
    "narrow": (("00", "20"), ("01", "21")),
    "distractor": (("00", "01"), ("10", "11"), ("20", "21")),
}
COUNTS = ("valid", "invalid", "target_delta_correct", "target_direction_correct", "target_unchanged",
          "fixed_unchanged", "direct_delta_correct", "direct_direction_correct", "direct_unchanged",
          "all_deltas_correct", "both_direct_strict", "both_strict")


def validate(cases):
    """Derive the 48 truths from the 16 pinned anchors including the original distractor edits."""
    if sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("incorrect point panel")
    anchors = read_cases(SOURCE)
    scenes = [f"unit-dev-{i:02d}" for i in range(1, 9)]
    if cases.keys() != {f"{s}-{t}{d}" for s in scenes for t in GAP_CHANGE for d in "01"}:
        raise ValueError("expected eight complete unit-shift scenes")
    for key, row in cases.items():
        scene, variant = key.rsplit("-", 1)
        ref = anchors[f"point-{scene[5:]}-0{variant[1]}"]
        if (row["case_id"] != key or row["scene_id"] != scene or row["variant"] != variant
                or type(row["value_labels"]) is not bool or any(row[k] != ref[k] for k in FIXED)):
            raise ValueError(f"changed scene metadata: {key}")
        index = 0 if ref["target_role"] == "high" else 1
        target = ref["labels"].index(ref["operand_labels"][index])
        values, operands = ref["values"].copy(), ref["operands"].copy()
        move = GAP_CHANGE[variant[0]] * (1 if index == 0 else -1)
        values[target] += move
        operands[index] += move
        if (any(type(x) is not int for x in [*row["values"], *row["operands"], row["expected"]])
                or row["values"] != values or row["operands"] != operands
                or row["expected"] != operands[0] - operands[1]):
            raise ValueError(f"wrong movement or truth: {key}")
    return scenes


def answers(row, table):
    """Column order is always the designated target, the other operand, then the direct answer."""
    role = row["target_role"]
    order = ("high", "low") if role == "high" else ("low", "high")
    key = row["case_id"]
    ids = [f"{key}-{name}" for name in order] + [key]
    truth = [row["operands"][i] for i in ((0, 1) if role == "high" else (1, 0))] + [row["expected"]]
    observed = []
    for item, expected in zip(ids, truth, strict=True):
        answer = table[item]["formatted"]
        status, value = answer["status"], answer["observed"]
        valid = (status in ("correct", "wrong_numeric") and type(value) is int
                 and answer["unit_correct"] is True and answer["observed_unit"] == row["unit"])
        if (status == "correct") != (valid and value == expected):
            raise ValueError(f"inconsistent strict result: {item}")
        observed.append(value if valid else None)
    return truth, observed


def delta(a, b):
    return [None if x is None or y is None else y - x for x, y in zip(a, b, strict=True)]


def direction(got, expected):
    return got is not None and (got * expected > 0 if expected else got == 0)


def score_edge(kind, first, second, table):
    (a, x), (b, y) = answers(first, table), answers(second, table)
    truth = delta(a, b)
    change = delta(x, y)
    valid = None not in change
    return dict(scene_id=first["scene_id"], case_ids=[first["case_id"], second["case_id"]],
                kind=kind, target_role=first["target_role"], value_labels=first["value_labels"],
                truth=[a, b], observed=[x, y], expected_delta=truth, observed_delta=change,
                valid=valid, invalid=not valid, target_delta_correct=change[0] == truth[0],
                target_direction_correct=direction(change[0], truth[0]), target_unchanged=change[0] == 0,
                fixed_unchanged=change[1] == 0, direct_delta_correct=change[2] == truth[2],
                direct_direction_correct=direction(change[2], truth[2]), direct_unchanged=change[2] == 0,
                all_deltas_correct=valid and change == truth,
                both_direct_strict=x[2] == a[2] and y[2] == b[2], both_strict=x == a and y == b)


def summarize(edges):
    # Several edges share a picture. These counts are descriptive, not independent trials.
    return dict(total=len(edges), scenes=len({e["scene_id"] for e in edges}),
                **{name: sum(e[name] for e in edges) for name in COUNTS})


def analyze(cases, table):
    """Return balanced summaries and edge records. Per-column hits need two usable endpoints."""
    scenes = validate(cases)
    if table.keys() != {k + suffix for k in cases for suffix in ("", "-high", "-low")}:
        raise ValueError("expected three scores per picture")
    edges = [score_edge(kind, cases[f"{s}-{a}"], cases[f"{s}-{b}"], table)
             for s in scenes for kind, pairs in EDGES.items() for a, b in pairs]
    summary = {}
    for group, labels in (("all", None), ("axis", False), ("labelled", True)):
        subset = [e for e in edges if labels is None or e["value_labels"] is labels]
        summary[group] = {"target": summarize([e for e in subset if e["kind"] != "distractor"]),
                          **{k: summarize([e for e in subset if e["kind"] == k]) for k in EDGES}}
    return summary, edges
