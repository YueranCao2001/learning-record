"""Score both axes of each four-image development scene using the formatted outputs."""

from collections import defaultdict
from itertools import product


EDGES = {
    "distractor": (("00", "01"), ("10", "11")),
    "target": (("00", "10"), ("01", "11")),
}
FIXED = ("labels", "operand_labels", "target_role", "distractor_label", "chart_type",
         "tick_step", "value_labels", "unit", "question", "color", "template_family")
COUNTS = ("valid", "changed", "delta_correct", "both_correct", "direction_correct",
          "unchanged_wrong", "probes_exact", "probes_exact_changed")


def validate_scene(scene, rows):
    """Confirm that all four contrasts move the intended point and nothing else."""
    if rows.keys() != {"00", "01", "10", "11"}:
        raise ValueError(f"incomplete scene: {scene}")
    ref = rows["00"]
    labels, operands = ref["labels"], ref["operand_labels"]
    role, other = ref["target_role"], ref["distractor_label"]
    if (len(labels) != len(set(labels)) or len(labels) != 5 or len(operands) != 2
            or len(set(operands + [other])) != 3 or not set(operands + [other]) <= set(labels)
            or role not in ("high", "low") or type(ref["value_labels"]) is not bool):
        raise ValueError(f"invalid point roles: {scene}")
    target = operands[0 if role == "high" else 1]
    for variant, row in rows.items():
        if any(row[k] != ref[k] for k in FIXED):
            raise ValueError(f"changed scene metadata: {scene}-{variant}")
        points = dict(zip(labels, row["values"], strict=True))
        high, low = (points[label] for label in operands)
        if (any(type(v) is not int for v in points.values()) or len(set(points.values())) != 5
                or [high, low] != row["operands"] or row["expected"] != high - low
                or high <= low or high - low == ref["tick_step"]
                or (high - low < ref["tick_step"]) != (variant[0] == "0")):
            raise ValueError(f"invalid operands or gap: {scene}-{variant}")
    distance = rows["10"]["expected"] - rows["00"]["expected"]
    for kind, pairs in EDGES.items():
        for a, b in pairs:
            changed = {label: abs(x - y) for label, x, y in
                       zip(labels, rows[a]["values"], rows[b]["values"], strict=True) if x != y}
            if changed != {(target if kind == "target" else other): distance}:
                raise ValueError(f"unexpected point movement: {scene} {a} -> {b}")
    return ref["chart_type"], ref["tick_step"], ref["value_labels"]


def score_edge(kind, a, b, scores):
    ids = [a["case_id"], b["case_id"]]
    direct = [scores[key]["formatted"] for key in ids]
    valid = all(type(r["observed"]) is int and r["unit_correct"] for r in direct)
    expected = b["expected"] - a["expected"]
    observed = direct[1]["observed"] - direct[0]["observed"] if valid else None
    changed = valid and observed != 0
    both = valid and all(r["status"] == "correct" for r in direct)
    exact = all(scores[f"{key}-{role}"]["formatted"]["status"] == "correct"
                for key in ids for role in ("high", "low"))
    return {
        "scene_id": a["scene_id"], "case_ids": ids, "kind": kind, "value_labels": a["value_labels"],
        "expected_delta": expected, "observed_delta": observed, "valid": valid, "changed": changed,
        "delta_correct": observed == expected, "both_correct": both,
        "direction_correct": valid and (observed > 0 if kind == "target" else observed == 0),
        "unchanged_wrong": kind == "distractor" and valid and not changed and not both,
        "probes_exact": exact, "probes_exact_changed": exact and changed,
    }


def summarize(edges):
    result = {"total": len(edges), **{k: sum(e[k] for e in edges) for k in COUNTS}}
    for key in ("changed", "probes_exact_changed"):
        result[key + "_scenes"] = sorted({e["scene_id"] for e in edges if e[key]})
    return result


def analyze(cases, scores):
    """Edges share images. Report affected scenes separately from edge counts."""
    scenes = defaultdict(dict)
    for key, row in cases.items():
        scene, variant = row["scene_id"], row["variant"]
        if key != row["case_id"] or key != f"{scene}-{variant}" or row["split"] != "dev":
            raise ValueError(f"unexpected development case: {key}")
        scenes[scene][variant] = row
    cells = {validate_scene(scene, rows) for scene, rows in scenes.items()}
    if len(scenes) != 8 or cells != set(product(("bar", "line"), (10, 20), (False, True))):
        raise ValueError("expected eight balanced development scenes")
    edges = [score_edge(kind, rows[a], rows[b], scores) for _, rows in sorted(scenes.items())
             for kind, pairs in EDGES.items() for a, b in pairs]
    summary = {}
    for group, labels in (("all", None), ("axis", False), ("labelled", True)):
        subset = [e for e in edges if labels is None or e["value_labels"] is labels]
        summary[group] = {kind: summarize([e for e in subset if e["kind"] == kind]) for kind in EDGES}
    return summary, edges
