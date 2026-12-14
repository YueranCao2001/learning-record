"""Separate lexical first digits from parsed numeric and strict chart accuracy."""

from pathlib import Path
import re

from point_metrics import analyze
from score_dev import read_cases
from score_difference_v2 import check_probes, score_run


def first_digit(text):
    """Inspect only the first answer field, even when its numeric string never closes."""
    match = re.search(r'"answer"\s*:\s*"?\s*([0-9])?', text)
    return int(match[1]) if match and match[1] else None


def counts(keys, source, rows, scores):
    return {
        "total": len(keys),
        "first_digit_correct": sum(rows[k]["first_digit"] == int(str(source[k]["expected"])[0]) for k in keys),
        "answer_correct": sum(scores[k]["formatted"]["answer_correct"] for k in keys),
        "unit_correct": sum(scores[k]["formatted"]["unit_correct"] for k in keys),
        "strict_correct": sum(rows[k]["strict"] == "correct" for k in keys),
        "raw_schema_valid": sum(not rows[k]["raw"].startswith("invalid_") for k in keys),
        "invalid": sum(rows[k]["strict"].startswith("invalid_") for k in keys),
    }


def evaluate(folder, cases, probes):
    """Score complete outputs, without repairing malformed JSON from the first digit."""
    folder = Path(folder)
    check_probes(cases, probes)
    groups = {"difference": list(cases), "probes": list(probes)}
    scores, _ = score_run(folder, cases, probes, groups)
    predictions = read_cases(folder / "predictions.jsonl")
    rows = {}
    for key, score in scores.items():
        fmt = score["formatted"]
        rows[key] = {
            "first_digit": first_digit(predictions[key]["output"]),
            "answer": fmt["observed"], "unit": fmt["observed_unit"],
            "raw": score["raw"]["status"], "strict": fmt["status"],
        }
    summary, _ = analyze(cases, scores)
    for group, labels in (("all", None), ("axis", False), ("labelled", True)):
        for name, source in (("difference", cases), ("read", probes)):
            keys = [k for k, c in source.items() if labels is None or c["value_labels"] is labels]
            summary[group][name] = counts(keys, source, rows, scores)
            if name == "difference":
                summary[group]["both_probes_correct"] = sum(
                    all(rows[k + suffix]["strict"] == "correct" for suffix in ("-high", "-low"))
                    for k in keys)
    return rows, summary


def changes(before, after, cases, probes):
    """Only strict flips count as gains or losses. Keep correlated pairs and scenes visible."""
    expected = cases.keys() | probes.keys()
    if before.keys() != expected or after.keys() != expected:
        raise ValueError("incomplete or unexpected comparison IDs")
    result = {}
    for task, source in (("difference", cases), ("read", probes)):
        gains, losses = [], []
        for k in source:
            old = before[k]["strict"] == "correct"
            new = after[k]["strict"] == "correct"
            if old != new:
                (gains if new else losses).append(k)
        result[task] = {
            "gains": gains, "losses": losses,
            "affected_pairs": sorted({source[k]["pair_id"] for k in gains + losses}),
            "affected_scenes": sorted({source[k]["scene_id"] for k in gains + losses}),
        }
    return result
