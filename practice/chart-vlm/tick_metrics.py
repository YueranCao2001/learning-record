"""Paired tick diagnostics on the fixed point panel, using formatted answers from prefix_metrics."""

from collections import Counter


def _groups(cases, probes, *runs):
    """Use one chart, its direct question and its two independent reads as the grouping unit."""
    ids = cases.keys() | probes.keys()
    if not cases or any(rows.keys() != ids for rows in runs):
        raise ValueError("missing or unexpected scored question")
    expected = {k + suffix for k in cases for suffix in ("-high", "-low")}
    if expected != probes.keys() or cases.keys() & probes.keys():
        raise ValueError("expected one high and one low read per chart")
    for key, case in cases.items():
        pair = (probes[key + "-high"], probes[key + "-low"])
        if (type(case["value_labels"]) is not bool
                or any(p[f] != case[f] for p in pair for f in ("value_labels", "unit", "scene_id"))
                or pair[0]["expected"] - pair[1]["expected"] != case["expected"]):
            raise ValueError(f"inconsistent chart and reads: {key}")
    for group, labelled in (("all", None), ("axis", False), ("labelled", True)):
        charts = [k for k, c in cases.items() if labelled is None or c["value_labels"] is labelled]
        reads = [k + suffix for k in charts for suffix in ("-high", "-low")]
        yield group, charts, reads


def _errors(rows, source):
    """No zero imputation. Only typed integers with the reference unit have a defined error."""
    errors = {}
    for key, case in source.items():
        row = rows[key]
        if row["strict"].startswith("invalid_"):
            continue
        answer = row["answer"]
        if type(answer) is not int:
            raise ValueError(f"non-integer in parsed score: {key}")
        if row["unit"] != case["unit"]:
            if row["strict"] != "wrong_unit":
                raise ValueError(f"inconsistent unit status: {key}")
            continue
        error = abs(answer - case["expected"])
        if row["strict"] != ("wrong_numeric" if error else "correct"):
            raise ValueError(f"inconsistent numeric status: {key}")
        errors[key] = error
    return errors


def _correct(rows, charts, reads):
    direct = {k for k in charts if rows[k]["strict"] == "correct"}
    read = {k for k in reads if rows[k]["strict"] == "correct"}
    both = {k for k in charts if k + "-high" in read and k + "-low" in read}
    return {"read": read, "difference": direct, "both_probes_correct": both, "all_three_correct": both & direct}


def _mean(total, count):
    return total / count if count else None


def summarize(rows, cases, probes):
    """Count strict successes over all questions, retaining failures excluded from MAE."""
    result = {}
    groups = list(_groups(cases, probes, rows))
    errors = _errors(rows, cases | probes)
    for group, charts, reads in groups:
        hits = _correct(rows, charts, reads)
        report = {"scenes": sorted({cases[k]["scene_id"] for k in charts}),
                  "both_probes_correct": len(hits["both_probes_correct"]),
                  "all_three_correct": len(hits["all_three_correct"])}
        for task, keys in (("read", reads), ("difference", charts)):
            values = [errors[k] for k in keys if k in errors]
            statuses = Counter(rows[k]["strict"] for k in keys)
            report[task] = {
                "total": len(keys), "strict_correct": len(hits[task]),
                "raw_invalid": sum(rows[k]["raw"].startswith("invalid_") for k in keys),
                "invalid": sum(n for status, n in statuses.items() if status.startswith("invalid_")),
                "wrong_unit": statuses["wrong_unit"], "valid": len(values),
                "abs_sum": sum(values), "mae": _mean(sum(values), len(values)),
            }
        result[group] = report
    return result


def _paired_errors(keys, before, after):
    common = [k for k in keys if k in before and k in after]
    a, b = (sum(values[k] for k in common) for values in (before, after))
    return {
        "common_valid": len(common), "before_abs_sum": a, "after_abs_sum": b,
        "before_mae": _mean(a, len(common)), "after_mae": _mean(b, len(common)),
        "improved": sum(after[k] < before[k] for k in common),
        "worsened": sum(after[k] > before[k] for k in common),
        "unchanged": sum(after[k] == before[k] for k in common),
        "became_valid": [k for k in keys if k not in before and k in after],
        "became_invalid": [k for k in keys if k in before and k not in after],
        "both_invalid": [k for k in keys if k not in before and k not in after],
    }


def compare(before, after, cases, probes):
    """Keep all strict flips, but compare absolute errors only on common valid IDs."""
    groups = list(_groups(cases, probes, before, after))
    source = cases | probes
    old, new = _errors(before, source), _errors(after, source)
    result = {}
    for group, charts, reads in groups:
        a, b = _correct(before, charts, reads), _correct(after, charts, reads)
        report = {}
        for task in a:
            gains, losses = sorted(b[task] - a[task]), sorted(a[task] - b[task])
            report[task] = {
                "gains": gains, "losses": losses,
                "gain_scenes": sorted({source[k]["scene_id"] for k in gains}),
                "loss_scenes": sorted({source[k]["scene_id"] for k in losses}),
            }
            if task in ("read", "difference"):
                report[task].update(_paired_errors(reads if task == "read" else charts, old, new))
        result[group] = report
    return result
