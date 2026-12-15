"""Compare three answer openings on the same target movements within each side."""

from score_mirror import motion
from small_fit_metrics import check, matched_cases
from small_rain import SCENE as RAIN

MODES = ("free", "integer", "string")
EVENTS = ("moving_both", "exact_delta", "moving_unchanged", "moving_invalid",
          "fixed_changed", "fixed_both", "fixed_invalid", "all_four", "invalid")
SHARED = ("scene", "side", "moving_ids", "fixed_ids", "expected", "fixed_truth")


def result(pair):
    a, b = pair["observed"]
    x, y = pair["expected"]
    valid = a is not None and b is not None
    return dict(observed=pair["observed"], fixed_values=pair["fixed_values"],
                moving_both=pair["moving_both"], moving_invalid=not valid,
                exact_delta=valid and b-a == y-x, moving_unchanged=valid and a == b,
                fixed_changed=pair["fixed_changed"], fixed_invalid=None in pair["fixed_values"],
                fixed_both=pair["fixed_both"], all_four=pair["all_four"], invalid=pair["invalid"])


def contrast(rows, reference):
    """Gains and losses retain invalid answers in the denominator for correctness."""
    pairs = [(r[reference], r["integer"]) for r in rows]
    report = {}
    for field in ("moving_both", "exact_delta", "fixed_both", "all_four"):
        report[field] = dict(gained=sum(not a[field] and b[field] for a, b in pairs),
                             lost=sum(a[field] and not b[field] for a, b in pairs))
    # An unreadable fixed point cannot demonstrate stability or an improvement.
    common = [(a["fixed_changed"], b["fixed_changed"]) for a, b in pairs
              if not a["fixed_invalid"] and not b["fixed_invalid"]]
    report["fixed_changed"] = dict(comparable=len(common), added=sum(not a and b for a, b in common),
                                   removed=sum(a and not b for a, b in common))
    report["invalid"] = dict(added=sum(not a["invalid"] and b["invalid"] for a, b in pairs),
                             removed=sum(a["invalid"] and not b["invalid"] for a, b in pairs))
    return report


def summarize_motion(cases, values):
    """One model, three maps of normalized readings. Each scene has A and B pairs."""
    matched_cases(cases)
    check(values.keys() == set(MODES), "expected free, integer and string readings")
    for mode in MODES:
        check(values[mode].keys() == cases.keys() and
              all(v is None or type(v) is int for v in values[mode].values()), "invalid readings: " + mode)
    rows = []
    groups = {name: [] for name in ("all", "rain", "other", "bar", "line")}
    for triple in zip(*(motion(cases, values[m]) for m in MODES), strict=True):
        row = {k: triple[0][k] for k in SHARED}
        keys = row["moving_ids"] + row["fixed_ids"]
        chart = cases[keys[0]]["chart_type"]
        check(chart in ("bar", "line") and all(cases[k]["chart_type"] == chart for k in keys),
              "chart type mismatch")
        row["chart_type"] = chart
        for mode, pair in zip(MODES, triple, strict=True):
            check(all(row[k] == pair[k] for k in SHARED), "motion order mismatch")
            row[mode] = result(pair)
        rows.append(row)
        groups["all"].append(row)
        if row["scene"] == RAIN:
            groups["rain"].append(row)
        else:
            groups["other"].append(row)
            groups[chart].append(row)
    summary = {}
    for group, subset in groups.items():
        counts = {}
        for mode in MODES:
            counts[mode] = {"n": len(subset), **{k: sum(r[mode][k] for r in subset) for k in EVENTS}}
        for reference in ("free", "string"):
            counts["integer_vs_" + reference] = contrast(subset, reference)
        summary[group] = counts
    return summary, rows
