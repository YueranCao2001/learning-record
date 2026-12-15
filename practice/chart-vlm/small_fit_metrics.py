"""Grade the 32 matched training-side probes. Only the e4 arm controls expansion."""

from collections import Counter

from score_difference_v2 import parse_output
from score_operand_labels import parse
from select_difference_v3 import check


ARMS = ("base", "e1", "e2", "e4")
SIDES = ("fit", "control")
SCENES = tuple(f"train-point-{i:02}" for i in (2, 3, 5, 7, 9, 12, 13, 15))
ROLES = ("high", "low")


def matched_cases(cases):
    """Pair by the second coordinate (distractor), never by manifest pair_id."""
    expected = {f"{s}-{v}-{r}" for s in SCENES for v in ("00", "01", "10", "11") for r in ROLES}
    check(expected == cases.keys(), "expected exactly 32 probe pairs")
    pairs = []
    for scene in SCENES:
        target = cases[f"{scene}-00-high"]["target_role"]
        check(target in ROLES, "invalid moving role")
        for role in ROLES:
            first = cases[f"{scene}-00-{role}"]
            for t in (0, 1):
                keys = [f"{scene}-{t}{d}-{role}" for d in (0, 1)]
                shift = (t if role == "high" else -t) if target == role else 0
                for d, key in enumerate(keys):
                    r = cases[key]
                    check(r["case_id"] == key and r["scene_id"] == scene and r["variant"] == f"{t}{d}" and
                          r["split"] == "train" and r["task"] == "read" and r["value_labels"] is False and
                          r["answer_type"] == "integer" and type(r["expected"]) is int and
                          r["expected"] == first["expected"] + shift and r["target_role"] == target and
                          all(r[k] == first[k] for k in ("question", "unit", "read_label")), "probe mismatch: " + key)
                check(cases[keys[0]]["image_sha256"] != cases[keys[1]]["image_sha256"], "identical images")
                pairs.append(keys)
    return pairs


def observe(case, output):
    check(isinstance(output, str), "expected model text: " + case["case_id"])
    raw = parse_output(case, output)
    # Both channels require a genuine integer with the requested unit.
    return dict(raw=raw["status"], value=parse(case, output))


def side_metrics(keys, cases, results, base):
    def correct(data, k):
        return data[k]["value"] == cases[k]["expected"]

    def invalid_raw(data, k):
        return data[k]["raw"] not in ("correct", "wrong_numeric")

    def invalid_formatted(data, k):
        return data[k]["value"] is None

    errors = [abs(results[k]["value"] - cases[k]["expected"]) for k in keys if not invalid_formatted(results, k)]
    metrics = dict(n=len(keys), correct=errors.count(0), raw_correct=sum(results[k]["raw"] == "correct" for k in keys),
                   gained=sum(correct(results, k) and not correct(base, k) for k in keys),
                   lost=sum(correct(base, k) and not correct(results, k) for k in keys),
                   mae=sum(errors) / len(errors) if errors else None)
    for kind, invalid in (("raw", invalid_raw), ("formatted", invalid_formatted)):
        metrics[kind + "_invalid"] = sum(invalid(results, k) for k in keys)
        metrics["new_" + kind + "_invalid"] = sum(invalid(results, k) and not invalid(base, k) for k in keys)
    return metrics


def classify(x, y, expected):
    if x == expected:
        return "both" if y == expected else "fit_only"
    if y == expected:
        return "control_only"
    if x is None or y is None:
        return "invalid_neither"
    return "same_wrong" if x == y else "different_wrong"


def target_moves(cases, results, d):
    """Separate the 8 moving-label questions from the 8 repeated fixed-label questions."""
    counts = dict(n=len(SCENES), valid=0, both=0, exact_delta=0, unchanged=0)
    for scene in SCENES:
        role = cases[f"{scene}-00-high"]["target_role"]
        a, b = [f"{scene}-{t}{d}-{role}" for t in (0, 1)]
        x, y = results[a]["value"], results[b]["value"]
        if x is not None and y is not None:
            counts["valid"] += 1
            counts["both"] += x == cases[a]["expected"] and y == cases[b]["expected"]
            counts["exact_delta"] += y - x == cases[b]["expected"] - cases[a]["expected"]
            counts["unchanged"] += x == y
    return counts


def summarize(cases, predictions):
    """Return a JSON-ready study summary and one record per arm and matched pair."""
    check(predictions.keys() == set(ARMS), "expected base, e1, e2, e4")
    pairs = matched_cases(cases)
    arms, rows = {}, []
    for arm in ARMS:
        texts = predictions[arm]
        check(texts.keys() == cases.keys(), "prediction coverage: " + arm)
        results = {k: observe(case, texts[k]) for k, case in cases.items()}
        if arm == "base":
            base = results
        report = arms[arm] = {}
        for d, side in enumerate(SIDES):
            report[side] = side_metrics([p[d] for p in pairs], cases, results, base)
            report[side]["target_moves"] = target_moves(cases, results, d)
        by_scene = {s: dict(n=0, fit=0, control=0, both=0) for s in SCENES}
        counts = Counter()
        for a, b in pairs:
            scene = cases[a]["scene_id"]
            expected = cases[a]["expected"]
            x, y = results[a]["value"], results[b]["value"]
            group = classify(x, y, expected)
            counts[group] += 1
            item = by_scene[scene]
            item["n"] += 1
            item["fit"] += x == expected
            item["control"] += y == expected
            item["both"] += group == "both"
            rows.append(dict(arm=arm, scene=scene, case_ids=[a, b], expected=expected, unit=cases[a]["unit"],
                             fit=results[a], control=results[b], group=group))
        categories = ("both", "same_wrong", "fit_only", "control_only", "different_wrong", "invalid_neither")
        report["pairs"] = dict(n=len(pairs), stable=counts["both"] + counts["same_wrong"],
                               **{k: counts[k] for k in categories})
        report["scenes"] = by_scene

    checks = {}
    for side in SIDES:
        final = arms["e4"][side]
        checks[side] = dict(improved=final["correct"] > arms["base"][side]["correct"],
                            raw_preserved=final["new_raw_invalid"] == 0,
                            formatted_preserved=final["new_formatted_invalid"] == 0)
    return dict(arms=arms, primary="e4", checks=checks, expand=all(all(c.values()) for c in checks.values())), rows
