"""Score paired fixed-test predictions and apply the locked release gates."""

from fractions import Fraction

from evaluate import Submission, compare_paired, score_submissions, summarize
from evaluate_candidate import JUDGMENT_FIELDS, changed_rows, metric_deltas

GENERATION_FIELDS = (
    "raw_reply",
    "prompt_tokens",
    "reply_tokens",
    "stop_reason",
    "finish_token_id",
)


def _paired_keys(rows):
    return [(row["sample_id"], row["expected_intent"], row["prompt_tokens"]) for row in rows]


def _score(rows, split_by_id):
    return score_submissions(
        Submission(
            sample_id=row["sample_id"],
            expected_intent=row["expected_intent"],
            raw_reply=row["raw_reply"],
            same_domain_oos=split_by_id[row["sample_id"]] == "same_domain_oos",
        )
        for row in rows
    )


def _archive_reply(row, score):
    return {
        **{field: row[field] for field in GENERATION_FIELDS},
        **{field: getattr(score.judgment, field) for field in JUDGMENT_FIELDS},
    }


def _exact_rate(metric):
    return Fraction(metric["numerator"], metric["denominator"])


def _exact_macro_f1(metrics):
    per_intent = metrics["in_scope_per_intent"]
    scores = []
    for counts in per_intent.values():
        tp = counts["true_positive"]
        denominator = 2 * tp + counts["false_positive"] + counts["false_negative"]
        scores.append(Fraction(2 * tp, denominator) if denominator else Fraction(0))
    return sum(scores) / len(scores)


def _gate(value, threshold, *, minimum, unit):
    return {
        "value": float(value * 100),
        "threshold": float(threshold * 100),
        "comparison": ">=" if minimum else "<=",
        "unit": unit,
        "passed": value >= threshold if minimum else value <= threshold,
    }


def _quality_gates(baseline, candidate):
    for name in ("format_valid_rate", "official_oos_recall", "in_scope_false_reject_rate"):
        if not baseline[name]["denominator"]:
            raise ValueError(f"Cannot apply fixed-test gate without a nonempty {name} slice")
    two_points = Fraction(2, 100)
    return {
        "candidate_format_valid_rate": _gate(
            _exact_rate(candidate["format_valid_rate"]),
            Fraction(98, 100),
            minimum=True,
            unit="percent",
        ),
        "in_scope_macro_f1_gain": _gate(
            _exact_macro_f1(candidate) - _exact_macro_f1(baseline),
            two_points,
            minimum=True,
            unit="percentage_points",
        ),
        "official_oos_recall_loss": _gate(
            _exact_rate(baseline["official_oos_recall"]) - _exact_rate(candidate["official_oos_recall"]),
            two_points,
            minimum=False,
            unit="percentage_points",
        ),
        "in_scope_false_reject_increase": _gate(
            _exact_rate(candidate["in_scope_false_reject_rate"])
            - _exact_rate(baseline["in_scope_false_reject_rate"]),
            two_points,
            minimum=False,
            unit="percentage_points",
        ),
    }


def build_fixed_report(baseline_rows, candidate_rows, split_by_id):
    """Return paired JSONL records and a summary for the fixed and diagnostic splits."""
    if set(split_by_id.values()) != {"test", "same_domain_oos"}:
        raise ValueError("Expected the fixed test and the same-domain OOS splits")
    keys = _paired_keys(baseline_rows)
    if keys != _paired_keys(candidate_rows):
        raise ValueError("Fixed runs differ in row order, reference label, or prompt length")
    ids = [sample_id for sample_id, _, _ in keys]
    if len(ids) != len(set(ids)) or set(ids) != set(split_by_id):
        raise ValueError("Fixed prediction IDs do not match the unique manifest IDs")

    baseline = _score(baseline_rows, split_by_id)
    candidate = _score(candidate_rows, split_by_id)
    baseline_metrics = summarize(baseline)
    candidate_metrics = summarize(candidate)
    gates = _quality_gates(baseline_metrics, candidate_metrics)

    paired_rows = []
    for before, after in zip(baseline_rows, candidate_rows, strict=True):
        sample_id = before["sample_id"]
        paired_rows.append({
            "sample_id": sample_id,
            "split": split_by_id[sample_id],
            "expected_intent": before["expected_intent"],
            "baseline": _archive_reply(before, baseline[sample_id]),
            "candidate": _archive_reply(after, candidate[sample_id]),
        })
    per_intent_deltas = {
        intent: (counts["f1"] - baseline_metrics["in_scope_per_intent"][intent]["f1"]) * 100
        for intent, counts in candidate_metrics["in_scope_per_intent"].items()
    }
    changes = changed_rows(baseline, candidate)
    for row in changes:
        row["split"] = split_by_id[row["sample_id"]]

    return paired_rows, {
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "metric_deltas_pp": metric_deltas(baseline_metrics, candidate_metrics),
        "per_intent_f1_deltas_pp": per_intent_deltas,
        "paired": compare_paired(baseline, candidate),
        "changed_rows": changes,
        "gates": gates,
        "all_gates_passed": all(gate["passed"] for gate in gates.values()),
    }
