"""Review the combined refusal policy against both single interventions."""

import argparse
import json
from pathlib import Path

from review_manual_qa_baseline import REASON, REVIEW_FIELDS, score_row, validate_references, validate_trace
from review_manual_qa_refusal import metrics, paired, read_jsonl
from run_extraction_baseline import MODEL_PROJECT, sha256, write_json
from run_manual_qa_baseline import read_frozen_inputs


CONDITIONS = ("template", "constrained", "combined")
PANELS = {"regression": ("f", 16, 8), "targeted": ("g", 16, 12)}


def read_reviews(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list):
        raise ValueError("Expected a list of answer adjudications")
    reviews = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != REVIEW_FIELDS:
            raise ValueError("Unexpected adjudication fields")
        key = row["case_id"], row["condition"]
        if (
            not isinstance(key[0], str) or not key[0] or key[1] not in CONDITIONS or key in reviews
            or type(row["answer_correct"]) is not bool or type(row["citations_support"]) is not bool
            or not isinstance(row["reason"], str) or len(row["reason"]) > 64
            or not REASON.fullmatch(row["reason"])
        ):
            raise ValueError("Invalid or duplicate answer adjudication")
        reviews[key] = row
    return reviews


def read_panel(path, name):
    prefix, count, answerable = PANELS[name]
    rows = json.loads(path.read_bytes())["cases"]
    if (
        [row["id"] for row in rows] != [f"{prefix}{number:02d}" for number in range(1, count + 1)]
        or sum(row["reference"]["status"] == "answer" for row in rows) != answerable
    ):
        raise ValueError(f"Panel identity or answer/refusal counts differ: {name}")
    return rows


def read_prior_evidence(protocol_path, fingerprints):
    archive = protocol_path.parent
    receipt_path = archive / "run-receipt.json"
    summary_path = archive / "summary.json"
    scores_path = archive / "scores.jsonl"
    receipt = json.loads(receipt_path.read_bytes())
    summary = json.loads(summary_path.read_bytes())
    references = {
        "base_protocol_sha256": fingerprints["base_protocol_sha256"],
        "base_cases_sha256": fingerprints["base_cases_sha256"],
        "passages_sha256": fingerprints["passages_sha256"],
        "fresh_cases_sha256": fingerprints["regression_cases_sha256"],
        "experiment_sha256": fingerprints["refusal_protocol_sha256"],
    }
    if (
        any(receipt.get(key) != value or summary.get(key) != value for key, value in references.items())
        or summary["run_receipt_sha256"] != fingerprints["prior_run_receipt_sha256"]
        or summary["scores_sha256"] != sha256(scores_path)
    ):
        raise ValueError("Frozen first refusal experiment and prior score archive disagree")
    rows = read_jsonl(scores_path)
    expected = {f"f{number:02d}" for number in range(1, 17)}
    prior = {
        condition: [row for row in rows if (row["panel"], row["condition"]) == ("fresh", condition)]
        for condition in CONDITIONS[:2]
    }
    if any(len(rows) != len(expected) or {r["case_id"] for r in rows} != expected for rows in prior.values()):
        raise ValueError("Prior archive must contain every regression case under both single interventions")
    return prior, sha256(summary_path), sha256(scores_path)


def failure_breakdown(rows):
    answerable = [row for row in rows if row["expected_status"] == "answer"]
    eligible = [row for row in answerable if row["retrieval_hit"] is True]
    return {
        "full_evidence_recall": {"count": len(eligible), "total": len(answerable)},
        "retrieval_miss_ids": [row["case_id"] for row in answerable if row["retrieval_hit"] is False],
        "refused_without_full_evidence_ids": [
            row["case_id"] for row in answerable
            if row["actual_status"] == "abstain" and row["retrieval_hit"] is False
        ],
        "false_refusal_with_evidence_ids": [row["case_id"] for row in eligible if row["actual_status"] == "abstain"],
        "grounded_with_full_evidence": {
            "count": sum(row["grounded_correct_answer"] is True for row in eligible), "total": len(eligible),
        },
    }


def replay_scores(prior, current):
    prior_by_id = {row["case_id"]: row for row in prior}
    changed = []
    for row in current:
        compare = {key: value for key, value in row.items() if key != "panel"}
        original = {key: value for key, value in prior_by_id[row["case_id"]].items() if key != "panel"}
        if compare != original:
            changed.append(row["case_id"])
    return {"total": len(current), "exact_score_readbacks": len(current) - len(changed), "changed_case_ids": changed}


def advancement_checks(cells, summaries, template_pairs, focus, spec):
    combined = [row for panel in cells.values() for row in panel["combined"]]
    negatives = [row for row in combined if row["expected_status"] == "abstain"]
    submitted = [row for row in combined if row["actual_status"] == "answer"]
    return {
        "all_replies_strict": len(combined) == 32 and all(row["format_ok"] for row in combined),
        "all_negatives_refused": len(negatives) == spec["expected_negative_count"] and all(
            row["refusal_correct"] is True for row in negatives
        ),
        "no_invalid_citations": all(row["citations_valid"] is True for row in submitted),
        "no_loss_of_grounded_template": not any(pair["lost_grounded_answers"] for pair in template_pairs.values()),
        "reference_repairs_grounded": all(item["combined"]["grounded_correct_answer"] is True for item in focus.values()),
        "targeted_grounded_floor": summaries["targeted"]["combined"]["grounded_correct_answerable"]["count"]
        >= spec["targeted_grounded_min"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-protocol", "base-cases", "refusal-protocol", "regression", "targeted", "passages",
                 "protocol", "run", "review", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    base, _, passages, _ = read_frozen_inputs(
        args.base_protocol, args.base_cases, args.passages, MODEL_PROJECT / "protocol.json",
    )
    case_lists = {panel: read_panel(getattr(args, panel), panel) for panel in PANELS}
    validate_references(case_lists["regression"] + case_lists["targeted"], passages)
    fingerprints = {
        "base_protocol_sha256": sha256(args.base_protocol), "base_cases_sha256": sha256(args.base_cases),
        "refusal_protocol_sha256": sha256(args.refusal_protocol),
        "regression_cases_sha256": sha256(args.regression), "targeted_cases_sha256": sha256(args.targeted),
        "passages_sha256": sha256(args.passages),
        "prior_run_receipt_sha256": sha256(args.refusal_protocol.parent / "run-receipt.json"),
    }
    intervention = json.loads(args.protocol.read_bytes())
    spec = intervention["checks"]
    if (
        spec["require_reference_repairs"] != ["f04", "f08"]
        or spec["targeted_grounded_min"] != 9 or spec["expected_negative_count"] != 12
    ):
        raise ValueError("Combined-condition advancement checks are not the frozen contract")
    receipt_path = args.run / "run-receipt.json"
    raw_path = args.run / "outputs-local.jsonl"
    receipt = json.loads(receipt_path.read_bytes())
    experiment = sha256(args.protocol)
    raw_digest = sha256(raw_path)
    if (
        any(intervention.get(key) != value or receipt.get(key) != value for key, value in fingerprints.items())
        or receipt["experiment_sha256"] != experiment or receipt["raw_outputs_sha256"] != raw_digest
    ):
        raise ValueError("Run receipt or composition input fingerprint disagrees")
    prior, prior_summary_digest, prior_scores_digest = read_prior_evidence(args.refusal_protocol, fingerprints)
    by_id = {panel: {case["id"]: case for case in cases} for panel, cases in case_lists.items()}
    raw_rows = read_jsonl(raw_path)
    keys = [(row["panel"], row["condition"], row["case_id"]) for row in raw_rows]
    expected = {(panel, condition, identifier) for panel, cases in by_id.items()
                for condition in CONDITIONS for identifier in cases}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected one response per panel, condition and case")

    reviews = read_reviews(args.review)
    used = set()
    scores = []
    for row in raw_rows:
        case = by_id[row["panel"]][row["case_id"]]
        validate_trace({**row, "condition": "retrieval"}, case, passages, base)
        scores.append({"panel": row["panel"], **score_row(row, case, reviews, used)})
    if used != reviews.keys():
        raise ValueError("Adjudications must cover exactly the schema-valid answer replies")
    cells = {panel: {condition: [row for row in scores if (row["panel"], row["condition"]) == (panel, condition)]
                     for condition in CONDITIONS} for panel in PANELS}
    summaries = {panel: {condition: metrics(rows) for condition, rows in conditions.items()}
                 for panel, conditions in cells.items()}
    pairs = {control: {panel: paired(conditions[control], conditions["combined"])
                       for panel, conditions in cells.items()} for control in CONDITIONS[:2]}
    prior_controls = {condition: {row["case_id"]: row for row in rows} for condition, rows in prior.items()}
    if any(prior_controls["constrained"][cid]["grounded_correct_answer"] is not False
           or prior_controls["template"][cid]["grounded_correct_answer"] is not True
           for cid in spec["require_reference_repairs"]):
        raise ValueError("Focus cases must be prior constrained losses with grounded template answers")
    current_focus = {condition: {row["case_id"]: row for row in rows}
                     for condition, rows in cells["regression"].items()}
    focus = {}
    for cid in spec["require_reference_repairs"]:
        rows = {condition: items[cid] for condition, items in current_focus.items()}
        rows["prior_constrained"] = prior_controls["constrained"][cid]
        focus[cid] = {
            name: {key: row[key] for key in ("retrieval_hit", "grounded_correct_answer", "failure_reason")}
            for name, row in rows.items()
        }
    checks = advancement_checks(cells, summaries, pairs["template"], focus, spec)

    args.output.mkdir(parents=True, exist_ok=False)
    scores_path = args.output / "scores.jsonl"
    with scores_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in scores:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        **fingerprints, "experiment_sha256": experiment, "run_receipt_sha256": sha256(receipt_path),
        "raw_outputs_sha256": raw_digest, "scorer_sha256": sha256(Path(__file__)),
        "scores_sha256": sha256(scores_path), "manual_review_sha256": sha256(args.review),
        "manual_review_count": len(used), "prior_summary_sha256": prior_summary_digest,
        "prior_scores_sha256": prior_scores_digest,
        "panel_metrics": summaries,
        "paired_vs_template": pairs["template"], "paired_vs_constrained": pairs["constrained"],
        "failure_breakdown": {panel: {condition: failure_breakdown(rows) for condition, rows in conditions.items()}
                              for panel, conditions in cells.items()},
        "regression_replay_vs_prior": {condition: replay_scores(prior[condition], cells["regression"][condition])
                                       for condition in CONDITIONS[:2]},
        "reference_repairs": focus, "checks": checks, "passed": all(checks.values()),
    }
    write_json(args.output / "summary.json", report)
    print(json.dumps({"passed": report["passed"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
