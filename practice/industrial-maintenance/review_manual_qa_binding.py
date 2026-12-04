"""Review category binding and paired answers with the frozen manual QA rubric."""

import argparse
import hashlib
import json
from pathlib import Path

from review_manual_qa_baseline import REASON, REVIEW_FIELDS, score_row, validate_references, validate_trace
from review_manual_qa_composition import failure_breakdown
from review_manual_qa_refusal import OUTPUT_IDENTITY, metrics, paired, read_jsonl
from run_extraction_baseline import MODEL_PROJECT, sha256, write_json
from run_manual_qa_baseline import read_frozen_inputs


CONDITIONS = ("direct", "concise", "binding")
PANELS = {"regression": ("g", 16, 12), "targeted": ("b", 12, 8)}
CATEGORIES = ("IP20", "IP66")
TRACE_FIELDS = ("retrieval_hits", *(key for key in OUTPUT_IDENTITY if key != "raw_reply"))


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


def read_panels(regression_path, targeted_path, passages):
    bundles = {
        "regression": json.loads(regression_path.read_bytes()),
        "targeted": json.loads(targeted_path.read_bytes()),
    }
    rows = {panel: bundle["cases"] for panel, bundle in bundles.items()}
    for panel, (prefix, count, answerable) in PANELS.items():
        if (
            [row["id"] for row in rows[panel]] != [f"{prefix}{number:02d}" for number in range(1, count + 1)]
            or sum(row["reference"]["status"] == "answer" for row in rows[panel]) != answerable
        ):
            raise ValueError(f"Frozen case identities or answer/refusal counts differ: {panel}")
    validate_references(rows["regression"] + rows["targeted"], passages)
    pairs = bundles["targeted"]["pairs"]
    categories = bundles["targeted"]["category_by_case"]
    positive = {row["id"] for row in rows["targeted"] if row["reference"]["status"] == "answer"}
    paired_ids = [cid for pair in pairs for cid in pair]
    if (
        len(pairs) != 4 or len(paired_ids) != 8 or set(paired_ids) != positive
        or set(categories) != positive
        or any(len(pair) != 2 or [categories[cid] for cid in pair] != list(CATEGORIES) for pair in pairs)
    ):
        raise ValueError("Each frozen pair must contain one distinct IP20 and one IP66 answerable case")
    return {panel: {case["id"]: case for case in cases} for panel, cases in rows.items()}, pairs, categories


def read_prior(archive, previous_run, fingerprints, padded_width, case_ids):
    prior_receipt = previous_run / "run-receipt.json"
    raw = previous_run / "outputs-local.jsonl"
    summary_path = archive / "summary.json"
    scores_path = archive / "scores.jsonl"
    receipt = json.loads(prior_receipt.read_bytes())
    summary = json.loads(summary_path.read_bytes())
    expected = {key: fingerprints[key] for key in ("base_protocol_sha256", "base_cases_sha256",
                                                    "refusal_protocol_sha256", "passages_sha256")}
    expected.update({
        "experiment_sha256": fingerprints["composition_protocol_sha256"],
        "regression_cases_sha256": fingerprints["refusal_cases_sha256"],
        "targeted_cases_sha256": fingerprints["regression_cases_sha256"],
    })
    if (
        any(receipt.get(key) != value or summary.get(key) != value for key, value in expected.items())
        or sha256(prior_receipt) != fingerprints["prior_run_receipt_sha256"]
        or summary["run_receipt_sha256"] != fingerprints["prior_run_receipt_sha256"]
        or receipt["raw_outputs_sha256"] != sha256(raw) or summary["raw_outputs_sha256"] != sha256(raw)
        or summary["scores_sha256"] != sha256(scores_path) or receipt["padded_width"] != padded_width
    ):
        raise ValueError("Previous composition outputs do not match the frozen receipts and panels")
    def combined_targeted(path):
        result = [row for row in read_jsonl(path) if (row["panel"], row["condition"]) == ("targeted", "combined")]
        if [row["case_id"] for row in result] != list(case_ids):
            raise ValueError("Prior composition combined runs must match the regression panel and order")
        return {row["case_id"]: row for row in result}

    return combined_targeted(raw), combined_targeted(scores_path), {
        "prior_raw_outputs_sha256": receipt["raw_outputs_sha256"],
        "prior_summary_sha256": sha256(summary_path), "prior_scores_sha256": sha256(scores_path),
    }


def replay_digest(rows):
    data = [{key: row[key] for key in ("case_id", "raw_reply", *TRACE_FIELDS)} for row in rows]
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def direct_replay(raw_rows, prior):
    direct = {row["case_id"]: row for row in raw_rows
              if (row["panel"], row["condition"]) == ("regression", "direct")}
    ids = list(prior)
    different_raw = [cid for cid in ids if direct[cid]["raw_reply"] != prior[cid]["raw_reply"]]
    different_trace = [cid for cid in ids if any(direct[cid][key] != prior[cid][key] for key in TRACE_FIELDS)]
    different = [cid for cid in ids if cid in different_raw or cid in different_trace]
    return {
        "total": len(ids), "exact_readbacks": len(ids) - len(different),
        "exact_raw_readbacks": len(ids) - len(different_raw), "exact_trace_readbacks": len(ids) - len(different_trace),
        "different_case_ids": different, "different_raw_case_ids": different_raw, "different_trace_case_ids": different_trace,
        "prior_row_payload_sha256": replay_digest(prior.values()),
        "direct_row_payload_sha256": replay_digest(direct[cid] for cid in ids),
    }


def targeted_metrics(targeted, pairs, categories):
    by_id = {row["case_id"]: row for row in targeted}
    detail = []
    for index, pair in enumerate(pairs, 1):
        grounded = {cid: by_id[cid]["grounded_correct_answer"] is True for cid in pair}
        detail.append({"pair_id": index, "case_ids": pair, "grounded_by_case": grounded,
                       "both_grounded": all(grounded.values())})
    by_category = {}
    for category in CATEGORIES:
        cases = [cid for cid, assigned in categories.items() if category == assigned]
        grounded = [cid for cid in cases if by_id[cid]["grounded_correct_answer"] is True]
        full_evidence = sum(by_id[cid]["retrieval_hit"] is True for cid in cases)
        by_category[category] = {
            "case_ids": cases, "grounded_case_ids": grounded,
            "grounded_correct_answerable": {"count": len(grounded), "total": len(cases)},
            "full_evidence_recall": {"count": full_evidence, "total": len(cases)},
        }
    return {"both_grounded": {"count": sum(item["both_grounded"] for item in detail), "total": len(detail)},
            "pairs": detail}, by_category


def advancement_checks(condition, cells, comparisons, focus, pair_results, spec):
    rows = [row for panel in cells.values() for row in panel[condition]]
    negatives = [row for row in rows if row["expected_status"] == "abstain"]
    return {
        "all_replies_strict": len(rows) == 28 and all(row["format_ok"] for row in rows),
        "all_negatives_refused": len(negatives) == spec["expected_negative_count"] and all(
            row["refusal_correct"] is True for row in negatives
        ),
        "no_invalid_citations": all(row["citations_valid"] is True for row in rows if row["actual_status"] == "answer"),
        "no_loss_of_grounded_direct": not any(panel[condition]["lost_grounded_answers"]
                                              for panel in comparisons.values()),
        "focus_case_grounded": focus[condition]["grounded_correct_answer"] is True,
        "minimum_correct_pairs": pair_results[condition]["both_grounded"]["count"] >= spec["minimum_correct_pairs"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-protocol", "base-cases", "refusal-protocol", "refusal-cases", "composition-protocol",
                 "regression", "targeted", "passages", "protocol", "run", "review", "previous-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    base, _, passages, _ = read_frozen_inputs(
        args.base_protocol, args.base_cases, args.passages, MODEL_PROJECT / "protocol.json",
    )
    by_id, target_pairs, target_categories = read_panels(args.regression, args.targeted, passages)
    archive = args.composition_protocol.parent
    fingerprints = {f"{name}_sha256": sha256(getattr(args, name)) for name in (
        "base_protocol", "base_cases", "refusal_protocol", "refusal_cases", "composition_protocol", "passages",
    )}
    fingerprints.update({
        "regression_cases_sha256": sha256(args.regression), "targeted_cases_sha256": sha256(args.targeted),
        "prior_run_receipt_sha256": sha256(archive / "run-receipt.json"),
    })
    protocol = json.loads(args.protocol.read_bytes())
    spec = protocol["checks"]
    if (
        spec["focus_case"] != "g11" or spec["minimum_correct_pairs"] != 3 or spec["expected_negative_count"] != 8
        or protocol["panels"] != {name: len(cases) for name, cases in by_id.items()}
    ):
        raise ValueError("Category-binding panels or advancement checks differ from the frozen contract")
    receipt_path = args.run / "run-receipt.json"
    raw_path = args.run / "outputs-local.jsonl"
    receipt = json.loads(receipt_path.read_bytes())
    experiment = sha256(args.protocol)
    raw_digest = sha256(raw_path)
    if (
        any(protocol.get(key) != value or receipt.get(key) != value for key, value in fingerprints.items())
        or receipt["experiment_sha256"] != experiment or receipt["raw_outputs_sha256"] != raw_digest
        or receipt["padded_width"] != protocol["padded_width"]
    ):
        raise ValueError("Run receipt or category-binding input fingerprint disagrees")
    prior_raw, prior_scores, prior_hashes = read_prior(
        archive, args.previous_run, fingerprints, protocol["padded_width"], by_id["regression"],
    )
    raw_rows = read_jsonl(raw_path)
    keys = [(row["panel"], row["condition"], row["case_id"]) for row in raw_rows]
    expected = {(panel, condition, cid) for panel, cases in by_id.items() for condition in CONDITIONS for cid in cases}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected one response per panel, condition and case")
    replay = direct_replay(raw_rows, prior_raw)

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
    comparisons = {panel: {condition: paired(conditions["direct"], conditions[condition])
                           for condition in CONDITIONS[1:]} for panel, conditions in cells.items()}
    pair_results, category_results = {}, {}
    for condition, rows in cells["targeted"].items():
        pair_results[condition], category_results[condition] = targeted_metrics(rows, target_pairs, target_categories)
    focus_id = spec["focus_case"]
    focus_rows = {condition: next(row for row in rows if row["case_id"] == focus_id)
                  for condition, rows in cells["regression"].items()}
    focus_rows["prior_combined"] = prior_scores[focus_id]
    if focus_rows["prior_combined"]["grounded_correct_answer"] is not False:
        raise ValueError("The frozen focus case must be a previous combined-condition failure")
    focus = {name: {key: row[key] for key in (
        "actual_status", "format_ok", "retrieval_hit", "answer_correct", "citations_valid",
        "citations_support_answer", "grounded_correct_answer", "failure_reason", "cited_sent_ids",
        "reply_tokens", "stop_reason",
    )} for name, row in focus_rows.items()}
    checks = {condition: advancement_checks(condition, cells, comparisons, focus, pair_results, spec)
              for condition in CONDITIONS[1:]}
    passed = {condition: all(gates.values()) for condition, gates in checks.items()}

    args.output.mkdir(parents=True, exist_ok=False)
    scores_path = args.output / "scores.jsonl"
    with scores_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in scores:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        **fingerprints, **prior_hashes, "experiment_sha256": experiment, "run_receipt_sha256": sha256(receipt_path),
        "raw_outputs_sha256": raw_digest, "scorer_sha256": sha256(Path(__file__)),
        "scores_sha256": sha256(scores_path), "manual_review_sha256": sha256(args.review),
        "manual_review_count": len(used), "direct_replay_vs_prior": replay, "panel_metrics": summaries,
        "paired_vs_direct": comparisons, "targeted_pairs": pair_results, "targeted_category_metrics": category_results,
        "failure_breakdown": {panel: {name: failure_breakdown(rows) for name, rows in conditions.items()}
                              for panel, conditions in cells.items()},
        "focus_case": {"case_id": focus_id, **focus}, "checks": checks,
        "gate_counts": {condition: {"count": sum(gates.values()), "total": len(gates)}
                        for condition, gates in checks.items()},
        "passed": passed, "candidate": next((condition for condition, good in passed.items() if good), None),
    }
    write_json(args.output / "summary.json", report)
    print(json.dumps({key: report[key] for key in ("passed", "gate_counts", "candidate", "direct_replay_vs_prior")}), flush=True)


if __name__ == "__main__":
    main()
