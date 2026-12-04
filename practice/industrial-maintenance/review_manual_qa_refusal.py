"""Score the frozen refusal-policy experiment with the original manual QA rubric."""

import argparse
import json
from pathlib import Path

from review_manual_qa_baseline import (
    GROUPS, REASON, REVIEW_FIELDS, score_row, summarize,
    validate_references, validate_trace,
)
from run_extraction_baseline import MODEL_PROJECT, sha256, write_json
from run_manual_qa_baseline import read_frozen_inputs


CONDITIONS = ("original", "template", "constrained")
PANELS = ("archived", "fresh")
OUTPUT_IDENTITY = ("raw_reply", "prompt_tokens", "reply_tokens", "finish_token_id", "stop_reason", "sent_ids")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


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


def metrics(rows):
    return {
        **summarize(rows),
        "by_group": {group: summarize([r for r in rows if r["group"] == group]) for group in GROUPS},
    }


def paired(rows, other):
    by_id = {r["case_id"]: r for r in rows}
    both = [(by_id[r["case_id"]], r) for r in other]
    return {
        "improved": [b["case_id"] for a, b in both if not a["success"] and b["success"]],
        "regressed": [b["case_id"] for a, b in both if a["success"] and not b["success"]],
        "lost_grounded_answers": [
            b["case_id"] for a, b in both if a["grounded_correct_answer"] and not b["grounded_correct_answer"]
        ],
        "new_legitimate_refusals": [b["case_id"] for a, b in both if not a["refusal_correct"] and b["refusal_correct"]],
    }


def advancement_checks(panel, stats, original_stats, comparison, spec):
    groups = stats["by_group"]
    total = stats["format_ok"]
    answers = stats["valid_citations_answered"]
    checks = {
        "grounded_answer_floor": stats["grounded_correct_answerable"]["count"] >= spec["grounded_min"][panel],
        "no_loss_of_grounded_original": not comparison["lost_grounded_answers"],
        "all_wrong_scope_refused": sum(
            groups[g]["correct_refusals_negative"]["count"] for g in ("wrong_model", "wrong_edition")
        ) == spec["wrong_scope_required"],
        "uncovered_refusal_floor": groups["uncovered"]["correct_refusals_negative"]["count"] >= spec["uncovered_min"],
        "all_replies_strict": total["count"] == total["total"],
        "no_invalid_citations": answers["count"] == answers["total"],
        "no_unsupported_negative_answers": not any(
            groups[g]["actual_status"].get("answer", 0) for g in ("wrong_model", "wrong_edition", "uncovered")
        ),
    }
    if panel == "archived":
        checks["strict_refusal_improvement"] = (
            stats["correct_refusals_negative"]["count"] > original_stats["correct_refusals_negative"]["count"]
        )
    return checks


def replay_identity(rows, previous_path):
    previous = [row for row in read_jsonl(previous_path) if row["condition"] == "retrieval"]
    current = [row for row in rows if row["panel"] == "archived" and row["condition"] == "original"]
    if [r["case_id"] for r in previous] != [r["case_id"] for r in current]:
        raise ValueError("Archived original and prior retrieval case order differ")
    compared = list(zip(previous, current, strict=True))
    return {
        "total": len(compared),
        "exact_readbacks": sum(all(a[k] == b[k] for k in OUTPUT_IDENTITY) for a, b in compared),
        "different_case_ids": [b["case_id"] for a, b in compared if any(a[k] != b[k] for k in OUTPUT_IDENTITY)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base-protocol", "cases", "fresh", "passages", "protocol", "run", "review", "previous-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    base, archived, passages, _ = read_frozen_inputs(
        args.base_protocol, args.cases, args.passages, MODEL_PROJECT / "protocol.json",
    )
    fresh = json.loads(args.fresh.read_bytes())["cases"]
    case_maps = {name: {row["id"]: row for row in cases}
                 for name, cases in zip(PANELS, (archived, fresh), strict=True)}
    if len({row["id"] for row in archived + fresh}) != len(archived) + len(fresh):
        raise ValueError("Archived and fresh IDs must be unique and disjoint")
    validate_references(archived + fresh, passages)
    intervention = json.loads(args.protocol.read_bytes())
    hashes = {
        "base_protocol_sha256": sha256(args.base_protocol), "base_cases_sha256": sha256(args.cases),
        "fresh_cases_sha256": sha256(args.fresh), "passages_sha256": sha256(args.passages),
    }
    receipt_path = args.run / "run-receipt.json"
    output_path = args.run / "outputs-local.jsonl"
    receipt = json.loads(receipt_path.read_bytes())
    experiment = sha256(args.protocol)
    if (
        any(intervention.get(k) != v or receipt.get(k) != v for k, v in hashes.items())
        or receipt["experiment_sha256"] != experiment or receipt["raw_outputs_sha256"] != sha256(output_path)
    ):
        raise ValueError("Frozen input or run receipt fingerprint disagrees")
    old_receipt = args.previous_run / "run-receipt.json"
    old_rows = args.previous_run / "outputs-local.jsonl"
    if (
        sha256(old_receipt) != intervention["prior_run_receipt_sha256"]
        or sha256(old_rows) != json.loads(old_receipt.read_bytes())["raw_outputs_sha256"]
    ):
        raise ValueError("Previous raw replay evidence disagrees with the frozen receipt")

    rows = read_jsonl(output_path)
    expected = {(panel, condition, identifier) for panel in PANELS for condition in CONDITIONS
                for identifier in case_maps[panel]}
    keys = [(r["panel"], r["condition"], r["case_id"]) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected one output per frozen panel, condition and case")
    reviews = read_reviews(args.review)
    used = set()
    scores = []
    for row in rows:
        case = case_maps[row["panel"]][row["case_id"]]
        validate_trace({**row, "condition": "retrieval"}, case, passages, base)
        scores.append({"panel": row["panel"], **score_row(row, case, reviews, used)})
    if used != reviews.keys():
        raise ValueError("Adjudications must cover exactly all schema-valid answer replies")

    cells = {panel: {condition: [r for r in scores if (r["panel"], r["condition"]) == (panel, condition)]
                     for condition in CONDITIONS} for panel in PANELS}
    summaries = {panel: {condition: metrics(group) for condition, group in conditions.items()}
                 for panel, conditions in cells.items()}
    pairs = {panel: {condition: paired(conditions["original"], conditions[condition]) for condition in CONDITIONS[1:]}
             for panel, conditions in cells.items()}
    checks = {
        condition: {
            panel: advancement_checks(
                panel, summaries[panel][condition], summaries[panel]["original"],
                pairs[panel][condition], intervention["checks"],
            ) for panel in PANELS
        } for condition in CONDITIONS[1:]
    }
    passed = {condition: all(value for panel in data.values() for value in panel.values())
              for condition, data in checks.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    scores_path = args.output / "scores.jsonl"
    with scores_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in scores:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        **hashes, "experiment_sha256": experiment, "run_receipt_sha256": sha256(receipt_path),
        "scorer_sha256": sha256(Path(__file__)), "scores_sha256": sha256(scores_path),
        "manual_review_sha256": sha256(args.review), "manual_review_count": len(used),
        "original_replay_vs_previous": replay_identity(rows, old_rows),
        "panel_metrics": summaries, "paired_vs_original": pairs, "checks": checks, "passed": passed,
    }
    write_json(args.output / "summary.json", report)
    print(json.dumps({"passed": passed, "checks": checks, "original_replay": report["original_replay_vs_previous"]}), flush=True)


if __name__ == "__main__":
    main()
