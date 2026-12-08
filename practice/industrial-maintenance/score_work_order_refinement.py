"""Apply unchanged publication gates and a fresh completed-action confirmation gate."""

import argparse
import json
from pathlib import Path

from score_work_order_release import PROJECT, REPLIES, field_stats, read_rows, report_confirmation, score_output, sha


BOUNDARY_RUNNER = PROJECT / "apply_work_order_action_boundaries.py"
RULES = PROJECT / "work-order-action-boundary-protocol.json"
VARIANTS = ("pilot_action_with_rules", "release")


def read_scored(labels_path, prediction_path, commitment):
    receipt = json.loads(prediction_path.with_name("run-receipt.json").read_bytes())
    if (commitment["labels_sha256"] != sha(labels_path) or commitment["input_sha256"] != receipt["input_sha256"]
            or receipt["action_boundaries_sha256"] != sha(BOUNDARY_RUNNER)
            or receipt["predictions_sha256"] != sha(prediction_path)):
        raise ValueError("Refinement inputs, code or output differ from frozen fingerprints")
    cases, output = read_rows(labels_path), read_rows(prediction_path)
    if not cases or [row["case_id"] for row in cases] != [row["sample_id"] for row in output]:
        raise ValueError("Refinement predictions do not cover the frozen rows in order")
    method_keys = {**REPLIES, "pilot_action_with_rules": "pilot_rules_raw_reply"}
    for case, record in zip(cases, output, strict=True):
        example = tuple(case[key] for key in ("case_id", "asset", "text", "fields", "panel"))
        results = {method: score_output({**record, "raw_reply": record[key]}, example)
                   for method, key in method_keys.items()}
        yield {"sample_id": case["case_id"], "panel": case["panel"], "action_source": record["action_source"],
               "pilot_rules_action_source": record["pilot_rules_action_source"], **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("original-labels", "original-predictions", "fresh-labels", "fresh-predictions", "freeze", "output"):
        parser.add_argument(f"--{label}", type=Path, required=True)
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_bytes())
    if (freeze["scorer_sha256"] != sha(Path(__file__)) or freeze["action_boundaries_sha256"] != sha(BOUNDARY_RUNNER)
            or freeze["refinement_protocol_sha256"] != sha(RULES)):
        parser.error("The refinement or its score protocol differs from the freeze")
    original = list(read_scored(args.original_labels, args.original_predictions, freeze["original"]))
    fresh = list(read_scored(args.fresh_labels, args.fresh_predictions, freeze["fresh"]))
    summary = report_confirmation(original)
    action = "historical_action"
    fresh_stats = {name: field_stats([row[name] for row in fresh], action)
                   for name in (*REPLIES, "pilot_action_with_rules")}
    guards = {}
    for name in VARIANTS:
        row = fresh_stats[name]
        guards[name] = {
            "fresh_action_support": row["positive_support"] >= 4,
            "fresh_negative_support": row["negative_support"] >= 4,
            "fresh_action_exact_recall": row["recall"] is not None and row["recall"] >= 0.5,
            "fresh_action_false_positives": row["false_positives"] <= 1,
        }

    def combined_net(name):
        stats = summary["field_comparison"][name]["combined"][action]
        return stats["true_positive"] - stats["false_positives"]

    qualifying = [name for name in VARIANTS if summary["package_checks"][name]["release_eligible"] and all(guards[name].values())]
    chosen = max(qualifying, key=combined_net) if qualifying else None
    summary = {
        **summary, **summary["package_checks"][chosen or "release"],
        "release_eligible": chosen is not None, "selected_package": chosen,
        "fresh_case_count": len(fresh), "fresh_action_comparison": fresh_stats, "fresh_guards": guards,
        "freeze_sha256": sha(args.freeze),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, rows in (("original-paired-scores.jsonl", original), ("fresh-paired-scores.jsonl", fresh)):
        (args.output / name).write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
                                        encoding="utf-8", newline="\n")
    print(json.dumps({"eligible": chosen is not None, "selected": chosen, "fresh_guards": guards,
                      "first_frame_eligible": {k: p["release_eligible"] for k, p in summary["package_checks"].items()}}))


if __name__ == "__main__":
    main()
