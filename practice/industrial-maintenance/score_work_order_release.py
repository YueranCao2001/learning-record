"""Compare the exact work-order release pipeline with archived policies and raw weights."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evaluate_component_null import component_pair
from evaluate_work_order_acceptance import acceptance_results, divide, meets
from run_extraction_baseline import score_output, summarize
from work_order_judge import validate_answers
from work_order_release_runtime import copied_action, parsed_or_none


PROJECT = Path(__file__).resolve().parent
REPLIES = {"pilot": "pilot_raw_reply", "v2_verified": "v2_raw_reply", "raw_candidate": "candidate_raw_reply", "release": "raw_reply"}
METHODS = (*REPLIES, "pilot_action_with_rules")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def field_stats(rows, field):
    support = sum(row["gold_present"][field] for row in rows)
    hits = sum(row["gold_present"][field] and row["fields_match"][field] for row in rows)
    false_positives = sum(not row["gold_present"][field] and row["prediction_present"][field] for row in rows)
    return {"positive_support": support, "true_positive": hits, "recall": divide(hits, support),
            "negative_support": len(rows) - support, "false_positives": false_positives}


def report_confirmation(scored):
    old_path = PROJECT / "results/2026-12-02/phase1-acceptance/paired-scores.jsonl"
    old_rows = {row["sample_id"]: row for row in read_rows(old_path)}
    legacy = {p: {name: [r[name] for r in scored if r["panel"] == p] for name in METHODS} for p in ("primary", "diagnostics")}
    if [len(legacy[p]["pilot"]) for p in legacy] != [64, 16]:
        raise ValueError("Legacy core requires the original 64+16 E panels")
    old_flags = ("schema_valid", "source_grounded", "whole_record_match", "fields_match", "prediction_present")
    for name, group in legacy.items():
        for method in ("pilot", "v2_verified"):
            for row in group[method]:
                old = old_rows[row["sample_id"]][method]
                if any(row[key] != old[key] for key in old_flags):
                    raise ValueError(f"Archived reference changed for {name}/{method}/{row['sample_id']}")
    thresholds = json.loads((PROJECT / "work_order_acceptance_protocol.json").read_bytes())["policy"]
    external = {method: [r[method] for r in scored if r["panel"] == "external"] for method in METHODS}
    if not external["release"]:
        raise ValueError("Missing independent authentic external alarm and action coverage")
    combined = {}
    kinds = ("alarm_code", "historical_action")
    for method in METHODS:
        old = [row for panel in legacy.values() for row in panel[method]]
        new = external[method]
        combined[method] = {
            frame: {field: field_stats(rows, field) for field in kinds}
            for frame, rows in (("legacy", old), ("external", new), ("combined", old + new))
        }
    policies = {name: evaluate_policy(name, legacy, combined, thresholds) for name in ("release", "pilot_action_with_rules")}

    def action_net(name):
        stats = combined[name]["combined"]["historical_action"]
        return stats["true_positive"] - stats["false_positives"]

    dual, single = (policies[name]["release_eligible"] for name in ("release", "pilot_action_with_rules"))
    if single and (not dual or action_net("pilot_action_with_rules") >= action_net("release")):
        selected = "pilot_action_with_rules"
    else:
        selected = "release" if dual else None
    return {
        **policies[selected or "release"],
        "selected_package": selected,
        "package_checks": policies,
        "field_comparison": combined,
        "legacy_primary": {method: summarize(legacy["primary"][method]) for method in METHODS},
        "external": {method: summarize(external[method]) for method in METHODS},
        "archived_pilot_and_v2_reference_checks": 160,
    }


def evaluate_policy(method, legacy, combined, thresholds):
    compared = {
        name: {
            "role_verified": summarize(group[method]), "pilot": summarize(group["pilot"]),
            "pairs_vs_pilot": {"role_verified": component_pair(group["pilot"], group[method])},
            "pairs_vs_v2": component_pair(group["v2_verified"], group[method]),
        }
        for name, group in legacy.items()
    }
    legacy_result = acceptance_results(compared, thresholds)
    release = combined[method]
    kinds = ("alarm_code", "historical_action")
    checks = {}
    for key, field in zip(("alarm", "action"), kinds, strict=True):
        checks[f"min_{key}_positive_support"] = release["combined"][field]["positive_support"] >= thresholds[f"min_{key}_positive_support"]
        checks[f"min_{key}_recall"] = meets(release["combined"][field]["recall"], thresholds[f"min_{key}_recall"])
    supplement = {
        "authentic_external_alarm_support": release["external"]["alarm_code"]["positive_support"] >= thresholds["min_alarm_positive_support"],
        "authentic_external_alarm_recall": meets(release["external"]["alarm_code"]["recall"], thresholds["min_alarm_recall"]),
        "legacy_completed_action_support": release["legacy"]["historical_action"]["positive_support"] >= thresholds["min_action_positive_support"],
        "legacy_completed_action_recall": meets(release["legacy"]["historical_action"]["recall"], thresholds["min_action_recall"]),
    }
    for field in kinds:
        supplement[f"legacy_{field}_false_positives_no_worse"] = (
            release["legacy"][field]["false_positives"] <= combined["pilot"]["legacy"][field]["false_positives"]
        )
        stats = release["external"][field]
        supplement[f"external_{field}_negatives"] = stats["negative_support"] >= 2
        supplement[f"external_{field}_false_positives"] = stats["false_positives"] <= 1
    core = legacy_result["acceptance_checks"]
    return {
        "original_E_core_checks": core,
        "original_E_only_publication_checks": legacy_result["publication_checks"],
        "release_publication_checks": checks,
        "supplemental_guards": supplement,
        "release_eligible": all(core.values()) and all(checks.values()) and all(supplement.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local-labels", "predictions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, help="Required for confirmation, omitted for development")
    args = parser.parse_args()
    labels = read_rows(args.local_labels)
    predicted = read_rows(args.predictions)
    if (not labels or len({row["case_id"] for row in labels}) != len(labels)
            or [row["case_id"] for row in labels] != [row["sample_id"] for row in predicted]):
        raise ValueError("Missing, repeated or out-of-order work-order cases")
    panels = Counter(row["panel"] for row in labels)
    development = len(labels) == 56 and set(panels) == {"samples", "diagnostics"}
    protocol = PROJECT / "work-order-release-v2-protocol.json"
    if not development:
        if args.freeze is None or set(panels) != {"primary", "diagnostics", "external"}:
            parser.error("Confirmation requires the full manifest and freeze receipt")
        freeze = json.loads(args.freeze.read_bytes())
        run = json.loads(args.predictions.with_name("run-receipt.json").read_bytes())
        if (freeze["labels_sha256"] != sha(args.local_labels) or freeze["protocol_sha256"] != sha(protocol)
                or freeze["scorer_sha256"] != sha(Path(__file__))
                or freeze["runtime_sha256"] != run["runner_sha256"]
                or freeze["input_sha256"] != run["input_sha256"]
                or freeze["adapter_sha256"] != run["adapter_sha256"]
                or sha(args.predictions) != run["predictions_sha256"]):
            parser.error("The holdout references or score code differ from the frozen evidence")
    scored = []
    for ref, output in zip(labels, predicted, strict=True):
        validate_answers(ref["text"], ref["fields"])
        example = tuple(ref[key] for key in ("case_id", "asset", "text", "fields", "panel"))
        row = {
            method: score_output({**output, "raw_reply": output[key]}, example)
            for method, key in REPLIES.items()
        }
        pilot = parsed_or_none(output["pilot_raw_reply"])
        counterfactual = json.loads(output["raw_reply"])
        counterfactual["historical_action"], _ = copied_action(pilot, pilot, ref["asset"], ref["text"])
        row["pilot_action_with_rules"] = score_output({**output, "raw_reply": json.dumps(counterfactual)}, example)
        scored.append({"sample_id": ref["case_id"], "panel": ref["panel"],
                       "action_source": output["action_source"], "alarm_source": output["alarm_source"], **row})
    if development:
        stats = {method: summarize([r[method] for r in scored]) for method in METHODS}
        actions = {method: field_stats([r[method] for r in scored], "historical_action") for method in METHODS}
        summary = {"development": stats, "historical_action": actions}
    else:
        summary = report_confirmation(scored)
    source = {"labels_sha256": sha(args.local_labels), "raw_predictions_sha256": sha(args.predictions), "panels": panels}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps({**source, **summary}, indent=2) + "\n", encoding="utf-8", newline="\n")
    (args.output / "paired-scores.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in scored), encoding="utf-8", newline="\n",
    )
    print(json.dumps(summary.get("historical_action") if development else {
        key: summary[key] for key in ("original_E_core_checks", "release_publication_checks", "supplemental_guards", "release_eligible", "selected_package")
    }))


if __name__ == "__main__":
    main()
