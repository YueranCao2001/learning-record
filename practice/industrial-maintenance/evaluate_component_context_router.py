"""Compare frozen work-order routes using one shared bare-model verifier call per row."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import evaluate_component_verifier as verifier
from component_context_router import component_routes
from evaluate_component_hard_boundary import HARD, read_jsonl
from evaluate_component_null import ABLATION, DAY, PILOT, adapter_receipt, component_pair, verify_fresh_text
from evaluate_component_paired_context import PAIRED
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)
from work_order_judge import parse_reply


CONTEXT = DAY / "component-context-router"
ARCHIVED = (*verifier.ARCHIVED, "verifier_fresh")
CONDITIONS = ("pilot", "v1_verified", "context_shape_only", "context_verified")


def archived_name(name):
    return "verifier_fresh" if name == "fresh" else name


def validate_cohorts(cohorts):
    if tuple(len(cohorts[key]) for key in (*ARCHIVED, "fresh")) != (56, 40, 32, 24, 32, 32):
        raise ValueError("Expected 184 archived and 32 new D development records")
    previous = [row for key in ARCHIVED for row in cohorts[key]]
    fresh = cohorts["fresh"]
    ids = [row[0] for row in previous + fresh]
    if len(ids) != len(set(ids)) or any(row[1] != "D" for row in previous + fresh):
        raise ValueError("Expected disjoint asset-D-only development labels")
    if sum(row[3]["component"] is not None for row in fresh) != 16:
        raise ValueError("Expected 16 component-positive and 16 component-null records")
    verify_fresh_text(previous, fresh)


def compare(row, output, example, verification, v1_trigger, context_trigger):
    if v1_trigger is not None and context_trigger != v1_trigger:
        raise ValueError("Expanded route does not contain the original route")
    checked = verifier.compare(row, output, example, verification, context_trigger)
    return {
        "pilot": row,
        "v1_verified": checked["verified"] if v1_trigger is not None else row,
        "context_shape_only": checked["shape_only"],
        "context_verified": checked["verified"],
        "v1_trigger": v1_trigger,
        "context_trigger": context_trigger,
        "verifier": checked["verifier"],
    }


def route_measurements(rows, trigger_key):
    def false_positive(row):
        return not row["pilot"]["gold_present"]["component"] and row["pilot"]["prediction_present"]["component"]

    def matched_positive(row):
        return row["pilot"]["gold_present"]["component"] and row["pilot"]["fields_match"]["component"]

    dispositions = Counter(row["verifier"]["disposition"] for row in rows)
    return {
        "trigger_count": len(rows),
        "triggers_by_type": dict(sorted(Counter(row[trigger_key] for row in rows).items())),
        "gold_false_positives_triggered": sum(false_positive(row) for row in rows),
        "matched_true_positives_triggered": sum(matched_positive(row) for row in rows),
        "matched_true_positives_preserved_named_part": sum(
            matched_positive(row) and row["verifier"]["disposition"] == "preserve_named_part"
            and row["context_verified"]["fields_match"]["component"] for row in rows
        ),
        "accepted_clears": dispositions["clear"],
        "abstentions": dispositions["preserve_unclear"],
        "named_part_preserved": dispositions["preserve_named_part"],
        "schema_failures": dispositions["preserve_invalid_schema"],
        "evidence_failures": dispositions["preserve_invalid_evidence"],
        "verifier_prompt_tokens": sum(row["verifier"]["prompt_tokens"] for row in rows),
        "verifier_reply_tokens": sum(row["verifier"]["reply_tokens"] for row in rows),
        "verifier_finish_tokens": sum(row["verifier"]["finish_token_id"] is not None for row in rows),
    }


def measurements(rows):
    v1 = [row for row in rows if row["v1_trigger"] is not None]
    context = [row for row in rows if row["context_trigger"] is not None]
    added = [row for row in context if row["v1_trigger"] is None]
    return {
        **verifier.measurements([{**row, "trigger": row["context_trigger"]} for row in rows]),
        "routes": {
            "v1": route_measurements(v1, "v1_trigger"),
            "context": route_measurements(context, "context_trigger"),
            "context_added": route_measurements(added, "context_trigger"),
        },
    }


def cohort_summary(rows):
    scores = {name: [row[name] for row in rows] for name in CONDITIONS}
    return {
        **{name: summarize(group) for name, group in scores.items()},
        "pairs_vs_pilot": {name: component_pair(scores["pilot"], scores[name]) for name in CONDITIONS[1:]},
        "pairs_vs_v1": {name: component_pair(scores["v1_verified"], scores[name]) for name in CONDITIONS[2:]},
        "measurements": measurements(rows),
    }


def advancement_checks(cohorts):
    fresh = cohorts["fresh"]
    pair = fresh["pairs_vs_pilot"]["context_verified"]
    routes = fresh["measurements"]["routes"]
    return {
        "fresh_false_positive_trigger_coverage_increases": (
            routes["context"]["gold_false_positives_triggered"] > routes["v1"]["gold_false_positives_triggered"]
        ),
        "fresh_component_false_positives_decrease": pair["replacement_false_positives"] < pair["pilot_false_positives"],
        "fresh_component_positive_regressions_zero": pair["positive_regressions"] == 0,
        "archived_component_positive_regressions_zero": all(
            cohorts[key]["pairs_vs_pilot"]["context_verified"]["positive_regressions"] == 0 for key in ARCHIVED
        ),
        "fresh_source_grounded_rows_preserved": fresh["context_verified"]["source_grounded"] >= fresh["pilot"]["source_grounded"],
        "fresh_verifier_affirmatively_preserves_triggered_correct_positive": (
            routes["context"]["matched_true_positives_preserved_named_part"] > 0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "pilot", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    manifest_path = DAY / "data_manifest.json"
    model_protocol_path = MODEL_PROJECT / "protocol.json"
    contract_path = PROJECT / "contract.json"
    experiment_path = PROJECT / "component_context_protocol.json"
    router_path = PROJECT / "component_context_router.py"
    verifier_protocol_path = PROJECT / "component_verifier_protocol.json"
    prior_path = verifier.VERIFIER / "verifier-summary.json"
    archive = verifier.VERIFIER / "paired-scores.jsonl"
    protocol = json.loads(model_protocol_path.read_bytes())
    experiment = json.loads(experiment_path.read_bytes())
    v1 = json.loads(verifier_protocol_path.read_bytes())
    prior = json.loads(prior_path.read_bytes())
    baseline = json.loads((DAY / "baseline_summary.json").read_bytes())
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source), "data_manifest_sha256": sha256(manifest_path),
        "contract_sha256": sha256(contract_path), "base_protocol_sha256": sha256(model_protocol_path),
    }
    if (
        any(prior.get(key) != value for key, value in expected.items())
        or prior["pilot_decoding"] != baseline["decoding"] or prior["quantization"] != protocol["quantization"]
        or prior["verifier_decoding"] != prior["pilot_decoding"]
        or prior["experiment_sha256"] != sha256(verifier_protocol_path)
        or prior["runner_sha256"] != sha256(Path(verifier.__file__))
    ):
        raise ValueError("Inputs differ from the archived pilot or V1 verifier")
    training_labels = PILOT / "training_labels.json"
    pilot, pilot_digest = adapter_receipt(args.pilot, training_labels, expected)
    if pilot["adapter_sha256"] != prior["pilot_adapter_sha256"]:
        raise ValueError("Pilot weights differ from the archived control")
    labels = {
        "replay": DAY / "development_labels.json", "prior_fresh": ABLATION / "fresh_dev_labels.json",
        "hard": HARD / "hard_dev_labels.json", "holdback": PAIRED / "holdback_dev_labels.json",
        "verifier_fresh": verifier.VERIFIER / "fresh_labels.json", "fresh": CONTEXT / "fresh_labels.json",
    }
    label_hashes = {key: sha256(path) for key, path in labels.items()}
    if {key: label_hashes[key] for key in ARCHIVED} != {
        archived_name(key): digest for key, digest in prior["cohort_labels_sha256"].items()
    }:
        raise ValueError("Archived development label hashes differ")
    cohorts = {key: read_development_examples(args.source, manifest_path, path) for key, path in labels.items()}
    validate_cohorts(cohorts)
    archive_digest = sha256(archive)
    if archive_digest != prior["paired_scores_sha256"]:
        raise ValueError("Archived prediction hash differs")
    archived_rows = read_jsonl(archive)

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    decoding = prior["pilot_decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Expected the archived greedy decoder")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"], cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the archived baseline")
    prompt = json.loads(contract_path.read_bytes())["system_prompt"]
    batches = {key: list(encode_examples(tokenizer, examples, prompt)) for key, examples in cohorts.items()}
    if any(len(row[2]) + decoding["max_new_tokens"] > 512 for batch in batches.values() for row in batch):
        raise ValueError("Pilot input exceeds the original 512-token budget")

    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(
        base, args.pilot / "adapter", adapter_name="pilot", local_files_only=True, is_trainable=False,
    )
    model.eval().requires_grad_(False)
    if model.get_model_status().active_adapters != ["pilot"]:
        raise RuntimeError("Wrong PEFT adapter active")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        pilot_outputs = {key: list(generate_replies(model, tokenizer, batch, config, decoding))
                         for key, batch in batches.items()}
    torch.cuda.synchronize()
    pilot_seconds = round(time.perf_counter() - started, 3)
    pilot_scores = {key: [score_output(output, example) for output, example in zip(
        pilot_outputs[key], examples, strict=True,
    )] for key, examples in cohorts.items()}
    expected_rows = [(name, score) for name in ARCHIVED for score in pilot_scores[name]]
    if [(archived_name(row["cohort"]), row["pilot"]) for row in archived_rows] != expected_rows:
        raise RuntimeError("Pilot did not reproduce all archived row scores")

    rules = {**v1["trigger"], "fluid_terms": set(map(verifier.normalized_term, v1["trigger"]["fluid_terms"]))}
    triggers = {}
    verification_inputs = []
    for key, examples in cohorts.items():
        for row, output, example in zip(pilot_scores[key], pilot_outputs[key], examples, strict=True):
            if not row["schema_valid"]:
                continue
            candidate = parse_reply(output["raw_reply"])["component"]
            v1_trigger, context_trigger = component_routes(candidate, example[2], rules, experiment["context_rules"])
            if v1_trigger is not None and context_trigger != v1_trigger:
                raise RuntimeError("Expanded route must include every V1 trigger")
            if context_trigger is not None:
                triggers[row["sample_id"]] = (v1_trigger, context_trigger)
                verification_inputs.append(verifier.encode_verification(
                    tokenizer, v1["verifier_system_prompt"], example, candidate,
                ))
    verifier_seconds = 0.0
    verifier_outputs = {}
    if verification_inputs:
        if any(len(row[2]) + decoding["max_new_tokens"] > 512 for row in verification_inputs):
            raise ValueError("Verifier input exceeds the 512-token experiment budget")
        with torch.inference_mode(), model.disable_adapter():
            if model.get_model_status().enabled is not False:
                raise RuntimeError("Verifier requires the bare base model")
            torch.cuda.synchronize()
            started = time.perf_counter()
            verifier_outputs = {row["sample_id"]: row for row in generate_replies(
                model, tokenizer, verification_inputs, config, decoding,
            )}
            torch.cuda.synchronize()
            verifier_seconds = round(time.perf_counter() - started, 3)
    if verifier_outputs.keys() != triggers.keys():
        raise RuntimeError("Verifier outputs do not match the trigger union")

    compared = {
        key: [compare(row, output, example, verifier_outputs.get(example[0]), *triggers.get(example[0], (None, None)))
              for row, output, example in zip(pilot_scores[key], pilot_outputs[key], examples, strict=True)]
        for key, examples in cohorts.items()
    }
    metrics = {key: cohort_summary(rows) for key, rows in compared.items()}
    checks = advancement_checks(metrics)
    if checks.keys() != experiment["advancement_checks"].keys():
        raise ValueError("Evaluation checks differ from the frozen experiment")
    archived_comparisons = [row for key in ARCHIVED for row in compared[key]]
    archived_v1_trigger_exact = sum(
        previous["trigger"] == row["v1_trigger"] for previous, row in zip(archived_rows, archived_comparisons, strict=True)
    )
    archived_v1_exact = sum(
        previous["verified"] == row["v1_verified"] for previous, row in zip(archived_rows, archived_comparisons, strict=True)
    )

    args.output.mkdir(parents=True, exist_ok=False)
    scored_path = args.output / "paired-scores.jsonl"
    with scored_path.open("x", encoding="utf-8", newline="\n") as stream:
        for cohort, rows in compared.items():
            for row in rows:
                stream.write(json.dumps({
                    "cohort": cohort, "sample_id": row["pilot"]["sample_id"], **row,
                }, separators=(",", ":")) + "\n")
    report = {
        **expected,
        "experiment_sha256": sha256(experiment_path),
        "runner_sha256": sha256(Path(__file__)),
        "router_sha256": sha256(router_path),
        "verifier_protocol_sha256": sha256(verifier_protocol_path),
        "verifier_runner_sha256": sha256(Path(verifier.__file__)),
        "prior_comparison_sha256": sha256(prior_path),
        "archived_paired_scores_sha256": archive_digest,
        "cohort_labels_sha256": label_hashes,
        "pilot_training_labels_sha256": sha256(training_labels),
        "pilot_training_report_sha256": pilot_digest,
        "pilot_adapter_sha256": pilot["adapter_sha256"],
        "archived_pilot_exact_scores": len(expected_rows),
        "archived_v1_exact_triggers": archived_v1_trigger_exact,
        "archived_v1_exact_scores": archived_v1_exact,
        "quantization": protocol["quantization"],
        "pilot_decoding": decoding,
        "verifier_decoding": decoding,
        "gpu": torch.cuda.get_device_name(0),
        "paired_scores_sha256": sha256(scored_path),
        "generation_seconds": {"pilot": pilot_seconds, "verifier": verifier_seconds},
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "measurements": measurements([row for rows in compared.values() for row in rows]),
        "cohorts": metrics,
        "advancement_checks": checks,
        "advance_context_verified": all(checks.values()),
    }
    write_json(args.output / "router-summary.json", report)
    print(json.dumps({"measurements": report["measurements"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
