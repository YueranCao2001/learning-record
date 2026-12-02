"""Compare two frozen work-order adapters on archived and hard D cohorts."""

import argparse
import json
import time
from pathlib import Path

from evaluate_component_null import ABLATION, DAY, PILOT, adapter_receipt, component_pair, verify_fresh_text
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)


HARD = DAY / "component-hard-boundary"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verify_hard_training(pilot, candidate, pilot_labels, candidate_labels):
    for key in ("config", "training_code_sha256"):
        if pilot[key] != candidate[key]:
            raise ValueError(f"Training recipe changed: {key}")
    for report in (pilot, candidate):
        result = report["training"]
        if (result["trained_samples"], result["optimizer_steps"]) != (64, 8):
            raise ValueError("Expected 64 examples and 8 optimizer updates")

    def indexed(path):
        rows = json.loads(path.read_bytes())["samples"]
        by_id = {row["sample_id"]: row for row in rows}
        if len(rows) != 64 or len(by_id) != 64:
            raise ValueError("Expected 64 unique training IDs")
        return by_id

    old, new = indexed(pilot_labels), indexed(candidate_labels)
    shared = old.keys() & new.keys()
    if any(old[key] != new[key] for key in shared):
        raise ValueError("Shared training labels must be identical")
    positive_ids = {key for key, row in old.items() if row["fields"]["component"] is not None}
    if len(positive_ids) != 52 or not positive_ids <= shared:
        raise ValueError("Expected all 52 positive labels to be unchanged")
    replacements = len(new) - len(shared)
    if not 1 <= replacements <= 12 or any(
        new[key]["fields"]["component"] is not None for key in new.keys() - old.keys()
    ):
        raise ValueError("Only component-null rows may be replaced with other null rows")
    return replacements


def validate_cohorts(cohorts):
    if tuple(len(cohorts[name]) for name in ("replay", "prior_fresh")) != (56, 40):
        raise ValueError("Expected 56 replay and 40 prior-fresh rows")
    hard = cohorts["hard"]
    previous = cohorts["replay"] + cohorts["prior_fresh"]
    ids = [sample[0] for sample in previous + hard]
    if len(ids) != len(set(ids)):
        raise ValueError("Development cohort IDs must be disjoint")
    positives = sum(sample[3]["component"] is not None for sample in hard)
    if not 32 <= len(hard) <= 40 or 2 * positives != len(hard):
        raise ValueError("Expected a balanced 32–40-row hard development panel")
    verify_fresh_text(previous, hard)


def advancement_checks(cohorts):
    hard = cohorts["hard"]
    pair = hard["pairs"]

    def hits(cohort, group):
        return cohorts[cohort][group]["fields"]["component"]["true_positive"]

    return {
        "hard_component_false_positives_decrease": pair["replacement_false_positives"] < pair["pilot_false_positives"],
        "hard_schema_valid_nulls_increase": pair["replacement_valid_nulls"] > pair["pilot_valid_nulls"],
        "hard_positive_component_hits_preserved": hits("hard", "candidate") >= hits("hard", "pilot"),
        "hard_source_grounded_rows_preserved": hard["candidate"]["source_grounded"] >= hard["pilot"]["source_grounded"],
        "prior_fresh_positive_component_hits_preserved": hits("prior_fresh", "candidate") >= hits("prior_fresh", "pilot"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "pilot", "candidate", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    manifest_path = DAY / "data_manifest.json"
    model_protocol_path = MODEL_PROJECT / "protocol.json"
    experiment_path = PROJECT / "hard_boundary_protocol.json"
    contract_path = PROJECT / "contract.json"
    baseline = json.loads((DAY / "baseline_summary.json").read_bytes())
    protocol = json.loads(model_protocol_path.read_bytes())
    experiment = json.loads(experiment_path.read_bytes())
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source), "data_manifest_sha256": sha256(manifest_path),
        "contract_sha256": sha256(contract_path), "base_protocol_sha256": sha256(model_protocol_path),
    }
    if any(baseline.get(key) != value for key, value in expected.items()):
        raise ValueError("Inputs differ from the archived baseline")
    pilot_labels = PILOT / "training_labels.json"
    candidate_labels = HARD / "hard_training_labels.json"
    pilot, pilot_digest = adapter_receipt(args.pilot, pilot_labels, expected)
    archived_pilot = json.loads((PILOT / "train_summary.json").read_bytes())
    if pilot["adapter_sha256"] != archived_pilot["adapter_sha256"]:
        raise ValueError("Pilot weights differ from the archived control")
    candidate, candidate_digest = adapter_receipt(args.candidate, candidate_labels, expected)
    replacements = verify_hard_training(pilot, candidate, pilot_labels, candidate_labels)

    labels = {
        "replay": DAY / "development_labels.json",
        "prior_fresh": ABLATION / "fresh_dev_labels.json",
        "hard": HARD / "hard_dev_labels.json",
    }
    cohorts = {key: read_development_examples(args.source, manifest_path, path)
               for key, path in labels.items()}
    validate_cohorts(cohorts)
    old_control_path = PILOT / "adapter-original-scores.jsonl"
    prior_fresh_control_path = ABLATION / "paired-scores.jsonl"
    prior_report = json.loads((ABLATION / "ablation-summary.json").read_bytes())
    if sha256(prior_fresh_control_path) != prior_report["paired_scores_sha256"]:
        raise ValueError("Prior-fresh archive differs from its receipt")
    controls = {
        "replay": read_jsonl(old_control_path),
        "prior_fresh": [row["pilot"] for row in read_jsonl(prior_fresh_control_path) if row["cohort"] == "fresh"],
    }

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    decoding = baseline["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Expected the archived greedy decoder")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the archived baseline")
    prompt = json.loads(contract_path.read_bytes())["system_prompt"]
    batches = {name: list(encode_examples(tokenizer, examples, prompt))
               for name, examples in cohorts.items()}
    if any(len(row[2]) + decoding["max_new_tokens"] > 512 for batch in batches.values() for row in batch):
        raise ValueError("An input exceeds the original 512-token budget")

    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(
        base, args.pilot / "adapter", adapter_name="pilot", local_files_only=True, is_trainable=False,
    )
    model.load_adapter(args.candidate / "adapter", "candidate", local_files_only=True, is_trainable=False)
    model.eval()
    scores = {}
    durations = {}
    for condition in ("pilot", "candidate"):
        model.set_adapter(condition)
        model.requires_grad_(False)
        if model.get_model_status().active_adapters != [condition]:
            raise RuntimeError("Wrong PEFT adapter active")
        started = time.perf_counter()
        with torch.inference_mode():
            scores[condition] = {
                cohort: [score_output(reply, row) for reply, row in zip(
                    generate_replies(model, tokenizer, batch, config, decoding), cohorts[cohort], strict=True,
                )]
                for cohort, batch in batches.items()
            }
        torch.cuda.synchronize()
        durations[condition] = round(time.perf_counter() - started, 3)
        if condition == "pilot":
            for cohort, archived in controls.items():
                if scores["pilot"][cohort] != archived:
                    raise RuntimeError(f"Replayed pilot differs from archived {cohort} scores")
        print(f"completed {condition}", flush=True)

    metrics = {
        cohort: {
            **{key: summarize(group[cohort]) for key, group in scores.items()},
            "pairs": component_pair(scores["pilot"][cohort], scores["candidate"][cohort]),
        }
        for cohort in cohorts
    }
    checks = advancement_checks(metrics)
    if checks.keys() != experiment["advancement_checks"].keys():
        raise ValueError("Evaluation checks differ from the frozen experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    scored_path = args.output / "paired-scores.jsonl"
    with scored_path.open("x", encoding="utf-8", newline="\n") as stream:
        for cohort in cohorts:
            for first, second in zip(scores["pilot"][cohort], scores["candidate"][cohort], strict=True):
                stream.write(json.dumps({
                    "cohort": cohort, "sample_id": first["sample_id"], "pilot": first, "candidate": second,
                }, separators=(",", ":")) + "\n")
    report = {
        **expected,
        "experiment_sha256": sha256(experiment_path),
        "runner_sha256": sha256(Path(__file__)),
        "quantization": protocol["quantization"],
        "decoding": decoding,
        "gpu": torch.cuda.get_device_name(0),
        "cohort_labels_sha256": {key: sha256(path) for key, path in labels.items()},
        "pilot_training_labels_sha256": sha256(pilot_labels),
        "candidate_training_labels_sha256": sha256(candidate_labels),
        "pilot_report_sha256": pilot_digest,
        "candidate_report_sha256": candidate_digest,
        "pilot_adapter_sha256": pilot["adapter_sha256"],
        "candidate_adapter_sha256": candidate["adapter_sha256"],
        "null_label_replacements": replacements,
        "pilot_controls_exact_scores": {key: len(rows) for key, rows in controls.items()},
        "pilot_control_archives_sha256": {
            "replay": sha256(old_control_path), "prior_fresh": sha256(prior_fresh_control_path),
        },
        "paired_scores_sha256": sha256(scored_path),
        "generation_seconds": durations,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "cohorts": metrics,
        "advancement_checks": checks,
        "advance_candidate": all(checks.values()),
    }
    write_json(args.output / "hard-summary.json", report)
    print(json.dumps({"hard_pairing": metrics["hard"]["pairs"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
