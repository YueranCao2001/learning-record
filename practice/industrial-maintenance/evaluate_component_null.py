"""Evaluate the component-null repair beside two controls on the frozen D cohorts."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

from prepare_data import normalize, trigrams
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)


DAY = PROJECT / "results" / "2026-12-02"
PILOT = DAY / "component-pilot"
ABLATION = DAY / "component-null-ablation"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def adapter_receipt(directory, labels_path, expected):
    report_path = directory / "train_summary.json"
    report = json.loads(report_path.read_bytes())
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Training report has different frozen inputs")
    if report["training_labels_sha256"] != sha256(labels_path):
        raise ValueError("Training labels do not match the adapter receipt")
    files = {name: sha256(directory / "adapter" / name) for name in ADAPTER_FILES}
    if files != report["adapter_sha256"]:
        raise ValueError("Adapter files do not match the training receipt")
    declared = json.loads((directory / "adapter" / "adapter_config.json").read_bytes())
    if (declared["base_model_name_or_path"], declared["revision"]) != (
        expected["model_id"], expected["model_revision"],
    ):
        raise ValueError("Adapter is configured for another base checkpoint")
    return report, sha256(report_path)


def verify_training_comparison(old, new, old_labels, new_labels):
    for key in ("config", "training_code_sha256"):
        if old[key] != new[key]:
            raise ValueError(f"Training recipe changed: {key}")
    for report in (old, new):
        result = report["training"]
        if (result["trained_samples"], result["optimizer_steps"]) != (64, 8):
            raise ValueError("Expected 64 labeled examples and 8 updates")
    a = {row["sample_id"]: row for row in json.loads(old_labels.read_bytes())["samples"]}
    b = {row["sample_id"]: row for row in json.loads(new_labels.read_bytes())["samples"]}
    if len(a) != 64 or len(b) != 64:
        raise ValueError("Training IDs have duplicates")
    common = a.keys() & b.keys()
    if len(common) != 48 or any(a[key] != b[key] for key in common):
        raise ValueError("The 48 shared training rows must have identical labels")
    if any(a[key]["fields"]["component"] is None for key in a.keys() - b.keys()) or any(
        b[key]["fields"]["component"] is not None for key in b.keys() - a.keys()
    ):
        raise ValueError("Only 16 component-positive examples may be replaced by nulls")


def component_pair(old, new):
    pairs = list(zip(old, new, strict=True))
    if any(a["sample_id"] != b["sample_id"] or a["gold_present"] != b["gold_present"] for a, b in pairs):
        raise ValueError("Prediction pairs do not share IDs and references")
    positives = [(a, b) for a, b in pairs if a["gold_present"]["component"]]
    negatives = [(a, b) for a, b in pairs if not a["gold_present"]["component"]]
    hit = "fields_match"
    present = "prediction_present"
    return {
        "positive_rows": len(positives),
        "null_rows": len(negatives),
        "positive_repairs": sum(not a[hit]["component"] and b[hit]["component"] for a, b in positives),
        "positive_regressions": sum(a[hit]["component"] and not b[hit]["component"] for a, b in positives),
        "false_positive_repairs": sum(a[present]["component"] and not b[present]["component"] for a, b in negatives),
        "new_false_positives": sum(not a[present]["component"] and b[present]["component"] for a, b in negatives),
        "pilot_false_positives": sum(a[present]["component"] for a, _ in negatives),
        "replacement_false_positives": sum(b[present]["component"] for _, b in negatives),
        "pilot_valid_nulls": sum(a["schema_valid"] and a[hit]["component"] for a, _ in negatives),
        "replacement_valid_nulls": sum(b["schema_valid"] and b[hit]["component"] for _, b in negatives),
    }


def verify_fresh_text(replay, fresh):
    def fingerprints(rows):
        for _, _, text, _, _ in rows:
            normalized = normalize(text)
            yield tuple(sorted(normalized.split())), trigrams(normalized)

    known = list(fingerprints(replay))
    for tokens, grams in fingerprints(fresh):
        for prior_tokens, prior_grams in known:
            union = grams | prior_grams
            if tokens == prior_tokens or (union and 4 * len(grams & prior_grams) >= 3 * len(union)):
                raise ValueError("Fresh text overlaps the archived development cohort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "pilot", "replacement", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    manifest_path = DAY / "data_manifest.json"
    model_protocol_path = MODEL_PROJECT / "protocol.json"
    experiment_path = PROJECT / "null_ablation_protocol.json"
    contract_path = PROJECT / "contract.json"
    prior_report = json.loads((DAY / "baseline_summary.json").read_bytes())
    protocol = json.loads(model_protocol_path.read_bytes())
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source), "data_manifest_sha256": sha256(manifest_path),
        "contract_sha256": sha256(contract_path), "base_protocol_sha256": sha256(model_protocol_path),
    }
    if any(prior_report.get(key) != value for key, value in expected.items()):
        raise ValueError("Inputs differ from the archived control")
    pilot_labels = PILOT / "training_labels.json"
    replacement_labels = ABLATION / "replacement_training_labels.json"
    pilot, pilot_digest = adapter_receipt(args.pilot, pilot_labels, expected)
    archived_pilot = json.loads((PILOT / "train_summary.json").read_bytes())
    if pilot["adapter_sha256"] != archived_pilot["adapter_sha256"]:
        raise ValueError("The pilot weights must match the archived control")
    replacement, replacement_digest = adapter_receipt(args.replacement, replacement_labels, expected)
    verify_training_comparison(pilot, replacement, pilot_labels, replacement_labels)
    replay_labels = DAY / "development_labels.json"
    fresh_labels = ABLATION / "fresh_dev_labels.json"
    cohorts = {name: read_development_examples(args.source, manifest_path, labels)
               for name, labels in (("replay", replay_labels), ("fresh", fresh_labels))}
    replay_ids = {row[0] for row in cohorts["replay"]}
    fresh_ids = {row[0] for row in cohorts["fresh"]}
    if replay_ids & fresh_ids or not fresh_ids:
        raise ValueError("Fresh samples overlap the replay")
    verify_fresh_text(cohorts["replay"], cohorts["fresh"])
    positives = sum(answers["component"] is not None for _, _, _, answers, _ in cohorts["fresh"])
    if 2 * positives != len(fresh_ids):
        raise ValueError("Fresh development cohort must be balanced by component presence")
    decoding = prior_report["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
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
        raise ValueError("Cached tokenizer padding differs from the archived protocol")
    prompt = json.loads(contract_path.read_bytes())["system_prompt"]
    batches = {name: list(encode_examples(tokenizer, examples, prompt))
               for name, examples in cohorts.items()}
    if any(len(row[2]) + decoding["max_new_tokens"] > 512 for group in batches.values() for row in group):
        raise ValueError("An input exceeds the original 512-token budget")

    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(
        base, args.pilot / "adapter", adapter_name="pilot", local_files_only=True, is_trainable=False,
    )
    model.load_adapter(args.replacement / "adapter", "replacement", local_files_only=True, is_trainable=False)
    model.eval().requires_grad_(False)
    conditions = {}
    durations = {}
    for name in ("base", "pilot", "replacement"):
        if name != "base":
            model.set_adapter(name)
            model.requires_grad_(False)
            if model.get_model_status().active_adapters != [name]:
                raise RuntimeError("Wrong PEFT adapter active")
        started = time.perf_counter()
        adapter_context = model.disable_adapter() if name == "base" else nullcontext()
        with torch.inference_mode(), adapter_context:
            outputs = {cohort: list(generate_replies(model, tokenizer, rows, config, decoding))
                       for cohort, rows in batches.items()}
        torch.cuda.synchronize()
        durations[name] = round(time.perf_counter() - started, 3)
        conditions[name] = {
            cohort: [score_output(reply, example) for reply, example in zip(rows, cohorts[cohort], strict=True)]
            for cohort, rows in outputs.items()
        }
        print(f"completed {name}", flush=True)

    for name, path in (("base", DAY / "development_scores.jsonl"),
                       ("pilot", PILOT / "adapter-original-scores.jsonl")):
        archived = [json.loads(line) for line in path.read_bytes().splitlines()]
        if archived != conditions[name]["replay"]:
            raise RuntimeError(f"Replayed {name} differs from archived scores")
    fresh_pilot = summarize(conditions["pilot"]["fresh"])
    fresh_replacement = summarize(conditions["replacement"]["fresh"])
    fresh_pairs = component_pair(conditions["pilot"]["fresh"], conditions["replacement"]["fresh"])
    checks = {
        "improve_component_null_false_positives": (
            fresh_pairs["replacement_false_positives"] < fresh_pairs["pilot_false_positives"]
        ),
        "increase_schema_valid_component_nulls": (
            fresh_pairs["replacement_valid_nulls"] > fresh_pairs["pilot_valid_nulls"]
        ),
        "preserve_component_positive_matches": (
            fresh_replacement["fields"]["component"]["true_positive"] >= fresh_pilot["fields"]["component"]["true_positive"]
        ),
        "preserve_source_grounded_rows": fresh_replacement["source_grounded"] >= fresh_pilot["source_grounded"],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    scored = args.output / "paired-scores.jsonl"
    with scored.open("x", encoding="utf-8", newline="\n") as stream:
        for cohort in cohorts:
            for base_row, pilot_row, replacement_row in zip(
                *(conditions[name][cohort] for name in ("base", "pilot", "replacement")), strict=True,
            ):
                stream.write(json.dumps({"cohort": cohort, "sample_id": base_row["sample_id"],
                    "base": base_row, "pilot": pilot_row, "replacement": replacement_row},
                    separators=(",", ":")) + "\n")
    report = {
        **expected,
        "experiment_sha256": sha256(experiment_path), "runner_sha256": sha256(Path(__file__)),
        "quantization": protocol["quantization"], "decoding": decoding, "gpu": torch.cuda.get_device_name(0),
        "replay_labels_sha256": sha256(replay_labels), "fresh_labels_sha256": sha256(fresh_labels),
        "pilot_report_sha256": pilot_digest, "replacement_report_sha256": replacement_digest,
        "pilot_adapter_sha256": pilot["adapter_sha256"], "replacement_adapter_sha256": replacement["adapter_sha256"],
        "replay_controls_exact_scores": {"base": len(replay_ids), "pilot": len(replay_ids)},
        "paired_scores_sha256": sha256(scored), "generation_seconds": durations,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "cohorts": {
            cohort: {
                **{name: summarize(group[cohort]) for name, group in conditions.items()},
                "pairs": component_pair(conditions["pilot"][cohort], conditions["replacement"][cohort]),
            } for cohort in cohorts
        },
        "fresh_development_checks": checks, "advance_replacement": all(checks.values()),
    }
    write_json(args.output / "ablation-summary.json", report)
    print(json.dumps({"fresh_pairing": fresh_pairs, "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
