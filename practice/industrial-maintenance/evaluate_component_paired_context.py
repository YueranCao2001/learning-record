"""Compare frozen work-order adapters with two replay controls and a new D holdback."""

import argparse
import json
import time
from pathlib import Path

from evaluate_component_hard_boundary import HARD, read_jsonl
from evaluate_component_null import ABLATION, DAY, PILOT, adapter_receipt, component_pair, verify_fresh_text
from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)


PAIRED = DAY / "component-paired-context"
ARCHIVED_COHORTS = ("replay", "prior_fresh", "hard")
CONDITIONS = ("pilot", "hard", "paired")


def verify_paired_training(hard, paired, hard_labels, paired_labels):
    for key in ("config", "training_code_sha256"):
        if hard[key] != paired[key]:
            raise ValueError(f"Training recipe changed: {key}")

    def indexed(path, report):
        result = report["training"]
        if (result["trained_samples"], result["optimizer_steps"]) != (64, 8):
            raise ValueError("Expected 64 examples and 8 optimizer updates")
        rows = json.loads(path.read_bytes())["samples"]
        by_id = {row["sample_id"]: row for row in rows}
        if len(rows) != 64 or len(by_id) != 64:
            raise ValueError("Expected 64 unique training IDs")
        return by_id

    old, new = indexed(hard_labels, hard), indexed(paired_labels, paired)
    shared = old.keys() & new.keys()
    if any(old[key] != new[key] for key in shared):
        raise ValueError("Shared training labels must be identical")
    null_ids = {key for key, row in old.items() if row["fields"]["component"] is None}
    if len(null_ids) != 12 or not null_ids <= shared:
        raise ValueError("Expected all 12 hard-training null labels to be unchanged")
    replacements = len(new) - len(shared)
    if not 1 <= replacements <= 11 or any(
        new[key]["fields"]["component"] is None for key in new.keys() - old.keys()
    ):
        raise ValueError("Only component-positive rows may be replaced with other positives")
    return replacements


def validate_cohorts(cohorts):
    if tuple(len(cohorts[name]) for name in ARCHIVED_COHORTS) != (56, 40, 32):
        raise ValueError("Expected 56 replay, 40 prior-fresh, and 32 hard development rows")
    holdback = cohorts["holdback"]
    previous = [row for name in ARCHIVED_COHORTS for row in cohorts[name]]
    ids = [row[0] for row in previous + holdback]
    if len(ids) != len(set(ids)):
        raise ValueError("Development cohort IDs must be disjoint")
    positives = sum(row[3]["component"] is not None for row in holdback)
    if len(holdback) != 24 or positives != 12:
        raise ValueError("Expected 12 positive and 12 null records in the holdback")
    verify_fresh_text(previous, holdback)


def read_archived_scores(archive, cohorts, expected_hash):
    if sha256(archive) != expected_hash:
        raise ValueError("Prior hard scores differ from the archived receipt")
    rows = read_jsonl(archive)
    expected = [(cohort, row) for cohort in ARCHIVED_COHORTS for row in cohorts[cohort]]
    scores = {key: {cohort: [] for cohort in ARCHIVED_COHORTS} for key in ("pilot", "hard")}
    for row, (cohort, (sample_id, asset, _, labels, panel)) in zip(rows, expected, strict=True):
        if (row["cohort"], row["sample_id"]) != (cohort, sample_id):
            raise ValueError("Archived sample order differs from frozen labels")
        for condition, archive_key in (("pilot", "pilot"), ("hard", "candidate")):
            scored = row[archive_key]
            gold = {field: value is not None for field, value in labels.items()}
            if (scored["sample_id"], scored["asset"], scored["panel"], scored["gold_present"]) != (
                sample_id, asset, panel, gold,
            ):
                raise ValueError("Archived score disagrees with the frozen label")
            scores[condition][cohort].append(scored)
    return scores


def advancement_checks(cohorts):
    hard_pair = cohorts["hard"]["pairs_vs_pilot"]
    holdback = cohorts["holdback"]
    holdback_pair = holdback["pairs_vs_pilot"]

    def hits_preserved(cohort):
        metrics = cohorts[cohort]
        return (
            metrics["paired"]["fields"]["component"]["true_positive"]
            >= metrics["pilot"]["fields"]["component"]["true_positive"]
        )

    return {
        "prior_hard_component_false_positives_decrease": (
            hard_pair["replacement_false_positives"] < hard_pair["pilot_false_positives"]
        ),
        "prior_hard_positive_component_hits_preserved": hits_preserved("hard"),
        "prior_fresh_positive_component_hits_preserved": hits_preserved("prior_fresh"),
        "holdback_component_nulls_preserved": (
            holdback_pair["replacement_false_positives"] <= holdback_pair["pilot_false_positives"]
            and holdback_pair["replacement_valid_nulls"] >= holdback_pair["pilot_valid_nulls"]
        ),
        "holdback_positive_component_hits_preserved": hits_preserved("holdback"),
        "holdback_source_grounded_rows_preserved": holdback["paired"]["source_grounded"] >= holdback["pilot"]["source_grounded"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "pilot", "hard", "paired", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")

    manifest_path = DAY / "data_manifest.json"
    model_protocol_path = MODEL_PROJECT / "protocol.json"
    experiment_path = PROJECT / "paired_context_protocol.json"
    contract_path = PROJECT / "contract.json"
    hard_comparison_path = HARD / "hard-summary.json"
    archive = HARD / "paired-scores.jsonl"
    protocol = json.loads(model_protocol_path.read_bytes())
    experiment = json.loads(experiment_path.read_bytes())
    prior = json.loads(hard_comparison_path.read_bytes())
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source), "data_manifest_sha256": sha256(manifest_path),
        "contract_sha256": sha256(contract_path), "base_protocol_sha256": sha256(model_protocol_path),
    }
    baseline = json.loads((DAY / "baseline_summary.json").read_bytes())
    if (
        any(prior.get(key) != value for key, value in expected.items())
        or prior["decoding"] != baseline["decoding"]
        or prior["quantization"] != protocol["quantization"]
    ):
        raise ValueError("Inputs differ from the archived comparison")

    training_labels = {
        "pilot": PILOT / "training_labels.json",
        "hard": HARD / "hard_training_labels.json",
        "paired": PAIRED / "paired_training_labels.json",
    }
    directories = {"pilot": args.pilot, "hard": args.hard, "paired": args.paired}
    receipts = {
        key: adapter_receipt(directories[key], training_labels[key], expected) for key in CONDITIONS
    }
    if (
        receipts["pilot"][0]["adapter_sha256"] != prior["pilot_adapter_sha256"]
        or receipts["hard"][0]["adapter_sha256"] != prior["candidate_adapter_sha256"]
    ):
        raise ValueError("Pilot or hard weights differ from the archived controls")
    replacements = verify_paired_training(
        receipts["hard"][0], receipts["paired"][0], training_labels["hard"], training_labels["paired"],
    )

    labels = {
        "replay": DAY / "development_labels.json",
        "prior_fresh": ABLATION / "fresh_dev_labels.json",
        "hard": HARD / "hard_dev_labels.json",
        "holdback": PAIRED / "holdback_dev_labels.json",
    }
    label_hashes = {key: sha256(path) for key, path in labels.items()}
    if {key: label_hashes[key] for key in ARCHIVED_COHORTS} != prior["cohort_labels_sha256"]:
        raise ValueError("Archived development label hashes differ")
    cohorts = {key: read_development_examples(args.source, manifest_path, path)
               for key, path in labels.items()}
    validate_cohorts(cohorts)
    scores = read_archived_scores(archive, cohorts, prior["paired_scores_sha256"])

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer, GenerationConfig

    decoding = prior["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    batch_size = decoding["batch_size"]
    if batch_size != 8 or decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Expected the archived greedy decoder and eight-row replay batch")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"], cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the archived baseline")
    prompt = json.loads(contract_path.read_bytes())["system_prompt"]
    batches = {key: list(encode_examples(tokenizer, examples, prompt))
               for key, examples in cohorts.items()}
    if any(len(row[2]) + decoding["max_new_tokens"] > 512 for batch in batches.values() for row in batch):
        raise ValueError("An input exceeds the original 512-token budget")

    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(
        base, args.pilot / "adapter", adapter_name="pilot", local_files_only=True, is_trainable=False,
    )
    for condition in ("hard", "paired"):
        model.load_adapter(directories[condition] / "adapter", condition, local_files_only=True, is_trainable=False)
    model.eval()
    durations = {}
    rechecks = {}

    def evaluate(batch, examples):
        return [score_output(reply, row) for reply, row in zip(
            generate_replies(model, tokenizer, batch, config, decoding), examples, strict=True,
        )]

    for condition in CONDITIONS:
        model.set_adapter(condition)
        model.requires_grad_(False)
        if model.get_model_status().active_adapters != [condition]:
            raise RuntimeError("Wrong PEFT adapter active")
        started = time.perf_counter()
        with torch.inference_mode():
            if condition == "paired":
                scores[condition] = {key: evaluate(batch, cohorts[key]) for key, batch in batches.items()}
            else:
                replay = evaluate(batches["replay"][:batch_size], cohorts["replay"][:batch_size])
                if replay != scores[condition]["replay"][:batch_size]:
                    raise RuntimeError(f"Same-order pilot batch did not reproduce {condition} scores")
                rechecks[condition] = len(replay)
                scores[condition]["holdback"] = evaluate(batches["holdback"], cohorts["holdback"])
        torch.cuda.synchronize()
        durations[condition] = round(time.perf_counter() - started, 3)
        print(f"completed {condition}", flush=True)

    metrics = {
        cohort: {
            **{key: summarize(scores[key][cohort]) for key in CONDITIONS},
            "pairs_vs_pilot": component_pair(scores["pilot"][cohort], scores["paired"][cohort]),
            "pairs_vs_hard": component_pair(scores["hard"][cohort], scores["paired"][cohort]),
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
            for rows in zip(*(scores[key][cohort] for key in CONDITIONS), strict=True):
                stream.write(json.dumps({
                    "cohort": cohort, "sample_id": rows[0]["sample_id"],
                    **dict(zip(CONDITIONS, rows, strict=True)),
                }, separators=(",", ":")) + "\n")
    receipt_labels = {key: sha256(path) for key, path in training_labels.items()}
    report = {
        **expected,
        "experiment_sha256": sha256(experiment_path),
        "runner_sha256": sha256(Path(__file__)),
        "hard_comparison_sha256": sha256(hard_comparison_path),
        "archived_paired_scores_sha256": prior["paired_scores_sha256"],
        "cohort_labels_sha256": label_hashes,
        "training_labels_sha256": receipt_labels,
        "training_report_sha256": {key: receipt[1] for key, receipt in receipts.items()},
        "adapter_sha256": {key: receipt[0]["adapter_sha256"] for key, receipt in receipts.items()},
        "positive_label_replacements": replacements,
        "control_recheck_exact_scores": rechecks,
        "archived_score_rows_per_control": sum(len(cohorts[key]) for key in ARCHIVED_COHORTS),
        "inference_rows": {
            "pilot": batch_size + len(cohorts["holdback"]),
            "hard": batch_size + len(cohorts["holdback"]),
            "paired": sum(len(rows) for rows in cohorts.values()),
        },
        "quantization": protocol["quantization"],
        "decoding": decoding,
        "gpu": torch.cuda.get_device_name(0),
        "paired_scores_sha256": sha256(scored_path),
        "generation_seconds": durations,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
        "cohorts": metrics,
        "advancement_checks": checks,
        "advance_paired": all(checks.values()),
    }
    write_json(args.output / "paired-context-summary.json", report)
    print(json.dumps({"holdback_pairing": metrics["holdback"]["pairs_vs_pilot"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
