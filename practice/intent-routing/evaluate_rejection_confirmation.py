"""Evaluate a development-selected adapter on the disjoint rejection confirmation cohort."""

import argparse
import json
import time
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from build_manifest import SAME_DOMAIN_INTENTS
from evaluate_candidate import BASELINE_DIR, check_provenance, runtime_details
from evaluate_fixed_test import encode, verify_validation_batch
from fixed_eval_metrics import build_fixed_report
from judge import IN_SCOPE_INTENTS, OUT_OF_SCOPE
from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, generate_replies, load_samples, sha256, write_json
from run_qlora_smoke import load_nf4_base, read_project_inputs

SPLITS = ("test", "same_domain_oos")


def confirmation_samples(manifest, source, split):
    group = manifest["splits"][split]
    if len(group["samples"]) != group["count"]:
        raise ValueError(f"Confirmation count differs for {split}")
    for row in group["samples"]:
        sample_id = row["sample_id"]
        origin, index = sample_id.rsplit(":", 1)
        if not index.isdecimal():
            raise ValueError(f"Invalid confirmation row ID: {sample_id}")
        query, source_intent = source[origin][int(index)]
        if split == "same_domain_oos" and origin == "test" and source_intent in SAME_DOMAIN_INTENTS:
            reference = OUT_OF_SCOPE
        elif split == "test" and origin == "oos_test" and source_intent == "oos":
            reference = OUT_OF_SCOPE
        elif split == "test" and origin == "train" and source_intent in IN_SCOPE_INTENTS:
            reference = source_intent
        else:
            raise ValueError(f"Unexpected confirmation origin or intent: {sample_id}")
        if (reference, source_intent) != (row["expected_intent"], row["source_intent"]):
            raise ValueError(f"Confirmation reference differs from source: {sample_id}")
        yield sample_id, query, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache-dir", "adapter", "training-summary", "candidate-dev", "manifest", "selection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    filenames = ("confirmation-paired.jsonl", "confirmation-summary.json")
    destinations = [args.output / name for name in filenames]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Confirmation results already exist")

    import torch
    from peft import PeftModel
    from transformers import GenerationConfig

    protocol, original, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    original_sha = sha256(PROJECT / "data_manifest.json")
    confirmation = json.loads(args.manifest.read_bytes())
    if (
        confirmation["source"]["sha256"] != sha256(args.source)
        or confirmation["prior_manifest"]["sha256"] != original_sha
    ):
        raise ValueError("Confirmation manifest differs from the original source or prior manifest")
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "manifest_sha256": original_sha, "protocol_sha256": sha256(PROJECT / "protocol.json"),
    }
    hashes = {name: sha256(args.adapter / name) for name in ADAPTER_FILES}
    selected = json.loads(args.selection.read_bytes())
    check_provenance("Frozen selection", selected, {
        "method": "adapter_only", "adapter_sha256": hashes,
        "training_summary_sha256": sha256(args.training_summary),
        "confirmation_manifest_sha256": sha256(args.manifest),
    })
    check_provenance("Frozen training", json.loads(args.training_summary.read_bytes()), {
        **expected, "adapter_sha256": hashes,
    })
    candidate_summary_path = args.candidate_dev / "candidate-dev-summary.json"
    if selected["development_summary_sha256"] != sha256(candidate_summary_path):
        raise ValueError("Selected development evidence differs from the evaluator archive")
    candidate_summary = json.loads(candidate_summary_path.read_bytes())
    check_provenance("Candidate development", candidate_summary, {
        **expected, "adapter_sha256": hashes, "train_summary_sha256": sha256(args.training_summary),
    })
    base = json.loads((BASELINE_DIR / "baseline-dev-summary.json").read_bytes())
    check_provenance("Baseline", base, expected)
    scoring = {key: sha256(PROJECT / name) for key, name in (
        ("judge_sha256", "judge.py"), ("evaluate_sha256", "evaluate.py"),
        ("baseline_runner_sha256", "run_baseline.py"),
    )}
    check_provenance("Baseline scorer", base, scoring)
    check_provenance("Candidate scorer", candidate_summary, scoring)
    runtime = runtime_details(torch)
    check_provenance("Inference runtime", runtime, base["runtime"])
    decoding = protocol["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Confirmation requires the frozen greedy decoder")
    width = decoding["batch_size"]
    archived = {}
    for condition, path, digest in (
        ("baseline", BASELINE_DIR / "baseline-dev.jsonl", base["predictions_sha256"]),
        ("candidate", args.candidate_dev / "candidate-dev.jsonl", candidate_summary["candidate_predictions_sha256"]),
    ):
        if sha256(path) != digest:
            raise ValueError(f"Control predictions differ for {condition}")
        with path.open(encoding="utf-8") as file:
            archived[condition] = [json.loads(line) for line in islice(file, width)]
    control = encode(tokenizer, protocol, islice(load_samples(original["splits"], source, "validation"), width))
    torch.cuda.reset_peak_memory_stats()
    model = PeftModel.from_pretrained(
        load_nf4_base(snapshot, protocol), args.adapter, local_files_only=True, is_trainable=False,
    ).eval()
    if model.training or model.get_model_status().merged_adapters or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Confirmation requires an unmerged frozen inference adapter")
    with torch.inference_mode():
        with model.disable_adapter():
            if model.get_model_status().enabled is not False:
                raise RuntimeError("Unable to disable adapter for the baseline")
            verify_validation_batch(model, tokenizer, control, config, decoding, archived["baseline"])
        if model.get_model_status().enabled is not True:
            raise RuntimeError("Unable to restore candidate adapter")
        verify_validation_batch(model, tokenizer, control, config, decoding, archived["candidate"])
    print("both development control batches matched", flush=True)

    inputs = {split: encode(tokenizer, protocol, confirmation_samples(confirmation, source, split)) for split in SPLITS}
    split_by_id = {sample_id: split for split in SPLITS for sample_id, _, _ in inputs[split]}
    if len(split_by_id) != sum(map(len, inputs.values())):
        raise ValueError("Duplicate confirmation IDs")
    rows, seconds = {}, {}
    with torch.inference_mode():
        for label in ("baseline", "candidate"):
            enabled = label == "candidate"
            with nullcontext() if enabled else model.disable_adapter():
                if model.get_model_status().enabled is not enabled:
                    raise RuntimeError("Inconsistent adapter state")
                rows[label], seconds[label] = [], {}
                for split in SPLITS:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    print(f"{label} {split}: {len(inputs[split])} samples", flush=True)
                    rows[label].extend(generate_replies(model, tokenizer, inputs[split], config, decoding))
                    torch.cuda.synchronize()
                    seconds[label][split] = round(time.perf_counter() - started, 3)
    pairs, metrics = build_fixed_report(rows["baseline"], rows["candidate"], split_by_id)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".confirmation-", dir=args.output) as scratch:
        paired_path = Path(scratch) / filenames[0]
        summary_path = Path(scratch) / filenames[1]
        paired_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in pairs),
            encoding="utf-8", newline="\n",
        )
        write_json(summary_path, {
            **expected, **scoring, "confirmation_manifest_sha256": sha256(args.manifest),
            "selection_sha256": sha256(args.selection), "adapter_sha256": hashes,
            "paired_predictions_sha256": sha256(paired_path),
            "runner_sha256": sha256(Path(__file__).resolve()), "runtime": runtime,
            "validation_control_per_condition": len(control), "generation_seconds": seconds,
            "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            **metrics,
        })
        if any(path.exists() for path in destinations):
            raise FileExistsError("Confirmation results appeared during the run")
        paired_path.replace(destinations[0])
        summary_path.replace(destinations[1])
    print("confirmation=" + json.dumps({"gates": metrics["gates"], "passed": metrics["all_gates_passed"]}), flush=True)


if __name__ == "__main__":
    main()
