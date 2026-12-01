"""Evaluate a frozen adapter against the archived validation baseline."""

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import Submission, compare_paired, score_submissions, summarize
from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, generate_replies, prepare_inputs, sha256, write_json
from run_qlora_smoke import load_nf4_base, read_project_inputs

BASELINE_DIR = PROJECT / "results" / "2026-11-30"
PREDICTIONS_NAME = "candidate-dev.jsonl"
SUMMARY_NAME = "candidate-dev-summary.json"
JUDGMENT_FIELDS = ("format_valid", "predicted_intent", "task_correct", "format_error")


def check_provenance(label, record, expected):
    for field, value in expected.items():
        if record.get(field) != value:
            raise ValueError(f"{label} does not match the frozen {field}")


def score_rows(rows, inputs):
    coverage = [(row["sample_id"], row["expected_intent"], row["prompt_tokens"]) for row in rows]
    if coverage != [(sample_id, expected, len(prompt)) for sample_id, expected, prompt in inputs]:
        raise ValueError("Prediction IDs, reference labels, or prompt lengths differ from validation")
    return score_submissions(
        Submission(row["sample_id"], row["expected_intent"], row["raw_reply"]) for row in rows
    )


def read_baseline(directory, expected, inputs, template):
    summary_path = directory / "baseline-dev-summary.json"
    predictions_path = directory / "baseline-dev.jsonl"
    summary = json.loads(summary_path.read_bytes())
    check_provenance("Archived baseline", summary, {
        **expected,
        "split": "validation",
        "generation_mode": "greedy_search",
        "template": template,
        "judge_sha256": sha256(PROJECT / "judge.py"),
        "evaluate_sha256": sha256(PROJECT / "evaluate.py"),
        "baseline_runner_sha256": sha256(PROJECT / "run_baseline.py"),
        "predictions_sha256": sha256(predictions_path),
    })
    with predictions_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    scored = score_rows(rows, inputs)
    for row in rows:
        judgment = scored[row["sample_id"]].judgment
        if any(row[field] != getattr(judgment, field) for field in JUDGMENT_FIELDS):
            raise ValueError(f"Archived judgment does not replay for {row['sample_id']}")
    if summarize(scored) != summary["metrics"]:
        raise ValueError("Archived baseline metrics do not replay")
    return summary, scored


def runtime_details(torch):
    return {
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub")
        },
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def changed_rows(baseline, candidate):
    changes = []
    for sample_id, item in candidate.items():
        before = baseline[sample_id].judgment
        after = item.judgment
        if before != after:
            changes.append({
                "sample_id": sample_id,
                "expected_intent": item.submission.expected_intent,
                "baseline_intent": before.predicted_intent,
                "candidate_intent": after.predicted_intent,
                "baseline_format_error": before.format_error,
                "candidate_format_error": after.format_error,
                "baseline_correct": before.task_correct,
                "candidate_correct": after.task_correct,
            })
    return changes


def metric_deltas(baseline, candidate):
    deltas = {}
    for metric in (
        "task_accuracy", "format_valid_rate", "in_scope_macro_f1", "official_oos_recall",
        "same_domain_oos_pass_rate", "in_scope_false_reject_rate",
        "in_scope_false_reject_or_format_error_rate",
    ):
        before, after = baseline[metric], candidate[metric]
        if isinstance(before, dict):
            before, after = before["value"], after["value"]
        deltas[metric] = None if before is None or after is None else (after - before) * 100
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache-dir", "adapter", "train-summary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    args = parser.parse_args()
    destinations = [args.output / filename for filename in (PREDICTIONS_NAME, SUMMARY_NAME)]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Candidate validation artifacts already exist in the output directory")

    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    expected = {
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "manifest_sha256": sha256(PROJECT / "data_manifest.json"),
        "protocol_sha256": sha256(PROJECT / "protocol.json"),
    }
    train_summary = json.loads(args.train_summary.read_bytes())
    adapter_hashes = {name: sha256(args.adapter / name) for name in ADAPTER_FILES}
    check_provenance("Candidate training summary", train_summary, {
        **expected, "adapter_sha256": adapter_hashes,
    })
    adapter_config = json.loads((args.adapter / "adapter_config.json").read_bytes())
    check_provenance("Candidate adapter", adapter_config, {
        "base_model_name_or_path": protocol["model_id"], "revision": protocol["model_revision"],
    })
    inputs, template = prepare_inputs(tokenizer, source, manifest["splits"], protocol)
    baseline_summary, baseline = read_baseline(args.baseline_dir, expected, inputs, template)
    decoding = protocol["decoding"]
    if template["validation_prompt"]["max_tokens"] + decoding["max_new_tokens"] > protocol["sequence_budget"]:
        raise ValueError("Validation prompt plus generation exceeds the frozen sequence budget")

    import torch
    from peft import PeftModel
    from transformers import GenerationConfig

    runtime = runtime_details(torch)
    check_provenance("Candidate inference runtime", runtime, baseline_summary["runtime"])
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    generation_mode = config.get_generation_mode().value
    if decoding["use_model_defaults"] or generation_mode != "greedy_search":
        raise ValueError("Evaluation requires the frozen greedy decoder")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    base = load_nf4_base(snapshot, protocol)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True, is_trainable=False).eval()
    status = model.get_model_status()
    if model.training or status.enabled is not True or status.merged_adapters:
        raise RuntimeError("Evaluation requires an enabled, unmerged adapter in eval mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Evaluation expected the base and adapter weights to be frozen")
    torch.cuda.synchronize()
    verify_and_load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with torch.inference_mode():
        rows = list(generate_replies(model, tokenizer, inputs, config, decoding))
    torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - started

    candidate = score_rows(rows, inputs)
    for row in rows:
        judgment = candidate[row["sample_id"]].judgment
        row.update({field: getattr(judgment, field) for field in JUDGMENT_FIELDS})
    metrics = summarize(candidate)
    baseline_metrics = baseline_summary["metrics"]
    paired = compare_paired(baseline, candidate)
    deltas = metric_deltas(baseline_metrics, metrics)
    per_intent_deltas = {
        intent: (values["f1"] - baseline_metrics["in_scope_per_intent"][intent]["f1"]) * 100
        for intent, values in metrics["in_scope_per_intent"].items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".candidate-dev-", dir=args.output) as staging:
        predictions = Path(staging) / PREDICTIONS_NAME
        summary = Path(staging) / SUMMARY_NAME
        predictions.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8", newline="\n",
        )
        write_json(summary, {
            **expected, "split": "validation", "generation_mode": generation_mode,
            "adapter_sha256": adapter_hashes, "train_summary_sha256": sha256(args.train_summary),
            "baseline_summary_sha256": sha256(args.baseline_dir / "baseline-dev-summary.json"),
            "baseline_predictions_sha256": baseline_summary["predictions_sha256"],
            "candidate_predictions_sha256": sha256(predictions),
            "judge_sha256": baseline_summary["judge_sha256"],
            "evaluate_sha256": baseline_summary["evaluate_sha256"],
            "baseline_runner_sha256": baseline_summary["baseline_runner_sha256"],
            "candidate_evaluator_sha256": sha256(Path(__file__).resolve()),
            "runtime": {**runtime, "peft": importlib.metadata.version("peft")},
            "verify_and_load_seconds": round(verify_and_load_seconds, 3),
            "validation_generation_seconds": round(generation_seconds, 3),
            "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "metrics": metrics, "baseline_metrics": baseline_metrics,
            "metric_deltas_pp": deltas, "per_intent_f1_deltas_pp": per_intent_deltas,
            "paired": paired, "changed_rows": changed_rows(baseline, candidate),
        })
        if any(path.exists() for path in destinations):
            raise FileExistsError("Candidate validation artifacts appeared while running")
        predictions.replace(destinations[0])
        summary.replace(destinations[1])
    print("candidate=" + json.dumps({"metric_deltas_pp": deltas, "paired_counts": {
        label: result["count"] for label, result in paired["main"].items()
    }}), flush=True)


if __name__ == "__main__":
    main()
