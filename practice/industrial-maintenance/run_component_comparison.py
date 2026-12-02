"""Compare the same work orders with the original and few-shot system prompts."""

import argparse
import json
import time
from pathlib import Path

from run_extraction_baseline import (
    MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base,
    read_development_examples, score_output, sha256, summarize, write_json,
)
from work_order_judge import validate_reply

ARCHIVE = PROJECT / "results" / "2026-12-02"
CONDITIONS = ("original", "few_shot")
PANELS = ("samples", "diagnostics")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def few_shot_prompt(system_prompt, path):
    examples = json.loads(path.read_bytes())["examples"]
    lines = [system_prompt, "Illustrative examples with invented device IDs:"]
    for example in examples:
        supplied = example["input"]
        reply = json.dumps(example["output"], ensure_ascii=False, separators=(",", ":"))
        validate_reply(reply, supplied["asset"], supplied["text"])
        lines.append(f'Input {json.dumps(supplied, ensure_ascii=False, separators=(",", ":"))} -> Output {reply}')
    return "\n".join(lines)


def paired_component_counts(original, few_shot):
    pairs = list(zip(original, few_shot, strict=True))
    if any(a["sample_id"] != b["sample_id"] or a["gold_present"] != b["gold_present"] for a, b in pairs):
        raise ValueError("Rows must match by sample and reference presence")
    positives = [(a, b) for a, b in pairs if a["gold_present"]["component"]]
    negatives = [(a, b) for a, b in pairs if not a["gold_present"]["component"]]
    return {
        "positive_rows": len(positives),
        "negative_rows": len(negatives),
        "positive_repairs": sum(not a["fields_match"]["component"] and b["fields_match"]["component"]
                                for a, b in positives),
        "positive_regressions": sum(a["fields_match"]["component"] and not b["fields_match"]["component"]
                                    for a, b in positives),
        "original_false_component": sum(a["prediction_present"]["component"] for a, _ in negatives),
        "few_shot_false_component": sum(b["prediction_present"]["component"] for _, b in negatives),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "cache-dir", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--training-summary", type=Path)
    parser.add_argument("--raw-replies", type=Path, help="Optional local-only folder")
    args = parser.parse_args()
    if bool(args.adapter) != bool(args.training_summary):
        parser.error("--adapter and --training-summary must be provided together")
    if args.output.exists() or (args.raw_replies and args.raw_replies.exists()):
        raise FileExistsError("Use fresh output directories")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    protocol_path = MODEL_PROJECT / "protocol.json"
    contract_path = PROJECT / "contract.json"
    demo_path = PROJECT / "component_examples.json"
    manifest_path = ARCHIVE / "data_manifest.json"
    labels_path = ARCHIVE / "development_labels.json"
    prior_path = ARCHIVE / "baseline_summary.json"
    prior_rows_path = ARCHIVE / "development_scores.jsonl"
    prior = json.loads(prior_path.read_bytes())
    protocol = json.loads(protocol_path.read_bytes())
    contract = json.loads(contract_path.read_bytes())
    frozen = {
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "source_sha256": sha256(args.source),
        "data_manifest_sha256": sha256(manifest_path),
        "labels_sha256": sha256(labels_path),
        "contract_sha256": sha256(contract_path),
        "base_protocol_sha256": sha256(protocol_path),
    }
    if any(prior[key] != value for key, value in frozen.items()):
        raise ValueError("Prior baseline and current comparison have different frozen inputs")
    if sha256(prior_rows_path) != prior["development_scores_sha256"]:
        raise ValueError("Archived baseline score digest differs")
    decoding = prior["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Comparison requires the archived greedy decoder")
    examples = read_development_examples(args.source, manifest_path, labels_path)
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the frozen model protocol")
    prefix = contract["system_prompt"]
    prompts = {"original": prefix, "few_shot": few_shot_prompt(prefix, demo_path)}
    torch.cuda.reset_peak_memory_stats()
    model = load_nf4_base(snapshot, protocol)
    adapter_hashes = None
    if args.adapter:
        from peft import PeftModel

        train = json.loads(args.training_summary.read_bytes())
        adapter_hashes = {name: sha256(args.adapter / name) for name in ADAPTER_FILES}
        if adapter_hashes != train["adapter_sha256"]:
            raise ValueError("Adapter files differ from the frozen training summary")
        declared = json.loads((args.adapter / "adapter_config.json").read_bytes())
        if (declared["base_model_name_or_path"], declared["revision"]) != (
            protocol["model_id"], protocol["model_revision"],
        ):
            raise ValueError("Adapter's base model differs from the frozen model")
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True, is_trainable=False)
    model.eval()
    raw = {}
    ranked = {}
    generation_seconds = {}
    for condition, prompt in prompts.items():
        inputs = list(encode_examples(tokenizer, examples, prompt))
        if max(len(row[2]) for row in inputs) + decoding["max_new_tokens"] > 640:
            raise ValueError(f"640-token context exceeded: {condition}")
        print(f"condition={condition} samples={len(inputs)}", flush=True)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            replies = list(generate_replies(model, tokenizer, inputs, config, decoding))
        torch.cuda.synchronize()
        generation_seconds[condition] = round(time.perf_counter() - started, 3)
        ranked[condition] = [score_output(reply, example)
                             for reply, example in zip(replies, examples, strict=True)]
        raw[condition] = replies

    archive_control = None
    if not args.adapter:
        previous_rows = [json.loads(line) for line in prior_rows_path.read_bytes().splitlines()]
        archive_control = ranked["original"] == previous_rows
        if not archive_control:
            raise RuntimeError("Original base condition failed to reproduce archived row scores")
    report = dict(frozen)
    report.update({
        "model_variant": "pilot_adapter" if args.adapter else "base",
        "adapter_sha256": adapter_hashes,
        "training_summary_sha256": sha256(args.training_summary) if args.training_summary else None,
        "baseline_report_sha256": sha256(prior_path),
        "baseline_original_rows_reproduced": archive_control,
        "demonstrations_sha256": sha256(demo_path),
        "runner_sha256": sha256(Path(__file__)),
        "decoding": decoding,
        "generation_seconds": generation_seconds,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2**20), 1),
        "max_prompt_tokens": {k: max(row["prompt_tokens"] for row in rows) for k, rows in ranked.items()},
        "panels": {},
    })
    for panel in PANELS:
        by_condition = {key: [row for row in rows if row["panel"] == panel]
                        for key, rows in ranked.items()}
        report["panels"][panel] = {
            **{key: summarize(rows) for key, rows in by_condition.items()},
            "component_pairing": paired_component_counts(*(by_condition[key] for key in CONDITIONS)),
        }
    args.output.mkdir(parents=True, exist_ok=False)
    for condition in CONDITIONS:
        path = args.output / f"{condition}-scores.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in ranked[condition]:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        report[f"{condition}_scores_sha256"] = sha256(path)
    write_json(args.output / "comparison-summary.json", report)
    if args.raw_replies:
        args.raw_replies.mkdir(parents=True, exist_ok=False)
        for condition in CONDITIONS:
            write_json(args.raw_replies / f"{condition}.json", raw[condition])
    for panel in PANELS:
        print(panel, json.dumps(report["panels"][panel]["component_pairing"]), flush=True)


if __name__ == "__main__":
    main()
