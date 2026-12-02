"""Score a frozen Qwen3-4B baseline on reviewed development work orders."""

import argparse
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path

from prepare_data import read_source
from work_order_judge import FIELDS, SPAN_FIELDS, parse_reply, score_fields, validate_answers, validate_grounding

PROJECT = Path(__file__).resolve().parent
MODEL_PROJECT = PROJECT.parent / "intent-routing"

# The previous project owns the frozen 4-bit loader and batched generation path.
sys.path.append(str(MODEL_PROJECT))
from run_baseline import generate_replies, sha256, write_json
from run_qlora_smoke import load_nf4_base


def read_development_examples(source, manifest_path, labels_path):
    manifest = json.loads(manifest_path.read_bytes())
    if sha256(source) != manifest["source"]["sha256"]:
        raise ValueError("Raw CSV differs from the frozen manifest")
    labels = json.loads(labels_path.read_bytes())
    if (
        labels["source_sha256"] != manifest["source"]["sha256"]
        or labels["data_manifest_sha256"] != sha256(manifest_path)
    ):
        raise ValueError("Reviewed labels differ from the frozen data provenance")
    rows = read_source(source)
    development = {row["sample_id"]: row for row in manifest["splits"]["dev"]}
    selected = []
    seen = set()
    for panel in ("samples", "diagnostics"):
        for label in labels[panel]:
            sample_id = label["sample_id"]
            if sample_id in seen or sample_id not in development:
                raise ValueError(f"Expected a unique ID in the frozen development split: {sample_id}")
            row = rows[sample_id]
            if row["asset"] != development[sample_id]["asset"] or row["asset"] != label["asset"]:
                raise ValueError(f"Asset disagrees with the source: {sample_id}")
            answers = label["fields"]
            validate_answers(row["text"], answers)
            selected.append((sample_id, row["asset"], row["text"], answers, panel))
            seen.add(sample_id)
    return selected


def encode_examples(tokenizer, examples, system_prompt):
    for sample_id, asset, text, _, _panel in examples:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps({"asset": asset, "text": text}, ensure_ascii=False)},
        ]
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        # The shared generator echoes the second tuple item for intent classification.
        yield sample_id, None, tokens


def score_output(output, example):
    sample_id, asset, text, answers, panel = example
    if sample_id != output["sample_id"]:
        raise ValueError("Generated output disagrees with the frozen sample order")
    reply = output["raw_reply"]
    expected_positive = {field: answers[field] is not None for field in SPAN_FIELDS}
    schema_error = None
    grounding_error = None
    try:
        parsed = parse_reply(reply)
    except ValueError as exc:
        parsed = None
        schema_error = str(exc)
    if parsed is not None:
        try:
            validate_grounding(parsed, asset, text)
        except ValueError as exc:
            grounding_error = str(exc)
    grounded = parsed is not None and grounding_error is None
    matches = score_fields(parsed, asset, text, answers) if parsed is not None else dict.fromkeys(FIELDS, False)
    return {
        "sample_id": sample_id,
        "asset": asset,
        "panel": panel,
        "schema_valid": parsed is not None,
        "schema_error": schema_error,
        "source_grounded": grounded,
        "grounding_error": grounding_error,
        "whole_record_match": grounded and all(matches.values()),
        "fields_match": matches,
        "gold_present": expected_positive,
        "prediction_present": {field: parsed is not None and parsed[field] is not None for field in SPAN_FIELDS},
        **{key: output[key] for key in ("prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id")},
    }


def summarize(rows):
    counts = {}
    for field in SPAN_FIELDS:
        gold = sum(row["gold_present"][field] for row in rows)
        predictions = sum(row["prediction_present"][field] for row in rows)
        true_positives = sum(row["gold_present"][field] and row["fields_match"][field] for row in rows)
        counts[field] = {
            "gold_present": gold,
            "predicted_present": predictions,
            "true_positive": true_positives,
            "gold_absent_correct": sum(
                not row["gold_present"][field] and row["fields_match"][field] for row in rows
            ),
            "f1_present": 2 * true_positives / (gold + predictions) if gold + predictions else None,
        }
    positive_slots = sum(value["gold_present"] + value["predicted_present"] for value in counts.values())
    return {
        "samples": len(rows),
        "schema_valid": sum(row["schema_valid"] for row in rows),
        "source_grounded": sum(row["source_grounded"] for row in rows),
        "whole_record_match": sum(row["whole_record_match"] for row in rows),
        "asset_match": sum(row["fields_match"]["asset"] for row in rows),
        "fields": counts,
        "micro_f1_present": (
            2 * sum(value["true_positive"] for value in counts.values()) / positive_slots
            if positive_slots else None
        ),
        "reply_length_stop": sum(row["stop_reason"] == "length" for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "manifest", "labels", "cache-dir", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--raw-replies", type=Path, help="Optional local-only artifact containing model text")
    args = parser.parse_args()
    if args.output.exists() or (args.raw_replies and args.raw_replies.exists()):
        raise FileExistsError("Baseline outputs must use fresh paths")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    contract_path = PROJECT / "contract.json"
    contract = json.loads(contract_path.read_bytes())
    protocol_path = MODEL_PROJECT / "protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    examples = read_development_examples(args.source, args.manifest, args.labels)
    decoding = {**protocol["decoding"], "max_new_tokens": 128}
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Baseline requires the frozen greedy decoder")
    snapshot = Path(snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Cached tokenizer padding differs from the frozen model protocol")
    inputs = list(encode_examples(tokenizer, examples, contract["system_prompt"]))
    if not inputs or max(len(row[2]) for row in inputs) + decoding["max_new_tokens"] > 512:
        raise ValueError("Empty batch or 512-token context budget exceeded")
    torch.cuda.reset_peak_memory_stats()
    model = load_nf4_base(snapshot, protocol).eval()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = list(generate_replies(model, tokenizer, inputs, config, decoding))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    rows = [score_output(output, example) for output, example in zip(outputs, examples, strict=True)]

    args.output.mkdir(parents=True, exist_ok=False)
    paired = args.output / "development_scores.jsonl"
    with paired.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if args.raw_replies:
        args.raw_replies.parent.mkdir(parents=True, exist_ok=True)
        with args.raw_replies.open("x", encoding="utf-8", newline="\n") as stream:
            for output in outputs:
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")
    prompt_lengths = sorted(row["prompt_tokens"] for row in rows)
    summary = {
        "split": "development",
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "quantization": protocol["quantization"],
        "decoding": decoding,
        "adapter": None,
        "source_sha256": sha256(args.source),
        "data_manifest_sha256": sha256(args.manifest),
        "labels_sha256": sha256(args.labels),
        "contract_sha256": sha256(contract_path),
        "base_protocol_sha256": sha256(protocol_path),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "work_order_judge.py", PROJECT / "prepare_data.py",
            MODEL_PROJECT / "run_baseline.py", MODEL_PROJECT / "run_qlora_smoke.py",
        )},
        "development_scores_sha256": sha256(paired),
        "runtime": {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "accelerate", "bitsandbytes",
            )},
            "generation_seconds": round(seconds, 3),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "prompt_tokens": {
                "min": prompt_lengths[0],
                "p95": prompt_lengths[math.ceil(0.95 * len(rows)) - 1],
                "max": prompt_lengths[-1],
            },
        },
        "metrics": {
            panel: summarize([row for row in rows if row["panel"] == panel])
            for panel in ("samples", "diagnostics")
        },
    }
    write_json(args.output / "baseline_summary.json", summary)
    print(json.dumps(summary["metrics"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
