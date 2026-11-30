"""Run the frozen NF4 baseline on the validation split and archive every reply."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from pathlib import Path

from evaluate import Submission, score_submissions, summarize
from judge import VALID_INTENTS

PROJECT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def load_samples(splits, source, name):
    for row in splits[name]["samples"]:
        sample_id = row["sample_id"]
        split, line = sample_id.rsplit(":", 1)
        valid_splits = ("val", "oos_val") if name == "validation" else ("train", "oos_train")
        if split not in valid_splits:
            raise ValueError(f"Wrong source split for {name}: {sample_id}")
        query, source_intent = source[split][int(line)]
        expected = row["expected_intent"]
        if expected not in VALID_INTENTS or expected != (
            "out_of_scope" if source_intent == "oos" else source_intent
        ):
            raise ValueError(f"Reference does not match source: {sample_id}")
        yield sample_id, query, expected


def prepare_inputs(tokenizer, source, splits, protocol):
    lengths = {"train_full": [], "validation_prompt": []}
    validation_inputs = []
    unmatched_prefixes = 0
    for name in ("train", "validation"):
        for sample_id, query, expected in load_samples(splits, source, name):
            messages = [
                {"role": "system", "content": protocol["system_prompt"]},
                {"role": "user", "content": query},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if name == "validation":
                validation_inputs.append((sample_id, expected, prompt))
                lengths["validation_prompt"].append(len(prompt))
                continue
            answer = json.dumps({"intent": expected}, separators=(",", ":"))
            full = tokenizer.apply_chat_template(
                [*messages, {"role": "assistant", "content": answer}],
                tokenize=True,
                add_generation_prompt=False,
            )
            unmatched_prefixes += full[:len(prompt)] != prompt
            lengths["train_full"].append(len(full))

    cap = protocol["sequence_budget"]
    result = {"sequence_budget": cap, "train_prefix_mismatches": unmatched_prefixes}
    for name, values in lengths.items():
        # Nearest-rank P95, with one observation per unpadded example.
        ordered = sorted(values)
        result[name] = {
            "count": len(values),
            "min_tokens": ordered[0],
            "p95_tokens": ordered[math.ceil(0.95 * len(values)) - 1],
            "max_tokens": ordered[-1],
            "over_budget": sum(n > cap for n in values),
        }
    return validation_inputs, result


def generate_replies(model, tokenizer, inputs, config, decoding):
    eos_ids = set(config.eos_token_id)
    batch_size = decoding["batch_size"]
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        encoded = tokenizer.pad(
            [{"input_ids": prompt, "attention_mask": [1] * len(prompt)} for _, _, prompt in batch],
            return_tensors="pt",
        ).to(model.device)
        output = model.generate(
            **encoded, generation_config=config, use_model_defaults=decoding["use_model_defaults"],
        )
        generated = output[:, encoded["input_ids"].shape[1]:].tolist()
        for (sample_id, expected, prompt), token_ids in zip(batch, generated, strict=True):
            end = next((i for i, token in enumerate(token_ids) if token in eos_ids), len(token_ids))
            yield {
                "sample_id": sample_id,
                "expected_intent": expected,
                "raw_reply": tokenizer.decode(
                    token_ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False,
                ),
                "prompt_tokens": len(prompt),
                "reply_tokens": end,
                "stop_reason": "eos" if end < len(token_ids) else "length",
                "finish_token_id": token_ids[end] if end < len(token_ids) else None,
            }
        if (start // batch_size + 1) % 10 == 0 or start + batch_size >= len(inputs):
            print(f"completed={min(start + batch_size, len(inputs))}/{len(inputs)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "data_manifest.json")
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if not args.preflight_only and args.output is None:
        parser.error("--output is required for the full baseline")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    protocol_path = PROJECT / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if sha256(args.source) != manifest["source"]["sha256"]:
        raise ValueError("Source SHA-256 does not match the manifest")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    snapshot = snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=protocol["decoding"]["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != protocol["decoding"]["pad_token_id"]:
        raise ValueError("Tokenizer does not match the configured pad token")
    inputs, template = prepare_inputs(tokenizer, source, manifest["splits"], protocol)
    print("template=" + json.dumps(template), flush=True)
    if any(template[name]["over_budget"] for name in ("train_full", "validation_prompt")):
        raise ValueError("Untruncated sequence exceeds the project budget")
    if template["validation_prompt"]["max_tokens"] + protocol["decoding"]["max_new_tokens"] > (
        protocol["sequence_budget"]
    ):
        raise ValueError("Validation prompt plus generated tokens can exceed the sequence budget")
    if args.preflight_only:
        return
    for filename, expected_digest in protocol["weights_sha256"].items():
        if sha256(Path(snapshot) / filename) != expected_digest:
            raise ValueError(f"Model weight SHA-256 mismatch: {filename}")
    print(f"verified_weight_shards={len(protocol['weights_sha256'])}", flush=True)

    import bitsandbytes as bnb
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig

    runtime = {
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub")
        },
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }
    if not runtime["bf16_supported"]:
        raise RuntimeError("The frozen NF4 protocol needs BF16 support")
    quant = protocol["quantization"]
    compute_dtype = getattr(torch, quant["compute_dtype"])
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=quant["type"],
        bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=quant["double_quant"],
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, device_map={"": 0}, dtype=compute_dtype,
        quantization_config=quantization, attn_implementation=protocol["attention_implementation"],
    ).eval()
    load_seconds = time.perf_counter() - started
    quant_layers = [
        layer for layer in model.modules()
        if isinstance(layer, bnb.nn.Linear4bit)
    ]
    if not quant_layers or any(
        layer.weight.quant_state is None or layer.weight.quant_state.quant_type != quant["type"]
        for layer in quant_layers
    ):
        raise RuntimeError("Loaded model does not match the NF4 weight configuration")
    decoding = protocol["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("The baseline requires greedy decoding with model defaults disabled")
    with torch.inference_mode():
        probe = torch.tensor([inputs[0][2]], device=model.device)
        logits = model(
            input_ids=probe, attention_mask=torch.ones_like(probe), use_cache=False, logits_to_keep=1,
        ).logits
        forward = {
            "sample_id": inputs[0][0], "logits_shape": list(logits.shape),
            "finite_logits": bool(torch.isfinite(logits).all().item()),
            "linear_4bit_layers": len(quant_layers),
        }
        print("nf4_forward=" + json.dumps(forward), flush=True)
        if not forward["finite_logits"]:
            raise RuntimeError("Non-finite logits in the NF4 forward test")
        generation_started = time.perf_counter()
        rows = list(generate_replies(model, tokenizer, inputs, config, decoding))
    elapsed = time.perf_counter() - generation_started

    scored = score_submissions(
        Submission(row["sample_id"], row["expected_intent"], row["raw_reply"]) for row in rows
    )
    if list(scored) != [sample_id for sample_id, _, _ in inputs]:
        raise RuntimeError("Generated sample IDs do not match the validation manifest")
    for row in rows:
        judgment = scored[row["sample_id"]].judgment
        row.update(
            format_valid=judgment.format_valid, predicted_intent=judgment.predicted_intent,
            task_correct=judgment.task_correct, format_error=judgment.format_error,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "baseline-dev.jsonl"
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8", newline="\n",
    )
    summary = {
        "split": "validation",
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "verified_weight_shards": len(protocol["weights_sha256"]),
        "generation_mode": config.get_generation_mode().value,
        "manifest_sha256": sha256(args.manifest),
        "protocol_sha256": sha256(protocol_path),
        "judge_sha256": sha256(PROJECT / "judge.py"),
        "evaluate_sha256": sha256(PROJECT / "evaluate.py"),
        "baseline_runner_sha256": sha256(Path(__file__).resolve()),
        "predictions_sha256": sha256(output),
        "runtime": runtime,
        "template": template,
        "forward": forward,
        "load_seconds": round(load_seconds, 3),
        "validation_generation_seconds": round(elapsed, 3),
        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "metrics": summarize(scored),
    }
    write_json(args.output / "baseline-dev-summary.json", summary)
    print("baseline=" + json.dumps({
        key: value for key, value in summary["metrics"].items() if key != "in_scope_per_intent"
    }), flush=True)


if __name__ == "__main__":
    main()
