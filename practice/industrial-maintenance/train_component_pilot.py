"""Run the eight-update maintenance extraction QLoRA pilot entirely offline."""

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_data import normalize, read_source
from run_extraction_baseline import MODEL_PROJECT, PROJECT, load_nf4_base, sha256, write_json
from work_order_judge import CONTRACT, SPAN_FIELDS, validate_answers, validate_reply

from reload_qlora_smoke import ADAPTER_FILES
from run_qlora_smoke import LEARNING_RATE, SEED, TARGET_MODULES
from train_candidate import ACCUMULATION, LORA_ALPHA, LORA_RANK, ORDER_SEED, run_epoch
from training_data import TrainingExample


SAMPLE_COUNT = 64


def read_training_examples(source_path, manifest_path, labels_path):
    manifest = json.loads(manifest_path.read_bytes())
    labels = json.loads(labels_path.read_bytes())
    source_sha = sha256(source_path)
    if (
        source_sha != manifest["source"]["sha256"] or source_sha != labels["source_sha256"]
        or sha256(manifest_path) != labels["data_manifest_sha256"]
    ):
        raise ValueError("Training inputs do not match the frozen source and manifest")
    if labels["schema_version"] != 1 or len(labels["samples"]) != SAMPLE_COUNT:
        raise ValueError("Pilot expects version 1 references and exactly 64 training rows")
    retained = {row["sample_id"]: row for row in manifest["splits"]["train"]}
    held_out = [
        row for split in ("dev", "test") for row in manifest["splits"][split]
    ]
    held_out_ids = {row["sample_id"] for row in held_out}
    held_out_text = {row["normalized_sha256"] for row in held_out}
    source = read_source(source_path)
    seen = set()
    examples = []
    for label in labels["samples"]:
        sample_id = label["sample_id"]
        if sample_id in seen or sample_id not in retained or sample_id in held_out_ids:
            raise ValueError(f"Expected a unique retained train ID: {sample_id}")
        row = source[sample_id]
        frozen_row = retained[sample_id]
        asset, text = row["asset"], row["text"]
        if asset not in ("A", "B", "C") or asset != label["asset"] or asset != frozen_row["asset"]:
            raise ValueError(f"Training asset does not match the retained source row: {sample_id}")
        normalized_sha = hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
        if normalized_sha != frozen_row["normalized_sha256"] or normalized_sha in held_out_text:
            raise ValueError(f"Training text differs from the manifest or overlaps held-out text: {sample_id}")
        fields = label["fields"]
        validate_answers(text, fields)
        reply = {"asset": asset}
        for field in SPAN_FIELDS:
            offsets = fields[field]
            if offsets is None:
                reply[field] = None
            else:
                start, end = offsets[0]
                reply[field] = text[start:end]
        answer = json.dumps(reply, ensure_ascii=False, separators=(",", ":"))
        validate_reply(answer, asset, text)
        query = json.dumps({"asset": asset, "text": text}, ensure_ascii=False)
        examples.append((sample_id, asset, query, answer))
        seen.add(sample_id)
    return sorted(
        examples, key=lambda row: (hashlib.sha256(f"{ORDER_SEED}:{row[0]}".encode()).digest(), row[0]),
    )


def encode_example(tokenizer, system_prompt, query, answer, eos_id, max_length):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    tokens = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": answer}],
        tokenize=True, add_generation_prompt=False,
    )
    if not prompt or tokens[:len(prompt)] != prompt:
        raise ValueError("Training tokens differ from the inference prompt prefix")
    if len(tokens) > max_length:
        raise ValueError(f"Sequence has {len(tokens)} tokens, exceeding the {max_length}-token budget")
    answer_end = tokens.index(eos_id, len(prompt))
    if tokenizer.decode(
        tokens[len(prompt):answer_end],
        skip_special_tokens=False, clean_up_tokenization_spaces=False,
    ) != answer:
        raise ValueError("Tokenized supervision does not decode to the canonical extraction JSON")
    labels = [-100] * len(prompt) + tokens[len(prompt):answer_end + 1]
    labels.extend([-100] * (len(tokens) - len(labels)))
    return TrainingExample(tokens, labels, len(prompt), answer_end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "manifest", "labels", "cache-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="A new local scratch directory")
    parser.add_argument("--preflight-only", action="store_true", help="Validate inputs without loading model weights")
    args = parser.parse_args()
    if not args.preflight_only and args.output is None:
        parser.error("--output is required for training")
    if args.output is not None and args.output.exists():
        raise FileExistsError("Use a new scratch directory for the training outputs")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    protocol_path = MODEL_PROJECT / "protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    snapshot = snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"], cache_dir=args.cache_dir, local_files_only=True,
    )
    decoding = protocol["decoding"]
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=decoding["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Tokenizer pad token differs from the frozen protocol")
    examples = read_training_examples(args.source, args.manifest, args.labels)
    end_of_answer = decoding["eos_token_id"][0]
    encoded = [
        (sample_id, encode_example(
            tokenizer, CONTRACT["system_prompt"], query, answer, end_of_answer, protocol["sequence_budget"],
        ))
        for sample_id, _, query, answer in examples
    ]
    windows = [encoded[i:i + ACCUMULATION] for i in range(0, len(encoded), ACCUMULATION)]
    if len(windows) != 8 or any(len(window) != ACCUMULATION for window in windows):
        raise RuntimeError("Pilot requires eight complete accumulation windows")
    budget = {
        "samples": len(encoded),
        "samples_by_asset": dict(sorted(Counter(asset for _, asset, _, _ in examples).items())),
        "supervised_tokens": sum(row.supervised_tokens for _, row in encoded),
        "prompt_tokens_min": min(row.prompt_tokens for _, row in encoded),
        "prompt_tokens_max": max(row.prompt_tokens for _, row in encoded),
        "sequence_tokens_max": max(len(row.input_ids) for _, row in encoded),
        "supervised_eos_token_id": end_of_answer,
        "verified_prompt_prefixes": len(encoded),
        "planned_optimizer_steps": len(windows),
        "sample_order_sha256": hashlib.sha256(
            "".join(f"{sample_id}\n" for sample_id, _ in encoded).encode("utf-8"),
        ).hexdigest(),
    }
    print(json.dumps({"preflight": budget}), flush=True)
    if args.preflight_only:
        return

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        target_modules=list(TARGET_MODULES),
        bias="none",
    )).train()
    if not model.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing did not enable")
    started = datetime.now(UTC).isoformat()
    training = run_epoch(model, windows)
    if (
        training["optimizer_steps"] != budget["planned_optimizer_steps"]
        or training["trained_samples"] != budget["samples"]
        or training["supervised_tokens"] != budget["supervised_tokens"]
    ):
        raise RuntimeError("Executed training differs from the fixed budget")
    model.peft_config["default"].base_model_name_or_path = protocol["model_id"]
    model.peft_config["default"].revision = protocol["model_revision"]
    config = {
        "epochs": 1, "microbatch": 1, "accumulation": ACCUMULATION,
        "rank": LORA_RANK, "alpha": LORA_ALPHA, "lora_dropout": 0.0,
        "init_seed": SEED, "order_seed": ORDER_SEED,
        "target_modules": list(TARGET_MODULES), "bias": "none",
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": 0.0,
        "gradient_clip": None, "learning_rate_schedule": "constant",
        "gradient_checkpointing": "nonreentrant", "quantization": protocol["quantization"],
        "sequence_budget": protocol["sequence_budget"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="component-pilot-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "completed"
        adapter = stage / "adapter"
        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
        write_json(stage / "train_summary.json", {
            "started_utc": started,
            "model_id": protocol["model_id"],
            "model_revision": protocol["model_revision"],
            "source_sha256": sha256(args.source),
            "data_manifest_sha256": sha256(args.manifest),
            "training_labels_sha256": sha256(args.labels),
            "contract_sha256": sha256(PROJECT / "contract.json"),
            "base_protocol_sha256": sha256(protocol_path),
            "config": config,
            "budget": budget,
            "training": training,
            "runtime": {
                "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                "packages": {name: importlib.metadata.version(name) for name in (
                    "torch", "transformers", "accelerate", "peft", "bitsandbytes",
                )},
            },
            "training_code_sha256": {path.name: sha256(path) for path in (
                Path(__file__), PROJECT / "prepare_data.py", PROJECT / "work_order_judge.py",
                MODEL_PROJECT / "train_candidate.py", MODEL_PROJECT / "training_data.py",
                MODEL_PROJECT / "run_qlora_smoke.py",
            )},
            "adapter_sha256": {name: sha256(adapter / name) for name in ADAPTER_FILES},
            "adapter_bytes": {name: (adapter / name).stat().st_size for name in ADAPTER_FILES},
        })
        stage.rename(args.output)
    print(f"wrote {args.output / 'train_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
