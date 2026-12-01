"""Run one token-normalized QLoRA optimizer step and reload in a fresh process."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from judge import grade_reply
from run_baseline import PROJECT, generate_replies, load_samples, sha256, write_json

TRAIN_LABELS = (
    "balance", "bill_balance", "pay_bill", "transfer", "card_declined",
    "report_fraud", "credit_limit", "out_of_scope",
)
PROBE_LABELS = ("balance", "pay_bill", "out_of_scope")
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SEED = 20261201
LEARNING_RATE = 1e-4


def read_project_inputs(source_path, cache_dir):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    protocol = json.loads((PROJECT / "protocol.json").read_bytes())
    manifest = json.loads((PROJECT / "data_manifest.json").read_bytes())
    raw = source_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["source"]["sha256"]:
        raise ValueError("Source SHA-256 does not match the manifest")
    snapshot = snapshot_download(
        protocol["model_id"], revision=protocol["model_revision"],
        cache_dir=cache_dir, local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, padding_side=protocol["decoding"]["padding_side"], local_files_only=True,
    )
    if tokenizer.pad_token_id != protocol["decoding"]["pad_token_id"]:
        raise ValueError("Tokenizer pad token differs from the frozen protocol")
    return protocol, manifest, json.loads(raw), snapshot, tokenizer


def load_nf4_base(snapshot, protocol):
    import bitsandbytes as bnb
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    for filename, expected in protocol["weights_sha256"].items():
        if sha256(Path(snapshot) / filename) != expected:
            raise ValueError(f"Model weight SHA-256 mismatch: {filename}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen NF4 protocol requires CUDA BF16")
    quant = protocol["quantization"]
    dtype = getattr(torch, quant["compute_dtype"])
    config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=quant["type"],
        bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=quant["double_quant"],
    )
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, device_map={"": 0}, dtype=dtype,
        quantization_config=config, attn_implementation=protocol["attention_implementation"],
    )
    layers = [layer for layer in base.modules() if isinstance(layer, bnb.nn.Linear4bit)]
    if not layers or any(
        layer.weight.quant_state is None or layer.weight.quant_state.quant_type != quant["type"]
        for layer in layers
    ):
        raise RuntimeError("Loaded model does not match the frozen NF4 configuration")
    return base


def select_first_by_label(manifest, source, split, labels):
    first = {}
    for sample in load_samples(manifest["splits"], source, split):
        if sample[2] in labels:
            first.setdefault(sample[2], sample)
    return [first[label] for label in labels]


def run_probes(model, tokenizer, probes, protocol):
    import torch
    from transformers import GenerationConfig

    decoding = protocol["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Reload probes require the frozen greedy configuration")
    inputs = []
    for sample_id, query, expected in probes:
        messages = [
            {"role": "system", "content": protocol["system_prompt"]},
            {"role": "user", "content": query},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        inputs.append((sample_id, expected, prompt))
    with torch.inference_mode():
        rows = list(generate_replies(model, tokenizer, inputs, config, decoding))
    for row in rows:
        grade = grade_reply(row["raw_reply"], row["expected_intent"])
        row.update(
            format_valid=grade.format_valid, predicted_intent=grade.predicted_intent,
            task_correct=grade.task_correct, format_error=grade.format_error,
        )
    return rows


def train_one_step(model, samples, tokenizer, protocol):
    import torch

    from training_data import make_training_example

    encoded = [
        (sample_id, expected, make_training_example(
            tokenizer, protocol["system_prompt"], query, expected,
            protocol["decoding"]["eos_token_id"][0], protocol["sequence_budget"],
        ))
        for sample_id, query, expected in samples
    ]
    trainable = {name: tensor for name, tensor in model.named_parameters() if tensor.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    before = {name: tensor.detach().clone() for name, tensor in trainable.items()}
    total_tokens = sum(example.supervised_tokens for _, _, example in encoded)
    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    rows = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for sample_id, expected, example in encoded:
        input_ids = torch.tensor([example.input_ids], device=model.device)
        labels = torch.tensor([example.labels], device=model.device)
        supervised = int((labels[:, 1:] != -100).sum().item())
        if supervised != example.supervised_tokens:
            raise RuntimeError(f"Causal-shift supervision count differs for {sample_id}")
        mean_loss = model(
            input_ids=input_ids, labels=labels, attention_mask=torch.ones_like(input_ids),
        ).loss
        loss = float(mean_loss.detach().item())
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for {sample_id}")
        (mean_loss * (supervised / total_tokens)).backward()
        rows.append({
            "sample_id": sample_id,
            "expected_intent": expected,
            "sequence_tokens": len(example.input_ids),
            "prompt_tokens": example.prompt_tokens,
            "answer_end_index": example.answer_end_index,
            "supervised_tokens": supervised,
            "mean_loss": loss,
        })
    if any(parameter.grad is None for parameter in trainable.values()):
        raise RuntimeError("A LoRA parameter did not receive a gradient")
    if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
        raise RuntimeError("A frozen base parameter received a gradient")
    norms = {name: torch.linalg.vector_norm(p.grad.detach().float()) for name, p in trainable.items()}
    global_norm = float(torch.linalg.vector_norm(torch.stack(list(norms.values()))).item())
    if not math.isfinite(global_norm) or global_norm <= 0:
        raise RuntimeError("Expected a finite, nonzero LoRA gradient norm")
    optimizer.step()
    with torch.no_grad():
        deltas = {
            name: float((tensor - before[name]).abs().max().item())
            for name, tensor in trainable.items()
        }
    if not all(math.isfinite(delta) for delta in deltas.values()) or not any(deltas.values()):
        raise RuntimeError("Expected a finite, nonzero LoRA update")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    return {
        "optimizer_steps": 1,
        "microbatches": rows,
        "supervised_tokens": total_tokens,
        "token_weighted_loss": sum(row["mean_loss"] * row["supervised_tokens"] for row in rows) / total_tokens,
        "lora_gradient_l2": global_norm,
        "lora_a_changed_tensors": sum(delta > 0 for name, delta in deltas.items() if ".lora_A." in name),
        "lora_b_changed_tensors": sum(delta > 0 for name, delta in deltas.items() if ".lora_B." in name),
        "lora_a_nonzero_gradient_tensors": sum(
            float(norm.item()) > 0 for name, norm in norms.items() if ".lora_A." in name
        ),
        "lora_b_nonzero_gradient_tensors": sum(
            float(norm.item()) > 0 for name, norm in norms.items() if ".lora_B." in name
        ),
        "max_abs_parameter_delta": max(deltas.values()),
        "lora_trainable_parameters": sum(tensor.numel() for tensor in trainable.values()),
        "lora_trainable_tensors": len(trainable),
        "lora_parameter_dtypes": sorted({str(tensor.dtype) for tensor in trainable.values()}),
        "train_seconds": round(elapsed, 3),
        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    args.work_dir.mkdir(parents=True, exist_ok=False)
    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    train = select_first_by_label(manifest, source, "train", TRAIN_LABELS)
    probes = select_first_by_label(manifest, source, "validation", PROBE_LABELS)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol)
    original_dtypes = {id(p): p.dtype for p in base.parameters() if p.is_floating_point()}
    cache_setting = base.config.use_cache
    base.config.use_cache = False
    prepared = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(prepared, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=list(TARGET_MODULES), bias="none",
    )).train()
    if not model.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing did not enable")
    trained = train_one_step(model, train, tokenizer, protocol)
    print("trained=" + json.dumps({k: v for k, v in trained.items() if k != "microbatches"}), flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = cache_setting
    recast_parameters = 0
    with torch.no_grad():
        for parameter in model.parameters():
            dtype = original_dtypes.get(id(parameter))
            if dtype is not None and not parameter.requires_grad and parameter.dtype != dtype:
                parameter.data = parameter.detach().to(dtype)
                recast_parameters += 1
            parameter.grad = None
    model.eval()
    pre_save = run_probes(model, tokenizer, probes, protocol)
    if not all(row["format_valid"] for row in pre_save):
        raise RuntimeError("In-memory adapter failed the strict JSON probe")
    adapter = args.work_dir / "adapter"
    model.peft_config["default"].base_model_name_or_path = protocol["model_id"]
    model.peft_config["default"].revision = protocol["model_revision"]
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    adapter_hashes = {
        name: sha256(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    del model, prepared, base
    gc.collect()
    torch.cuda.empty_cache()
    request = args.work_dir / "reload-request.json"
    reload_report = args.work_dir / "reload-report.json"
    write_json(request, {
        "probe_sample_ids": [sample_id for sample_id, _, _ in probes],
        "in_process_probes": pre_save,
        "adapter_sha256": adapter_hashes,
    })
    subprocess.run([
        sys.executable, "-B", str(PROJECT / "reload_qlora_smoke.py"),
        "--source", str(args.source), "--cache-dir", str(args.cache_dir),
        "--adapter", str(adapter), "--request", str(request), "--output", str(reload_report),
    ], check=True)
    reloaded = json.loads(reload_report.read_bytes())
    if reloaded["pid"] == os.getpid() or reloaded["probes"] != pre_save:
        raise RuntimeError("Fresh process did not reproduce the in-process probes")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, {
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "manifest_sha256": sha256(PROJECT / "data_manifest.json"),
        "protocol_sha256": sha256(PROJECT / "protocol.json"),
        "training_code_sha256": {
            path: sha256(PROJECT / path) for path in (
                "training_data.py", "run_qlora_smoke.py", "reload_qlora_smoke.py",
            )
        },
        "runtime": {
            "python": ".".join(map(str, sys.version_info[:3])),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
            },
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
        },
        "training": {
            "seed": SEED, "r": 8, "alpha": 16, "lora_dropout": 0.0,
            "target_modules": list(TARGET_MODULES), "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE, "weight_decay": 0.0, "microbatch_size": 1,
            "gradient_accumulation_steps": len(train), "gradient_checkpointing": "nonreentrant",
            "quantization": protocol["quantization"], "sequence_budget": protocol["sequence_budget"],
            "training_pid": os.getpid(),
            **trained,
        },
        "adapter_sha256": adapter_hashes,
        "frozen_parameters_restored_to_inference_dtype": recast_parameters,
        "reload": reloaded,
    })
    print("report=" + str(args.report), flush=True)


if __name__ == "__main__":
    main()
