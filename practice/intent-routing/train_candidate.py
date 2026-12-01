"""Train one fixed-budget intent-routing candidate from the frozen NF4 base."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, load_samples, sha256, write_json
from run_qlora_smoke import LEARNING_RATE, SEED, TARGET_MODULES, load_nf4_base, read_project_inputs
from training_data import make_training_example

ORDER_SEED = 20261202
ACCUMULATION = 8
LORA_RANK = 8
LORA_ALPHA = 16


def prepare_epoch(tokenizer, protocol, manifest, source):
    samples = sorted(
        load_samples(manifest["splits"], source, "train"),
        key=lambda row: hashlib.sha256(f"{ORDER_SEED}:{row[0]}".encode()).digest(),
    )
    sample_ids = [sample_id for sample_id, _, _ in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("The training manifest contains duplicate IDs")
    encoded = [
        (sample_id, make_training_example(
            tokenizer, protocol["system_prompt"], query, reference,
            protocol["decoding"]["eos_token_id"][0], protocol["sequence_budget"],
        ))
        for sample_id, query, reference in samples
    ]
    windows = [encoded[i:i + ACCUMULATION] for i in range(0, len(encoded), ACCUMULATION)]
    order_sha = hashlib.sha256("".join(f"{sample_id}\n" for sample_id in sample_ids).encode()).hexdigest()
    budget = {
        "candidate_order_sha256": order_sha,
        "samples": len(encoded),
        "supervised_tokens": sum(example.supervised_tokens for _, example in encoded),
        "planned_optimizer_steps": len(windows),
        "candidate_tail_sample_ids": [
            sample_id for sample_id, _ in windows[-1]
        ] if len(windows[-1]) < ACCUMULATION else [],
        "candidate_tail_supervised_tokens": (
            sum(example.supervised_tokens for _, example in windows[-1])
            if len(windows[-1]) < ACCUMULATION else 0
        ),
    }
    preflight = PROJECT / "results" / "2026-12-01" / "smoke-audit.json"
    measured = json.loads(preflight.read_bytes())["candidate_epoch_preflight"]
    if any(measured[key] != actual for key, actual in budget.items()):
        raise ValueError("Encoded epoch differs from the validated budget and order")
    return windows, budget


def run_epoch(model, windows):
    import torch

    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Only LoRA matrices should be trainable")
    b_weights = [p for name, p in trainable.items() if ".lora_B." in name]
    if not b_weights or any(torch.count_nonzero(p).item() for p in b_weights):
        raise RuntimeError("Expected a newly initialized adapter with zero LoRA B weights")

    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE, weight_decay=0.0)
    history = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    for step_index, window in enumerate(windows, start=1):
        window_tokens = sum(row.supervised_tokens for _, row in window)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = 0.0
        for sample_id, example in window:
            input_ids = torch.tensor([example.input_ids], device=model.device)
            labels = torch.tensor([example.labels], device=model.device)
            token_count = int((labels[:, 1:] != -100).sum().item())
            if token_count != example.supervised_tokens:
                raise RuntimeError(f"Causal-shift supervision mismatch for {sample_id}")
            mean_loss = model(
                input_ids=input_ids, labels=labels, attention_mask=torch.ones_like(input_ids),
            ).loss
            factor = token_count / window_tokens
            used_loss = float(mean_loss.detach().item())
            if not math.isfinite(used_loss):
                raise RuntimeError(f"Non-finite loss at step {step_index}, sample {sample_id}")
            (mean_loss * factor).backward()
            weighted_loss += used_loss * factor

        if any(parameter.grad is None for parameter in trainable.values()):
            raise RuntimeError(f"Missing adapter gradient in step {step_index}")
        grad_norm = float(torch.nn.utils.get_total_norm(
            [p.grad for p in trainable.values()], error_if_nonfinite=True,
        ).item())
        if grad_norm <= 0:
            raise RuntimeError(f"Zero adapter gradient in step {step_index}")
        optimizer.step()
        history.append({
            "step": step_index, "samples": len(window), "supervised_tokens": window_tokens,
            "token_weighted_loss": weighted_loss, "gradient_l2": grad_norm,
        })
        if step_index == 1 or step_index % 10 == 0 or step_index == len(windows):
            print(
                f"step={step_index}/{len(windows)} tokens={window_tokens} "
                f"loss={weighted_loss:.5f} gradient_l2={grad_norm:.5f}", flush=True,
            )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
        raise RuntimeError("A frozen base parameter received a gradient")
    if any(not torch.isfinite(tensor).all().item() for tensor in trainable.values()):
        raise RuntimeError("The candidate adapter contains non-finite weights")
    nonzero_b = sum(torch.count_nonzero(p).item() > 0 for p in b_weights)
    if not nonzero_b:
        raise RuntimeError("The trained adapter did not change")
    optimizer_steps = {
        int(optimizer.state[p]["step"].item()) for p in trainable.values()
    }
    if optimizer_steps != {len(windows)}:
        raise RuntimeError(f"AdamW states disagree with the step trace: {optimizer_steps}")
    total_tokens = sum(row["supervised_tokens"] for row in history)
    return {
        "optimizer_steps": len(history),
        "trained_samples": sum(row["samples"] for row in history),
        "supervised_tokens": total_tokens,
        "epoch_token_weighted_loss": math.fsum(
            row["token_weighted_loss"] * row["supervised_tokens"] for row in history
        ) / total_tokens,
        "gradient_l2_min": min(row["gradient_l2"] for row in history),
        "gradient_l2_max": max(row["gradient_l2"] for row in history),
        "lora_trainable_parameters": sum(p.numel() for p in trainable.values()),
        "nonzero_lora_b_tensors": nonzero_b,
        "train_seconds": round(elapsed, 3),
        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "step_history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "work-dir", "report"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    args.work_dir.mkdir(parents=True, exist_ok=False)
    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    windows, budget = prepare_epoch(tokenizer, protocol, manifest, source)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
        target_modules=list(TARGET_MODULES), bias="none",
    )).train()
    if not model.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing did not enable")
    print(f"epochs=1 samples={budget['samples']} supervised_tokens={budget['supervised_tokens']}", flush=True)
    started = datetime.now(UTC).isoformat()
    trained = run_epoch(model, windows)
    if trained["trained_samples"] != budget["samples"] or trained["supervised_tokens"] != budget["supervised_tokens"]:
        raise RuntimeError("Executed epoch does not match the preflight budget")
    model.peft_config["default"].base_model_name_or_path = protocol["model_id"]
    model.peft_config["default"].revision = protocol["model_revision"]
    adapter = args.work_dir / "adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "epochs": 1, "microbatch": 1, "accumulation": ACCUMULATION,
        "rank": LORA_RANK, "alpha": LORA_ALPHA, "lora_dropout": 0.0,
        "init_seed": SEED, "order_seed": ORDER_SEED,
        "target_modules": list(TARGET_MODULES), "bias": "none", "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE, "weight_decay": 0.0,
        "gradient_clip": None, "learning_rate_schedule": "constant",
        "gradient_checkpointing": "nonreentrant", "quantization": protocol["quantization"],
        "sequence_budget": protocol["sequence_budget"],
    }
    write_json(args.report, {
        "started_utc": started,
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "manifest_sha256": sha256(PROJECT / "data_manifest.json"),
        "protocol_sha256": sha256(PROJECT / "protocol.json"),
        "config": config,
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "budget": budget,
        "training": trained,
        "runtime": {
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "accelerate", "peft", "bitsandbytes",
            )},
        },
        "training_code_sha256": {
            name: sha256(PROJECT / name) for name in (
                "train_candidate.py", "training_data.py", "run_qlora_smoke.py",
            )
        },
        "adapter_sha256": {name: sha256(adapter / name) for name in ADAPTER_FILES},
        "adapter_bytes": {name: (adapter / name).stat().st_size for name in ADAPTER_FILES},
    })
    print(f"wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
