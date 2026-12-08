"""Run an offline work-order QLoRA on locally reviewed source spans."""

import argparse
import hashlib
import importlib.metadata
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_data import normalize
from run_extraction_baseline import MODEL_PROJECT, PROJECT, load_nf4_base, sha256, write_json
from train_component_pilot import encode_example
from work_order_judge import CONTRACT, SPAN_FIELDS, validate_answers, validate_reply

from reload_qlora_smoke import ADAPTER_FILES
from run_qlora_smoke import LEARNING_RATE, SEED, TARGET_MODULES
from train_candidate import ACCUMULATION, LORA_ALPHA, LORA_RANK, ORDER_SEED, run_epoch


def train_rows(path):
    rows = []
    seen_ids, seen_text = set(), set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            case_id, asset, text = (row[key] for key in ("case_id", "asset", "text"))
            fields = row["fields"]
            if any(not isinstance(value, str) or not value.strip() for value in (case_id, asset, text)):
                raise ValueError("empty or invalid case ID, asset, or text")
            norm = normalize(text)
            if not norm or case_id in seen_ids or norm in seen_text:
                raise ValueError("duplicate case identity or normalized text")
            validate_answers(text, fields)
            reply = {"asset": asset}
            for field in SPAN_FIELDS:
                offsets = fields[field]
                reply[field] = text[slice(*offsets[0])] if offsets else None
            answer = json.dumps(reply, ensure_ascii=False, separators=(",", ":"))
            validate_reply(answer, asset, text)
            query = json.dumps({"asset": asset, "text": text}, ensure_ascii=False)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid training row {number}: {error}") from error
        seen_ids.add(case_id)
        seen_text.add(norm)
        rows.append((case_id, query, answer, fields))
    if not rows:
        raise ValueError("Training data must contain at least one reviewed record")
    return rows


def parameter_digest(parameters):
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_existing_or_custom(model, windows, trainable, learning_rate):
    """Use the same per-token window weighting for a nonzero starting adapter or custom LR."""
    import torch

    parameters = [parameter for _, parameter in trainable]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    history = []
    for step, window in enumerate(windows, 1):
        denominator = sum(row.supervised_tokens for _, row in window)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = 0.0
        for _, example in window:
            ids = torch.tensor([example.input_ids], device=model.device)
            labels = torch.tensor([example.labels], device=model.device)
            supervised = int((labels[:, 1:] != -100).sum().item())
            if supervised != example.supervised_tokens:
                raise RuntimeError("Causal-shift supervision differs from preflight")
            loss = model(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids)).loss
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError("Encountered a non-finite training loss")
            factor = supervised / denominator
            (loss * factor).backward()
            weighted_loss += value * factor
        if any(parameter.grad is None for parameter in parameters):
            raise RuntimeError("At least one adapter parameter did not receive a gradient")
        gradient = torch.nn.utils.get_total_norm([p.grad for p in parameters], error_if_nonfinite=True).item()
        if gradient <= 0:
            raise RuntimeError("Encountered a zero adapter gradient")
        optimizer.step()
        history.append({"step": step, "samples": len(window), "supervised_tokens": denominator,
                        "token_weighted_loss": weighted_loss, "gradient_l2": gradient})
        if step == 1 or step == len(windows) or step % 10 == 0:
            print(f"step={step}/{len(windows)} loss={weighted_loss:.5f}", flush=True)
    if {int(optimizer.state[p]["step"].item()) for p in parameters} != {len(windows)}:
        raise RuntimeError("Optimizer step states differ from the planned windows")
    return {"optimizer_steps": len(history), "trained_samples": sum(row["samples"] for row in history),
            "supervised_tokens": sum(row["supervised_tokens"] for row in history), "step_history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train-local", "cache-dir", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--pilot", type=Path, help="Frozen original pilot directory or its adapter directory")
    parser.add_argument("--preflight-only", action="store_true", help="Check data and supervision without using GPU")
    args = parser.parse_args()
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")
    if args.output.exists():
        parser.error("choose a new output directory")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    protocol_path = MODEL_PROJECT / "protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    train_sha = sha256(args.train_local)
    rows = train_rows(args.train_local)
    if sha256(args.train_local) != train_sha:
        parser.error("training data changed during preflight")
    snapshot = Path(snapshot_download(protocol["model_id"], revision=protocol["model_revision"],
                                      cache_dir=args.cache_dir, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side=protocol["decoding"]["padding_side"],
                                               local_files_only=True)
    if tokenizer.pad_token_id != protocol["decoding"]["pad_token_id"]:
        raise RuntimeError("Cached tokenizer padding differs from the pinned protocol")
    encoded = [(case_id, encode_example(tokenizer, CONTRACT["system_prompt"], query, answer,
                                        protocol["decoding"]["eos_token_id"][0], protocol["sequence_budget"]))
               for case_id, query, answer, _ in rows]
    windows = []
    for epoch in range(args.epochs):
        order = sorted(encoded, key=lambda row: (hashlib.sha256(f"{ORDER_SEED}:{epoch}:{row[0]}".encode()).digest(), row[0]))
        windows.extend(order[i:i + ACCUMULATION] for i in range(0, len(order), ACCUMULATION))
    budget = {"unique_samples": len(rows), "learning_epochs": args.epochs, "accumulation": ACCUMULATION,
              "optimizer_steps": len(windows), "trained_samples": len(rows) * args.epochs,
              "supervised_tokens": sum(row.supervised_tokens for _, row in encoded) * args.epochs,
              "max_sequence_tokens": max(len(row.input_ids) for _, row in encoded),
              "positive_fields": dict(Counter(field for _, _, _, fields in rows for field in SPAN_FIELDS if fields[field] is not None))}
    print(json.dumps({"preflight": budget}), flush=True)
    if args.preflight_only:
        return

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("4-bit training requires local CUDA and BF16 support")
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    pilot_sha = None
    if args.pilot is not None:
        pilot = args.pilot / "adapter" if (args.pilot / "adapter").is_dir() else args.pilot
        archived = PROJECT / "results/2026-12-02/component-pilot/train_summary.json"
        pilot_sha = {name: sha256(pilot / name) for name in ADAPTER_FILES}
        if pilot_sha != json.loads(archived.read_bytes())["adapter_sha256"]:
            parser.error("pilot files differ from the archived original adapter")
        model = PeftModel.from_pretrained(base, pilot, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=LORA_RANK, lora_alpha=LORA_ALPHA,
                                                 lora_dropout=0, target_modules=list(TARGET_MODULES), bias="none"))
    model.train()
    if not model.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing did not enable")
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any(".lora_" not in name for name, _ in trainable):
        raise RuntimeError("Only LoRA matrices should be trainable")
    before = parameter_digest(trainable)
    training = (run_epoch(model, windows) if args.pilot is None and args.lr == LEARNING_RATE
                else train_existing_or_custom(model, windows, trainable, args.lr))
    torch.cuda.synchronize()
    after = parameter_digest(trainable)
    if after == before or any(not torch.isfinite(p).all().item() for _, p in trainable):
        raise RuntimeError("Expected changed, finite adapter parameters")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("A frozen base parameter received a gradient")
    if any(training[key] != budget[key] for key in ("optimizer_steps", "trained_samples", "supervised_tokens")):
        raise RuntimeError("Training counters differ from the frozen input and windows")
    if sha256(args.train_local) != train_sha:
        raise RuntimeError("Training data changed during execution")
    config = model.peft_config["default"]
    config.base_model_name_or_path = protocol["model_id"]
    config.revision = protocol["model_revision"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="work-order-release-", dir=args.output.parent) as scratch:
        stage = Path(scratch) / "complete"
        adapter = stage / "adapter"
        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
        write_json(stage / "train_summary.json", {
            "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
            "base_model_weights_sha256": protocol["weights_sha256"],
            "base_protocol_sha256": sha256(protocol_path), "contract_sha256": sha256(PROJECT / "contract.json"),
            "trainer_sha256": sha256(Path(__file__)), "training_data_sha256": train_sha,
            "pilot_adapter_sha256": pilot_sha, "budget": budget, "training": training,
            "config": {"lr": args.lr, "rank": config.r, "alpha": config.lora_alpha, "seed": SEED,
                       "order_seed": ORDER_SEED, "quantization": protocol["quantization"]},
            "trainable_parameter_sha256_before": before, "trainable_parameter_sha256_after": after,
            "runtime": {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        "packages": {name: importlib.metadata.version(name) for name in (
                            "torch", "transformers", "peft", "bitsandbytes", "accelerate",
                        )}},
            "adapter_sha256": {name: sha256(adapter / name) for name in ADAPTER_FILES},
        })
        stage.rename(args.output)
    print("Saved verified adapter and training receipt", flush=True)


if __name__ == "__main__":
    main()
