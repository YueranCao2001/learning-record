"""Train a fresh adapter with 160 additional train-only rejection examples."""

import argparse
import hashlib
import importlib.metadata
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from build_manifest import SAME_DOMAIN_INTENTS, normalize_query
from judge import IN_SCOPE_INTENTS, OUT_OF_SCOPE
from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, load_samples, sha256, write_json
from run_qlora_smoke import LEARNING_RATE, SEED, TARGET_MODULES, load_nf4_base, read_project_inputs
from train_candidate import ACCUMULATION, LORA_ALPHA, LORA_RANK, ORDER_SEED, run_epoch
from training_data import make_training_example

SELECTION_SEED = "20261201-rejection-v2-train"
BROADER_NEGATIVE_INTENTS = ("time", "calendar", "order_status", "taxes")
NEGATIVE_INTENTS = (*SAME_DOMAIN_INTENTS, *BROADER_NEGATIVE_INTENTS)
NEGATIVES_PER_INTENT = 20
SNAPSHOT_STEPS = (60, 85)


def rank(seed, sample_id):
    return hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest(), sample_id


def select_negatives(manifest, source):
    """Pick new OOS training rows and record their pinned source IDs."""
    if len(set(NEGATIVE_INTENTS)) != 8 or set(NEGATIVE_INTENTS).intersection(IN_SCOPE_INTENTS):
        raise ValueError("The rejection quotas must cover eight distinct outside intents")

    prior_ids = set()
    blocked_texts = set()
    for split in manifest["splits"].values():
        for row in split["samples"]:
            sample_id = row["sample_id"]
            origin, index = sample_id.rsplit(":", 1)
            query, source_label = source[origin][int(index)]
            if sample_id in prior_ids or source_label != row["source_intent"]:
                raise ValueError(f"Inconsistent original manifest row: {sample_id}")
            prior_ids.add(sample_id)
            blocked_texts.add(normalize_query(query))
    if len(prior_ids) != 1540:
        raise ValueError("Expected the original 1540-row manifest")

    # Disjointness covers every potential confirmation row, before its quotas are applied.
    blocked_texts.update(normalize_query(query) for query, label in source["train"]
                         if label in IN_SCOPE_INTENTS)
    blocked_texts.update(normalize_query(query) for query, _ in source["oos_test"])
    blocked_texts.update(normalize_query(query) for query, label in source["test"]
                         if label in SAME_DOMAIN_INTENTS)

    pools = {label: [] for label in NEGATIVE_INTENTS}
    for index, (query, label) in enumerate(source["train"]):
        if label in pools:
            pools[label].append((f"train:{index}", query))

    extra, audit = [], []
    for label in NEGATIVE_INTENTS:
        chosen = 0
        for sample_id, query in sorted(pools[label], key=lambda row: rank(SELECTION_SEED, row[0])):
            normalized = normalize_query(query)
            if not normalized or sample_id in prior_ids or normalized in blocked_texts:
                continue
            extra.append((sample_id, query, OUT_OF_SCOPE))
            audit.append({
                "sample_id": sample_id, "source_intent": label, "expected_intent": OUT_OF_SCOPE,
            })
            blocked_texts.add(normalized)
            chosen += 1
            if chosen == NEGATIVES_PER_INTENT:
                break
        if chosen != NEGATIVES_PER_INTENT:
            raise ValueError(f"Only {chosen} eligible negative examples for {label}")
    return extra, audit


def prepare_epoch(tokenizer, protocol, manifest, source):
    initial = list(load_samples(manifest["splits"], source, "train"))
    if len(initial) != 650 or sum(label == OUT_OF_SCOPE for _, _, label in initial) != 100:
        raise ValueError("Expected the original 650 examples including 100 official OOS")
    extra, audit = select_negatives(manifest, source)
    samples = sorted(initial + extra, key=lambda row: rank(ORDER_SEED, row[0]))
    sample_ids = [sample_id for sample_id, _, _ in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Combined training contains a duplicate sample ID")
    eos_id = protocol["decoding"]["eos_token_id"][0]
    encoded = [
        (sample_id, make_training_example(
            tokenizer, protocol["system_prompt"], query, reference,
            eos_id, protocol["sequence_budget"],
        ))
        for sample_id, query, reference in samples
    ]
    windows = [encoded[i:i + ACCUMULATION] for i in range(0, len(encoded), ACCUMULATION)]
    counts = Counter(label for _, _, label in samples)
    budget = {
        "samples": len(samples),
        "supervised_tokens": sum(row.supervised_tokens for _, row in encoded),
        "planned_optimizer_steps": len(windows),
        "tail_sample_ids": [sample_id for sample_id, _ in windows[-1]],
        "tail_supervised_tokens": sum(row.supervised_tokens for _, row in windows[-1]),
        "candidate_order_sha256": hashlib.sha256(
            "".join(f"{sample_id}\n" for sample_id in sample_ids).encode("utf-8")
        ).hexdigest(),
        "label_counts": dict(sorted(counts.items())),
    }
    return windows, budget, audit


def train_with_snapshots(model, windows, work_dir):
    from torch.optim.optimizer import register_optimizer_step_post_hook

    completed = 0
    saved = {}

    def save_after_step(_optimizer, _args, _kwargs):
        nonlocal completed
        completed += 1
        if completed in SNAPSHOT_STEPS:
            adapter = work_dir / f"checkpoint-{completed}" / "adapter"
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            saved[completed] = adapter
            print(f"saved the predeclared adapter at update {completed}", flush=True)

    hook = register_optimizer_step_post_hook(save_after_step)
    try:
        training = run_epoch(model, windows)
    finally:
        hook.remove()
    if completed != training["optimizer_steps"] or set(saved) != set(SNAPSHOT_STEPS):
        raise RuntimeError("Saved checkpoints or completed updates differ from the declared schedule")
    return training, saved


def checkpoint_training(history, step):
    trace = history[:step]
    tokens = sum(row["supervised_tokens"] for row in trace)
    return {
        "optimizer_steps": step,
        "trained_samples": sum(row["samples"] for row in trace),
        "supervised_tokens": tokens,
        "token_weighted_loss_to_checkpoint": math.fsum(
            row["token_weighted_loss"] * row["supervised_tokens"] for row in trace
        ) / tokens,
        "gradient_l2_min": min(row["gradient_l2"] for row in trace),
        "gradient_l2_max": max(row["gradient_l2"] for row in trace),
        "step_history": trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "work-dir", "report"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    if args.report.exists():
        raise FileExistsError(args.report)
    args.work_dir.mkdir(parents=True, exist_ok=False)
    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    windows, budget, audit = prepare_epoch(tokenizer, protocol, manifest, source)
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
    model.peft_config["default"].base_model_name_or_path = protocol["model_id"]
    model.peft_config["default"].revision = protocol["model_revision"]
    print(
        f"epochs=1 samples={budget['samples']} extra_oos={len(audit)} "
        f"supervised_tokens={budget['supervised_tokens']}", flush=True,
    )
    started = datetime.now(UTC).isoformat()
    training, snapshots = train_with_snapshots(model, windows, args.work_dir)
    if (training["trained_samples"], training["supervised_tokens"], training["optimizer_steps"]) != (
        budget["samples"], budget["supervised_tokens"], budget["planned_optimizer_steps"],
    ):
        raise RuntimeError("Executed rejection epoch differs from its preflight budget")
    adapter = args.work_dir / "adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "epochs": 1, "microbatch": 1, "accumulation": ACCUMULATION,
        "rank": LORA_RANK, "alpha": LORA_ALPHA, "lora_dropout": 0.0,
        "init_seed": SEED, "order_seed": ORDER_SEED, "selection_seed": SELECTION_SEED,
        "target_modules": list(TARGET_MODULES), "bias": "none", "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE, "weight_decay": 0.0, "gradient_clip": None,
        "learning_rate_schedule": "constant", "gradient_checkpointing": "nonreentrant",
        "quantization": protocol["quantization"], "sequence_budget": protocol["sequence_budget"],
        "additional_oos_quotas": dict.fromkeys(NEGATIVE_INTENTS, NEGATIVES_PER_INTENT),
        "predeclared_intermediate_checkpoints": list(SNAPSHOT_STEPS),
    }
    provenance = {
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
        "additional_oos_training_samples": audit,
        "runtime": {
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "accelerate", "peft", "bitsandbytes",
            )},
        },
        "training_code_sha256": {name: sha256(PROJECT / name) for name in (
            "train_rejection_candidate.py", "train_candidate.py", "training_data.py",
            "run_qlora_smoke.py", "build_manifest.py",
        )},
    }
    for step, snapshot in snapshots.items():
        write_json(snapshot.parent / "train_summary.json", {
            **provenance,
            "checkpoint_step": step,
            "training": checkpoint_training(training["step_history"], step),
            "adapter_sha256": {name: sha256(snapshot / name) for name in ADAPTER_FILES},
            "adapter_bytes": {name: (snapshot / name).stat().st_size for name in ADAPTER_FILES},
        })
    write_json(args.report, {
        **provenance,
        "checkpoint_step": training["optimizer_steps"],
        "training": training,
        "adapter_sha256": {name: sha256(adapter / name) for name in ADAPTER_FILES},
        "adapter_bytes": {name: (adapter / name).stat().st_size for name in ADAPTER_FILES},
    })
    print(f"wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
