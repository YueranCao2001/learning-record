"""Compare two saved smoke runs and isolate the adapter's effect on answer NLL."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import load_samples, sha256, write_json
from run_qlora_smoke import load_nf4_base, read_project_inputs
from training_data import make_training_example


def inspect_repeat(first, repeated, first_adapter, repeat_adapter):
    for run, adapter in ((first, first_adapter), (repeated, repeat_adapter)):
        actual = {name: sha256(adapter / name) for name in ADAPTER_FILES}
        if actual != run["adapter_sha256"] or not run["reload"]["exact_match"]:
            raise ValueError("Smoke artifact hashes or reload evidence differ from the report")
    for field in ("manifest_sha256", "protocol_sha256", "training_code_sha256", "runtime"):
        if first[field] != repeated[field]:
            raise ValueError(f"Repeat uses a different {field}")
    first_train, repeat_train = first["training"], repeated["training"]
    first_rows, repeat_rows = first_train["microbatches"], repeat_train["microbatches"]
    if first_train["training_pid"] == repeat_train["training_pid"]:
        raise ValueError("Repeat should be produced by an independent process")
    if [row["sample_id"] for row in first_rows] != [row["sample_id"] for row in repeat_rows]:
        raise ValueError("Repeated run has a different training order")
    first_config = json.loads((first_adapter / "adapter_config.json").read_bytes())
    repeat_config = json.loads((repeat_adapter / "adapter_config.json").read_bytes())
    differing_fields = sorted(
        key for key in first_config.keys() | repeat_config.keys()
        if first_config.get(key) != repeat_config.get(key)
    )
    for config in (first_config, repeat_config):
        config["target_modules"] = sorted(config["target_modules"])
    return {
        "original_training_pid": first_train["training_pid"],
        "repeat_training_pid": repeat_train["training_pid"],
        "repeat_reload_pid": repeated["reload"]["pid"],
        "original_adapter_sha256": first["adapter_sha256"],
        "repeat_adapter_sha256": repeated["adapter_sha256"],
        "weights_byte_identical": (
            first["adapter_sha256"]["adapter_model.safetensors"]
            == repeated["adapter_sha256"]["adapter_model.safetensors"]
        ),
        "config_byte_identical": (
            first["adapter_sha256"]["adapter_config.json"]
            == repeated["adapter_sha256"]["adapter_config.json"]
        ),
        "config_differing_fields": differing_fields,
        "config_equal_after_sorting_target_modules": first_config == repeat_config,
        "microbatches_identical": first_rows == repeat_rows,
        "gradient_l2_identical": first_train["lora_gradient_l2"] == repeat_train["lora_gradient_l2"],
        "reload_probes_identical": first["reload"]["probes"] == repeated["reload"]["probes"],
    }


def score_answers(model, examples):
    import torch
    from torch.nn.functional import cross_entropy

    scored = []
    with torch.inference_mode():
        for example in examples:
            input_ids = torch.tensor([example.input_ids], device=model.device)
            labels = torch.tensor([example.labels], device=model.device)
            output = model(
                input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                labels=labels, use_cache=False, logits_to_keep=0,
            )
            targets = labels[:, 1:]
            keep = targets != -100
            token_losses = cross_entropy(
                output.logits[:, :-1][keep].float(), targets[keep], reduction="none",
            )
            if token_losses.numel() != example.supervised_tokens or not torch.isfinite(token_losses).all():
                raise RuntimeError("Invalid shifted supervision or per-token NLL")
            if not torch.allclose(token_losses.mean(), output.loss.float(), rtol=1e-6, atol=2e-6):
                raise RuntimeError("Independent shifted NLL differs from the model causal loss")
            scored.append(token_losses.tolist())
    return scored


def paired_answers(model, tokenizer, protocol, manifest, source, smoke):
    known = {
        sample_id: (query, intent)
        for split in ("train", "validation")
        for sample_id, query, intent in load_samples(manifest["splits"], source, split)
    }
    requests = [
        (row["sample_id"], "training_reference", row["expected_intent"])
        for row in smoke["training"]["microbatches"]
    ]
    for row in smoke["reload"]["probes"]:
        requests.append((row["sample_id"], "validation_reference", row["expected_intent"]))
        if not row["task_correct"] and row["format_valid"]:
            requests.append((row["sample_id"], "validation_greedy_label", row["predicted_intent"]))
    examples = []
    for sample_id, role, answer in requests:
        query, reference = known[sample_id]
        if role != "validation_greedy_label" and answer != reference:
            raise ValueError(f"Audit reference changed for {sample_id}")
        examples.append(make_training_example(
            tokenizer, protocol["system_prompt"], query, answer,
            protocol["decoding"]["eos_token_id"][0], protocol["sequence_budget"],
        ))

    status = model.get_model_status()
    if model.training or status.enabled is not True or status.merged_adapters:
        raise RuntimeError("The comparison requires an enabled, unmerged adapter in eval mode")
    with model.disable_adapter():
        if model.get_model_status().enabled is not False:
            raise RuntimeError("The adapter did not disable")
        without = score_answers(model, examples)
    if model.get_model_status().enabled is not True:
        raise RuntimeError("The adapter did not re-enable")
    with_adapter = score_answers(model, examples)
    rows = []
    for (sample_id, role, answer), a, b in zip(requests, without, with_adapter, strict=True):
        rows.append({
            "sample_id": sample_id, "role": role, "scored_intent": answer,
            "supervised_tokens": len(a), "base_token_nll": a, "adapter_token_nll": b,
            "base_mean_nll": math.fsum(a) / len(a), "adapter_mean_nll": math.fsum(b) / len(b),
        })
    return rows


def summarize_reference(rows):
    count = sum(row["supervised_tokens"] for row in rows)
    return {
        "samples": len(rows),
        "supervised_tokens": count,
        "base_mean_nll": math.fsum(loss for row in rows for loss in row["base_token_nll"]) / count,
        "adapter_mean_nll": math.fsum(loss for row in rows for loss in row["adapter_token_nll"]) / count,
        "rows_improved": sum(row["adapter_mean_nll"] < row["base_mean_nll"] for row in rows),
    }


def check_epoch_order(tokenizer, protocol, manifest, source):
    records = []
    for sample_id, query, intent in load_samples(manifest["splits"], source, "train"):
        example = make_training_example(
            tokenizer, protocol["system_prompt"], query, intent,
            protocol["decoding"]["eos_token_id"][0], protocol["sequence_budget"],
        )
        records.append((sample_id, intent, example.supervised_tokens))
    seed = "20261202"
    order = sorted(records, key=lambda item: hashlib.sha256(f"{seed}:{item[0]}".encode()).digest())
    width = 8
    def full_single_label_windows(samples):
        return sum(
            len({sample[1] for sample in samples[start:start + width]}) == 1
            for start in range(0, len(samples) - width + 1, width)
        )
    tail_size = len(order) % width
    tail = order[-tail_size:] if tail_size else []
    return {
        "order_rule": "SHA-256(20261202:sample_id) ascending",
        "candidate_order_sha256": hashlib.sha256(
            "".join(f"{row[0]}\n" for row in order).encode()
        ).hexdigest(),
        "samples": len(records), "supervised_tokens": sum(row[2] for row in records),
        "full_windows": len(order) // width, "tail_samples": tail_size,
        "planned_optimizer_steps": math.ceil(len(order) / width),
        "manifest_order_single_label_full_windows": full_single_label_windows(records),
        "candidate_order_single_label_full_windows": full_single_label_windows(order),
        "candidate_tail_sample_ids": [row[0] for row in tail],
        "candidate_tail_supervised_tokens": sum(row[2] for row in tail),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "cache-dir", "first-report", "repeat-report", "adapter", "repeat-adapter", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    first = json.loads(args.first_report.read_bytes())
    repeated = json.loads(args.repeat_report.read_bytes())
    repeat = inspect_repeat(first, repeated, args.adapter, args.repeat_adapter)
    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)

    from peft import PeftModel

    base = load_nf4_base(snapshot, protocol)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True, is_trainable=False).eval()
    rows = paired_answers(model, tokenizer, protocol, manifest, source, first)
    write_json(args.output, {
        "smoke_report_sha256": sha256(args.first_report),
        "repeat_report_sha256": sha256(args.repeat_report),
        "audit_code_sha256": sha256(Path(__file__).resolve()),
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "repeat": repeat,
        "paired_teacher_forcing": {
            "scoring": "BF16 forward, FP32 cross-entropy on shifted assistant JSON and EOS targets",
            "training": summarize_reference([row for row in rows if row["role"] == "training_reference"]),
            "validation_probes": summarize_reference([row for row in rows if row["role"] == "validation_reference"]),
            "rows": rows,
        },
        "candidate_epoch_preflight": check_epoch_order(tokenizer, protocol, manifest, source),
    })
    print(f"wrote audit with {len(rows)} paired answers to {args.output}", flush=True)


if __name__ == "__main__":
    main()
