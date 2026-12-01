"""Replay the frozen base and candidate on the locked fixed and same-domain tests."""

import argparse
import json
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from build_manifest import SAME_DOMAIN_INTENTS
from evaluate_candidate import BASELINE_DIR, check_provenance, runtime_details
from judge import IN_SCOPE_INTENTS, OUT_OF_SCOPE
from reload_qlora_smoke import ADAPTER_FILES
from run_baseline import PROJECT, generate_replies, load_samples, sha256, write_json
from run_qlora_smoke import load_nf4_base, read_project_inputs

CANDIDATE_DIR = PROJECT / "results" / "2026-12-01" / "candidate"
SLICES = ("test", "same_domain_oos")


def fixed_samples(manifest, source, name):
    rows = manifest["splits"][name]
    if len(rows["samples"]) != rows["count"]:
        raise ValueError(f"Frozen manifest count differs for {name}")
    for item in rows["samples"]:
        sample_id = item["sample_id"]
        source_split, index = sample_id.rsplit(":", 1)
        if not index.isdecimal() or source_split not in ("test", "oos_test"):
            raise ValueError(f"Invalid fixed source ID: {sample_id}")
        query, source_intent = source[source_split][int(index)]
        if name == "same_domain_oos":
            if source_split != "test" or source_intent not in SAME_DOMAIN_INTENTS:
                raise ValueError(f"Invalid same-domain source label for {sample_id}")
            expected = OUT_OF_SCOPE
        elif source_split == "oos_test" and source_intent == "oos":
            expected = OUT_OF_SCOPE
        elif source_split == "test" and source_intent in IN_SCOPE_INTENTS:
            expected = source_intent
        else:
            raise ValueError(f"Unexpected source label for fixed sample {sample_id}")
        if expected != item["expected_intent"] or source_intent != item["source_intent"]:
            raise ValueError(f"Frozen reference differs from source at {sample_id}")
        yield sample_id, query, expected


def encode(tokenizer, protocol, samples):
    inputs = []
    for sample_id, query, expected in samples:
        messages = [
            {"role": "system", "content": protocol["system_prompt"]},
            {"role": "user", "content": query},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(prompt) + protocol["decoding"]["max_new_tokens"] > protocol["sequence_budget"]:
            raise ValueError(f"Frozen prompt exceeds the sequence budget: {sample_id}")
        inputs.append((sample_id, expected, prompt))
    return inputs


def verify_validation_batch(model, tokenizer, inputs, config, decoding, archived):
    rows = list(generate_replies(model, tokenizer, inputs, config, decoding))
    fields = ("sample_id", "expected_intent", "raw_reply", "prompt_tokens", "reply_tokens",
              "stop_reason", "finish_token_id")
    trace = [[row[field] for field in fields] for row in rows]
    expected = [[row[field] for field in fields] for row in archived]
    if trace != expected:
        raise RuntimeError("The validation control batch did not reproduce its archived outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache-dir", "adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    filenames = ("fixed-paired.jsonl", "eval_summary.json")
    destinations = [args.output / name for name in filenames]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Fixed test archives already exist")

    import torch
    from peft import PeftModel
    from transformers import GenerationConfig

    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(args.source, args.cache_dir)
    expected = {
        "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
        "manifest_sha256": sha256(PROJECT / "data_manifest.json"),
        "protocol_sha256": sha256(PROJECT / "protocol.json"),
    }
    training = CANDIDATE_DIR / "train_summary.json"
    validation = CANDIDATE_DIR / "candidate-dev-summary.json"
    candidate_summary = json.loads(validation.read_bytes())
    base_summary = json.loads((BASELINE_DIR / "baseline-dev-summary.json").read_bytes())
    adapter_hashes = {name: sha256(args.adapter / name) for name in ADAPTER_FILES}
    scoring_hashes = {field: sha256(PROJECT / name) for field, name in {
        "judge_sha256": "judge.py", "evaluate_sha256": "evaluate.py",
        "baseline_runner_sha256": "run_baseline.py",
    }.items()}
    check_provenance("Frozen training", json.loads(training.read_bytes()), {
        **expected, "adapter_sha256": adapter_hashes,
    })
    check_provenance("Frozen candidate validation", candidate_summary, {
        **expected, **scoring_hashes, "train_summary_sha256": sha256(training),
        "adapter_sha256": adapter_hashes, "split": "validation", "generation_mode": "greedy_search",
    })
    check_provenance("Frozen base validation", base_summary, {
        **expected, **scoring_hashes, "split": "validation", "generation_mode": "greedy_search",
    })
    check_provenance("Frozen adapter metadata", json.loads((args.adapter / "adapter_config.json").read_bytes()), {
        "base_model_name_or_path": protocol["model_id"], "revision": protocol["model_revision"],
    })
    runtime = runtime_details(torch)
    check_provenance("Fixed inference runtime", runtime, base_summary["runtime"])
    decoding = protocol["decoding"]
    config = GenerationConfig(**{
        key: value for key, value in decoding.items()
        if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        raise ValueError("Fixed tests require the locked greedy configuration")
    width = decoding["batch_size"]
    archived_checks = {}
    for condition, filename, digest in (
        ("baseline", BASELINE_DIR / "baseline-dev.jsonl", base_summary["predictions_sha256"]),
        ("candidate", CANDIDATE_DIR / "candidate-dev.jsonl", candidate_summary["candidate_predictions_sha256"]),
    ):
        if sha256(filename) != digest:
            raise ValueError(f"Archived {condition} predictions do not match their fingerprint")
        with filename.open(encoding="utf-8") as file:
            archived_checks[condition] = [json.loads(line) for line in islice(file, width)]
    control_inputs = encode(tokenizer, protocol, islice(
        load_samples(manifest["splits"], source, "validation"), width,
    ))

    torch.cuda.reset_peak_memory_stats()
    model = PeftModel.from_pretrained(
        load_nf4_base(snapshot, protocol), args.adapter, local_files_only=True, is_trainable=False,
    ).eval()
    status = model.get_model_status()
    if model.training or status.enabled is not True or status.merged_adapters:
        raise RuntimeError("The fixed run needs an enabled, unmerged adapter in eval mode")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("The fixed run requires all base and adapter parameters frozen")

    with torch.inference_mode():
        with model.disable_adapter():
            if model.get_model_status().enabled is not False:
                raise RuntimeError("Unexpected adapter state for baseline control")
            verify_validation_batch(model, tokenizer, control_inputs, config, decoding, archived_checks["baseline"])
        if model.get_model_status().enabled is not True:
            raise RuntimeError("Unexpected adapter state for candidate control")
        verify_validation_batch(model, tokenizer, control_inputs, config, decoding, archived_checks["candidate"])
    print("both validation control batches matched", flush=True)

    inputs = {name: encode(tokenizer, protocol, fixed_samples(manifest, source, name)) for name in SLICES}
    split_by_id = {sample_id: name for name in SLICES for sample_id, _, _ in inputs[name]}
    if len(split_by_id) != sum(map(len, inputs.values())):
        raise ValueError("Duplicate sample IDs across fixed evaluation slices")
    started = datetime.now(UTC).isoformat()
    rows, seconds = {}, {}
    with torch.inference_mode():
        for condition in ("baseline", "candidate"):
            enabled = condition == "candidate"
            with nullcontext() if enabled else model.disable_adapter():
                if model.get_model_status().enabled is not enabled:
                    raise RuntimeError(f"Unexpected adapter state for {condition}")
                rows[condition], seconds[condition] = [], {}
                for name in SLICES:
                    torch.cuda.synchronize()
                    clock = time.perf_counter()
                    print(f"{condition} {name}: {len(inputs[name])} samples", flush=True)
                    rows[condition].extend(generate_replies(model, tokenizer, inputs[name], config, decoding))
                    torch.cuda.synchronize()
                    seconds[condition][name] = round(time.perf_counter() - clock, 3)

    from fixed_eval_metrics import build_fixed_report

    paired_rows, metrics = build_fixed_report(rows["baseline"], rows["candidate"], split_by_id)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fixed-", dir=args.output) as temporary:
        paired_file = Path(temporary) / filenames[0]
        summary_file = Path(temporary) / filenames[1]
        paired_file.write_text(
            "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in paired_rows),
            encoding="utf-8", newline="\n",
        )
        write_json(summary_file, {
            **expected, **scoring_hashes, "started_utc": started,
            "adapter_sha256": adapter_hashes,
            "generation_mode": config.get_generation_mode().value,
            "validation_control_per_condition": len(control_inputs),
            "candidate_validation_sha256": sha256(validation),
            "train_summary_sha256": sha256(training),
            "runner_sha256": sha256(Path(__file__).resolve()),
            "metrics_code_sha256": sha256(PROJECT / "fixed_eval_metrics.py"),
            "paired_predictions_sha256": sha256(paired_file), "runtime": runtime,
            "generation_seconds": seconds,
            "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            **metrics,
        })
        if any(path.exists() for path in destinations):
            raise FileExistsError("Fixed test archives appeared while inference was running")
        paired_file.replace(destinations[0])
        summary_file.replace(destinations[1])
    print(f"archived {len(paired_rows)} locked pairs at {args.output}", flush=True)


if __name__ == "__main__":
    main()
