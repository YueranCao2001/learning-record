"""Run the frozen model fallback on the new help-card evaluation panel."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from types import SimpleNamespace

from diagnose_manual_qa_batch import verify_padding
from review_manual_qa_baseline import validate_references
from run_extraction_baseline import MODEL_PROJECT, PROJECT, load_nf4_base, sha256, write_json
from run_manual_qa_baseline import prepare_batches
from run_manual_qa_binding import PADDED_WIDTH, frozen_inputs as read_binding_inputs, hash_prompts, prepare_binding
from run_manual_qa_refusal import RefusalPrefix, TRACE_FIELDS, generate_constrained, generation_files, measure


def binding_generation_files():
    return (
        PROJECT / "run_manual_qa_binding.py", PROJECT / "run_manual_qa_composition.py",
        PROJECT / "diagnose_manual_qa_batch.py", PROJECT / "run_manual_qa_refusal.py",
        PROJECT / "run_manual_qa_baseline.py", *generation_files(),
    )


def frozen_inputs(args, model_path, model_protocol):
    earlier = SimpleNamespace(
        base_protocol=args.base_protocol, base_cases=args.base_cases, refusal_protocol=args.refusal_protocol,
        refusal_cases=args.refusal_cases, composition_protocol=args.composition_protocol, regression=args.regression,
        targeted=args.targeted, passages=args.passages, protocol=args.binding_protocol,
    )
    base, binding_panels, passages, prompts, binding_digests, composition = read_binding_inputs(
        earlier, model_path, model_protocol,
    )
    receipt_path = args.binding_protocol.with_name("run-receipt.json")
    binding = json.loads(receipt_path.read_bytes())
    prior_expected = {
        **binding_digests, "experiment_sha256": sha256(args.binding_protocol),
        "model_id": model_protocol["model_id"], "model_revision": model_protocol["model_revision"],
        "model_metadata_sha256": base["model_metadata_sha256"], "model_protocol_sha256": sha256(model_path),
        "weights_sha256": model_protocol["weights_sha256"], "adapter": None,
        "quantization": model_protocol["quantization"], "decoding": base["decoding"], "retrieval": base["retrieval"],
        "padded_width": PADDED_WIDTH, "padded_sequence_budget": PADDED_WIDTH + base["decoding"]["max_new_tokens"],
        "code_sha256": {path.name: sha256(path) for path in binding_generation_files()},
    }
    if any(binding.get(key) != value for key, value in prior_expected.items()):
        raise ValueError("Previous binding run does not match the frozen model, inputs, or generation method")
    digests = {
        "binding_protocol_sha256": sha256(args.binding_protocol), "binding_run_receipt_sha256": sha256(receipt_path),
        "fresh_cases_sha256": sha256(args.cases), "passages_sha256": binding_digests["passages_sha256"],
        "lookup_table_sha256": sha256(args.protocol.with_name("source-table.json")),
    }
    protocol = json.loads(args.protocol.read_bytes())
    decoding = base["decoding"]
    if (
        any(protocol.get(key) != value for key, value in digests.items()) or protocol["padded_width"] != PADDED_WIDTH
        or decoding["batch_size"] != 8 or decoding["padding_side"] != "left" or decoding["max_new_tokens"] != 160
        or decoding["use_model_defaults"] or base["retrieval"]["top_k"] != 3
        or PADDED_WIDTH + decoding["max_new_tokens"] > base["retrieval"]["sequence_budget"]
    ):
        raise ValueError("Help-card control inputs or generation limits do not match the frozen protocol")
    cases = json.loads(args.cases.read_bytes())["cases"]
    if [row["id"] for row in cases] != [f"h{number:02d}" for number in range(1, 17)]:
        raise ValueError("Expected the 16 frozen help-card case IDs in order")
    validate_references(cases, passages)
    return base, binding_panels, cases, passages, prompts, digests, composition, binding


def prepare_control(tokenizer, panels, cases, passages, base, prompts, composition, binding):
    _, _, old_layout, padder = prepare_binding(tokenizer, panels, passages, base, prompts, composition)
    if old_layout != binding["batch_layout"]:
        raise ValueError("Prior binding prompt tokens or batch layout could not be reconstructed")
    by_mode, manifests = prepare_batches(tokenizer, cases, passages, {**base, "system_prompt": prompts["binding"]})
    rows, manifest = by_mode["retrieval"], manifests["retrieval"]
    ids = [case["id"] for case in cases]
    if [row[0] for row in rows] != ids or any(len(row[2]) > PADDED_WIDTH for row in rows):
        raise ValueError("Fresh control requires the frozen case order and untruncated prompts")
    decoding = base["decoding"]
    size = decoding["batch_size"]
    for offset in range(0, len(rows), size):
        verify_padding(padder, rows[offset:offset + size], decoding["pad_token_id"], PADDED_WIDTH)
    layout = {
        "batches": [ids[offset:offset + size] for offset in range(0, len(ids), size)],
        "prompt_token_sha256": {"control": hash_prompts(rows)},
    }
    return rows, manifest, layout, padder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-protocol", "base-cases", "refusal-protocol", "refusal-cases", "composition-protocol",
                "regression", "targeted", "binding-protocol", "cases", "passages", "protocol", "cache-dir", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    model_path = MODEL_PROJECT / "protocol.json"
    model_protocol = json.loads(model_path.read_bytes())
    base, old_panels, cases, passages, prompts, digests, composition, binding = frozen_inputs(args, model_path, model_protocol)
    decoding = base["decoding"]

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search":
        raise ValueError("Help-card control requires the frozen greedy decoder")
    snapshot = Path(snapshot_download(
        model_protocol["model_id"], revision=model_protocol["model_revision"],
        cache_dir=args.cache_dir, local_files_only=True,
    ))
    metadata = base["model_metadata_sha256"]
    if any(Path(name).name != name or sha256(snapshot / name) != digest for name, digest in metadata.items()):
        raise ValueError("Cached model metadata differs from the frozen context")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id != decoding["pad_token_id"]:
        raise ValueError("Tokenizer pad token differs from the frozen context")
    prefix = RefusalPrefix(tokenizer, config.eos_token_id, decoding["max_new_tokens"])
    if prefix.metadata() != binding["constrained_prefix"]:
        raise ValueError("Tokenized refusal constraint differs from the prior binding run")
    batch, manifest, layout, padder = prepare_control(tokenizer, old_panels, cases, passages, base, prompts, composition, binding)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = load_nf4_base(snapshot, model_protocol).eval()
    torch.cuda.synchronize()
    model_load_seconds = round(time.perf_counter() - started, 3)
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = list(generate_constrained(model, padder, batch, config, decoding, prefix))
    torch.cuda.synchronize()
    seconds = round(time.perf_counter() - started, 3)
    if [row["sample_id"] for row in outputs] != [row[0] for row in batch]:
        raise RuntimeError("Generated case IDs differ from the frozen batch order")

    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "outputs-local.jsonl"
    with raw.open("x", encoding="utf-8", newline="\n") as stream:
        for row in outputs:
            case_id = row["sample_id"]
            trace = {"case_id": case_id, "condition": "control", "panel": "fresh", **manifest[case_id],
                     **{key: row[key] for key in TRACE_FIELDS}}
            stream.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
    measurements = {"control": {"fresh": measure(outputs, manifest, seconds)}}
    receipt = {
        **digests, "experiment_sha256": sha256(args.protocol), "raw_outputs_sha256": sha256(raw),
        "code_sha256": {path.name: sha256(path) for path in (Path(__file__), *binding_generation_files())},
        "source": base["source"], "model_id": model_protocol["model_id"],
        "model_revision": model_protocol["model_revision"], "model_metadata_sha256": metadata,
        "model_protocol_sha256": sha256(model_path), "weights_sha256": model_protocol["weights_sha256"],
        "adapter": None, "quantization": model_protocol["quantization"], "decoding": decoding,
        "retrieval": base["retrieval"], "constrained_prefix": prefix.metadata(),
        "padded_width": PADDED_WIDTH, "padded_sequence_budget": PADDED_WIDTH + decoding["max_new_tokens"],
        "binding_system_prompt_sha256": hashlib.sha256(prompts["binding"].encode("utf-8")).hexdigest(),
        "binding_prompt_layout_replayed": True, "batch_layout": {"fresh": layout},
        "runtime": {
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub",
            )},
            "model_load_seconds": model_load_seconds,
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        },
        "measurements": measurements,
    }
    write_json(args.output / "run-receipt.json", receipt)
    print(json.dumps(measurements), flush=True)


if __name__ == "__main__":
    main()
