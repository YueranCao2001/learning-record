"""Compare concise answers and category binding under a fixed refusal policy."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from types import SimpleNamespace

from diagnose_manual_qa_batch import left_padded_to, verify_padding
from review_manual_qa_baseline import validate_references
from run_extraction_baseline import MODEL_PROJECT, PROJECT, load_nf4_base, sha256, write_json
from run_manual_qa_baseline import prepare_batches
from run_manual_qa_composition import PADDED_WIDTH, frozen_inputs as read_composition_inputs
from run_manual_qa_refusal import RefusalPrefix, TRACE_FIELDS, generate_constrained, generation_files, measure


CONDITIONS = ("direct", "concise", "binding")
PANELS = ("regression", "targeted")


def frozen_inputs(args, model_path, model_protocol):
    earlier_args = SimpleNamespace(
        base_protocol=args.base_protocol, base_cases=args.base_cases, refusal_protocol=args.refusal_protocol,
        regression=args.refusal_cases, targeted=args.regression, passages=args.passages,
        protocol=args.composition_protocol,
    )
    base, earlier_panels, passages, original_suffix, earlier, _ = read_composition_inputs(
        earlier_args, model_path, model_protocol,
    )
    prior_path = args.composition_protocol.with_name("run-receipt.json")
    prior = json.loads(prior_path.read_bytes())
    code = {path.name: sha256(path) for path in (
        PROJECT / "run_manual_qa_composition.py", PROJECT / "diagnose_manual_qa_batch.py",
        PROJECT / "run_manual_qa_refusal.py", PROJECT / "run_manual_qa_baseline.py", *generation_files(),
    )}
    if (
        any(prior.get(key) != value for key, value in earlier.items())
        or prior["experiment_sha256"] != sha256(args.composition_protocol)
        or prior["code_sha256"] != code
        or prior["decoding"] != base["decoding"]
        or prior["model_revision"] != model_protocol["model_revision"]
        or prior["weights_sha256"] != model_protocol["weights_sha256"]
        or prior["adapter"] is not None or prior["padded_width"] != PADDED_WIDTH
    ):
        raise ValueError("Prior composition did not use the frozen inputs, code, or model")
    digests = {
        "base_protocol_sha256": earlier["base_protocol_sha256"],
        "base_cases_sha256": earlier["base_cases_sha256"],
        "refusal_protocol_sha256": earlier["refusal_protocol_sha256"],
        "refusal_cases_sha256": earlier["regression_cases_sha256"],
        "composition_protocol_sha256": sha256(args.composition_protocol),
        "regression_cases_sha256": earlier["targeted_cases_sha256"],
        "targeted_cases_sha256": sha256(args.targeted),
        "passages_sha256": earlier["passages_sha256"],
        "prior_run_receipt_sha256": sha256(prior_path),
    }
    protocol = json.loads(args.protocol.read_bytes())
    if any(protocol.get(key) != value for key, value in digests.items()):
        raise ValueError("Binding run inputs differ from the frozen protocol")
    if protocol["padded_width"] != PADDED_WIDTH:
        raise ValueError("Binding requires the previous fixed left padding width")
    panels = {
        "regression": earlier_panels["targeted"],
        "targeted": json.loads(args.targeted.read_bytes())["cases"],
    }
    if protocol["panels"] != {name: len(panels[name]) for name in PANELS}:
        raise ValueError("Case counts differ from the frozen panels")
    for panel, prefix, count in (("regression", "g", 16), ("targeted", "b", 12)):
        if [row["id"] for row in panels[panel]] != [f"{prefix}{number:02d}" for number in range(1, count + 1)]:
            raise ValueError("Expected each panel's frozen case IDs in their original order")
    validate_references(panels["targeted"], passages)
    direct = f"{base['system_prompt']}\n{original_suffix}"
    concise, binding = (protocol[key] for key in ("concise_suffix", "binding_suffix"))
    if any(not isinstance(suffix, str) or not suffix.startswith("\n") or not suffix.strip()
           for suffix in (concise, binding)):
        raise ValueError("Each frozen prompt suffix must specify its leading newline")
    prompts = {"direct": direct, "concise": direct + concise, "binding": direct + concise + binding}
    return base, panels, passages, prompts, digests, prior


def hash_prompts(rows):
    data = json.dumps([row[2] for row in rows], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def prepare_binding(tokenizer, panels, passages, base, prompts, prior):
    batches, manifests, layout = {}, {}, {}
    padder = left_padded_to(tokenizer, PADDED_WIDTH)
    decoding = base["decoding"]
    size = decoding["batch_size"]
    for panel, cases in panels.items():
        named = {}
        committed_manifest = None
        ids = [case["id"] for case in cases]
        for condition, prompt in prompts.items():
            batches_by_mode, manifests_by_mode = prepare_batches(
                tokenizer, cases, passages, {**base, "system_prompt": prompt},
            )
            rows, manifest = batches_by_mode["retrieval"], manifests_by_mode["retrieval"]
            if [row[0] for row in rows] != ids or any(len(row[2]) > PADDED_WIDTH for row in rows):
                raise ValueError("Every condition requires identical case order and an untruncated prompt")
            if committed_manifest is None:
                committed_manifest = manifest
            elif committed_manifest != manifest:
                raise ValueError("Retrieval changed after modifying the system prompt")
            for offset in range(0, len(rows), size):
                verify_padding(padder, rows[offset:offset + size], decoding["pad_token_id"], PADDED_WIDTH)
            named[condition] = rows
        batches[panel], manifests[panel] = named, committed_manifest
        layout[panel] = {
            "batches": [ids[offset:offset + size] for offset in range(0, len(ids), size)],
            "prompt_token_sha256": {condition: hash_prompts(rows) for condition, rows in named.items()},
        }
    old_layout = prior["batch_layout"]["targeted"]
    new_layout = layout["regression"]
    if (
        new_layout["batches"] != old_layout["batches"]
        or new_layout["prompt_token_sha256"]["direct"] != old_layout["prompt_token_sha256"]["combined"]
    ):
        raise ValueError("Direct regression inputs differ from the previous combined inputs")
    return batches, manifests, layout, padder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-protocol", "base-cases", "refusal-protocol", "refusal-cases", "composition-protocol",
                "regression", "targeted", "passages", "protocol", "cache-dir", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    model_path = MODEL_PROJECT / "protocol.json"
    model_protocol = json.loads(model_path.read_bytes())
    base, panels, passages, prompts, digests, prior = frozen_inputs(args, model_path, model_protocol)
    decoding = base["decoding"]

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search":
        raise ValueError("Binding requires the frozen greedy decoder")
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
    if prefix.metadata() != prior["constrained_prefix"]:
        raise ValueError("Tokenized refusal constraint differs from the prior run")
    batches, manifests, layout, padder = prepare_binding(tokenizer, panels, passages, base, prompts, prior)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = load_nf4_base(snapshot, model_protocol).eval()
    torch.cuda.synchronize()
    model_load_seconds = round(time.perf_counter() - started, 3)
    results = []
    measurements = {condition: {} for condition in CONDITIONS}
    with torch.inference_mode():
        for condition in CONDITIONS:
            for panel in PANELS:
                batch = batches[panel][condition]
                torch.cuda.synchronize()
                started = time.perf_counter()
                outputs = list(generate_constrained(model, padder, batch, config, decoding, prefix))
                torch.cuda.synchronize()
                seconds = round(time.perf_counter() - started, 3)
                if [row["sample_id"] for row in outputs] != [row[0] for row in batch]:
                    raise RuntimeError("Generated case IDs differ from the frozen batch order")
                manifest = manifests[panel]
                for output in outputs:
                    case_id = output["sample_id"]
                    results.append({
                        "case_id": case_id, "condition": condition, "panel": panel, **manifest[case_id],
                        **{key: output[key] for key in TRACE_FIELDS},
                    })
                measurements[condition][panel] = measure(outputs, manifest, seconds)

    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "outputs-local.jsonl"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    paths = (
        Path(__file__), PROJECT / "run_manual_qa_composition.py", PROJECT / "diagnose_manual_qa_batch.py",
        PROJECT / "run_manual_qa_refusal.py", PROJECT / "run_manual_qa_baseline.py", *generation_files(),
    )
    receipt = {
        **digests, "experiment_sha256": sha256(args.protocol), "raw_outputs_sha256": sha256(output),
        "code_sha256": {path.name: sha256(path) for path in paths},
        "source": base["source"], "model_id": model_protocol["model_id"],
        "model_revision": model_protocol["model_revision"], "model_metadata_sha256": metadata,
        "model_protocol_sha256": sha256(model_path), "weights_sha256": model_protocol["weights_sha256"],
        "adapter": None, "quantization": model_protocol["quantization"], "decoding": decoding,
        "retrieval": base["retrieval"], "constrained_prefix": prefix.metadata(),
        "padded_width": PADDED_WIDTH, "padded_sequence_budget": PADDED_WIDTH + decoding["max_new_tokens"],
        "batch_layout": layout,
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
