"""Compare the frozen refusal prompt and constraint at a matched batch width."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from types import SimpleNamespace

from diagnose_manual_qa_batch import left_padded_to, verify_padding
from review_manual_qa_baseline import validate_references
from run_extraction_baseline import MODEL_PROJECT, PROJECT, generate_replies, load_nf4_base, sha256, write_json
from run_manual_qa_refusal import (
    RefusalPrefix, TRACE_FIELDS, frozen_experiment as read_refusal_experiment,
    generate_constrained, generation_files, measure, prepare_comparison,
)


CONDITIONS = ("template", "constrained", "combined")
PANELS = ("regression", "targeted")
PADDED_WIDTH = 864


def frozen_inputs(args, model_path, model_protocol):
    refusal_args = SimpleNamespace(
        base_protocol=args.base_protocol, cases=args.base_cases, fresh=args.regression,
        passages=args.passages, protocol=args.refusal_protocol,
    )
    base, previous_panels, passages, suffix, refusal_hashes = read_refusal_experiment(
        refusal_args, model_path, model_protocol,
    )
    prior_path = args.refusal_protocol.with_name("run-receipt.json")
    prior = json.loads(prior_path.read_bytes())
    refusal_code = {path.name: sha256(path) for path in (
        PROJECT / "run_manual_qa_refusal.py", PROJECT / "run_manual_qa_baseline.py", *generation_files(),
    )}
    if (
        any(prior.get(key) != digest for key, digest in refusal_hashes.items())
        or prior["experiment_sha256"] != sha256(args.refusal_protocol)
        or prior["code_sha256"] != refusal_code
        or prior["decoding"] != base["decoding"]
        or prior["model_revision"] != model_protocol["model_revision"]
        or prior["weights_sha256"] != model_protocol["weights_sha256"]
        or prior["adapter"] is not None
    ):
        raise ValueError("The prior refusal run does not match the frozen model, inputs, or code")
    digests = {
        "base_protocol_sha256": refusal_hashes["base_protocol_sha256"],
        "base_cases_sha256": refusal_hashes["base_cases_sha256"],
        "refusal_protocol_sha256": sha256(args.refusal_protocol),
        "regression_cases_sha256": refusal_hashes["fresh_cases_sha256"],
        "targeted_cases_sha256": sha256(args.targeted),
        "passages_sha256": refusal_hashes["passages_sha256"],
        "prior_run_receipt_sha256": sha256(prior_path),
    }
    protocol = json.loads(args.protocol.read_bytes())
    if any(protocol.get(key) != value for key, value in digests.items()):
        raise ValueError("Composition input differs from the frozen protocol")
    if protocol["padded_width"] != PADDED_WIDTH:
        raise ValueError("Composition requires the frozen left padding width")
    decoding = base["decoding"]
    if (
        decoding["padding_side"] != "left" or decoding["batch_size"] != 8
        or PADDED_WIDTH + decoding["max_new_tokens"] > base["retrieval"]["sequence_budget"]
    ):
        raise ValueError("The requested width and batch size must fit the frozen token budget")
    panels = {
        "regression": previous_panels["fresh"],
        "targeted": json.loads(args.targeted.read_bytes())["cases"],
    }
    if protocol["panels"] != {name: len(panels[name]) for name in PANELS}:
        raise ValueError("Case counts differ from the frozen panels")
    for panel, prefix in (("regression", "f"), ("targeted", "g")):
        if [row["id"] for row in panels[panel]] != [f"{prefix}{number:02d}" for number in range(1, 17)]:
            raise ValueError("Expected the frozen 16 case IDs in each panel's order")
    validate_references(panels["targeted"], passages)
    return base, panels, passages, suffix, digests, prior


def prepare_matched(tokenizer, panels, passages, baseline, suffix):
    # Use the prior experiment to enforce the same retrieval and prompt contract.
    prior_keys = {"regression": "archived", "targeted": "fresh"}
    prepared, prior_manifests = prepare_comparison(
        tokenizer, {prior_keys[name]: panels[name] for name in PANELS}, passages, baseline, suffix,
    )
    comparisons = {}
    manifests = {}
    layout = {}
    padder = left_padded_to(tokenizer, PADDED_WIDTH)
    decoding = baseline["decoding"]
    size = decoding["batch_size"]
    for panel in PANELS:
        previous = prepared[prior_keys[panel]]
        arms = {
            "template": previous["template"], "constrained": previous["constrained"],
            "combined": previous["template"],
        }
        if arms["template"] != arms["combined"] or arms["constrained"] != previous["original"]:
            raise RuntimeError("The frozen prompt pairing changed")
        ids = [row["id"] for row in panels[panel]]
        for rows in arms.values():
            if [row[0] for row in rows] != ids or any(len(row[2]) > PADDED_WIDTH for row in rows):
                raise ValueError("Each condition requires identical case order and an untruncated prompt")
            for offset in range(0, len(rows), size):
                verify_padding(padder, rows[offset:offset + size], decoding["pad_token_id"], PADDED_WIDTH)
        comparisons[panel] = arms
        manifests[panel] = prior_manifests[prior_keys[panel]]
        layout[panel] = {
            "batches": [ids[offset:offset + size] for offset in range(0, len(ids), size)],
            "prompt_token_sha256": {
                condition: hashlib.sha256(json.dumps(
                    [row[2] for row in rows], separators=(",", ":"),
                ).encode("utf-8")).hexdigest()
                for condition, rows in arms.items()
            },
        }
    return comparisons, manifests, layout, padder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-protocol", "base-cases", "refusal-protocol", "regression", "targeted",
                "passages", "protocol", "cache-dir", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    model_path = MODEL_PROJECT / "protocol.json"
    model_protocol = json.loads(model_path.read_bytes())
    base, panels, passages, suffix, digests, prior = frozen_inputs(args, model_path, model_protocol)
    decoding = base["decoding"]

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig

    config = GenerationConfig(**{
        key: value for key, value in decoding.items() if key not in {"batch_size", "padding_side", "use_model_defaults"}
    })
    if config.get_generation_mode().value != "greedy_search":
        raise ValueError("Composition requires the frozen greedy decoder")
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
    comparisons, manifests, layout, padder = prepare_matched(tokenizer, panels, passages, base, suffix)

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
                batch = comparisons[panel][condition]
                torch.cuda.synchronize()
                started = time.perf_counter()
                outputs = list(
                    generate_replies(model, padder, batch, config, decoding)
                    if condition == "template" else
                    generate_constrained(model, padder, batch, config, decoding, prefix)
                )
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
    receipt = {
        **digests, "experiment_sha256": sha256(args.protocol), "raw_outputs_sha256": sha256(output),
        "code_sha256": {path.name: sha256(path) for path in (
            Path(__file__), PROJECT / "diagnose_manual_qa_batch.py",
            PROJECT / "run_manual_qa_refusal.py", PROJECT / "run_manual_qa_baseline.py", *generation_files(),
        )},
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
