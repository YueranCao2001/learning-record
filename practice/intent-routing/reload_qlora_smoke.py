"""Reload a QLoRA adapter in a standalone process and replay frozen probes."""

import argparse
import json
import os
from pathlib import Path

from run_baseline import load_samples, sha256, write_json
from run_qlora_smoke import load_nf4_base, read_project_inputs, run_probes


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache-dir", "adapter", "request", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    request = json.loads(args.request.read_bytes())
    adapter_hashes = {name: sha256(args.adapter / name) for name in ADAPTER_FILES}
    if adapter_hashes != request["adapter_sha256"]:
        raise ValueError("Saved adapter files differ from the hashes recorded by training")

    protocol, manifest, source, snapshot, tokenizer = read_project_inputs(
        args.source, args.cache_dir,
    )
    config = json.loads((args.adapter / "adapter_config.json").read_bytes())
    if (config["base_model_name_or_path"], config["revision"]) != (
        protocol["model_id"], protocol["model_revision"],
    ):
        raise ValueError("Saved adapter does not declare the frozen base model and revision")

    validation = {
        sample[0]: sample for sample in load_samples(manifest["splits"], source, "validation")
    }
    probe_ids = request["probe_sample_ids"]
    if not probe_ids or len(set(probe_ids)) != len(probe_ids):
        raise ValueError("Reload requires a nonempty list of unique validation probe IDs")
    if any(sample_id not in validation for sample_id in probe_ids):
        raise ValueError("Reload probe IDs must exist in the frozen validation manifest")
    probes = [validation[sample_id] for sample_id in probe_ids]

    from peft import PeftModel

    base = load_nf4_base(snapshot, protocol)
    model = PeftModel.from_pretrained(
        base, args.adapter, local_files_only=True, is_trainable=False,
    ).eval()
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if model.training or trainable_parameters:
        raise RuntimeError("Reload must use a frozen adapter in evaluation mode")

    rows = run_probes(model, tokenizer, probes, protocol)
    exact_match = rows == request["in_process_probes"]
    valid_count = sum(row["format_valid"] for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "pid": os.getpid(),
        "model_id": protocol["model_id"],
        "model_revision": protocol["model_revision"],
        "mode": "eval",
        "trainable_parameters": trainable_parameters,
        "generation_mode": "greedy_search",
        "adapter_sha256": adapter_hashes,
        "probe_sample_ids": probe_ids,
        "format_valid_probes": valid_count,
        "exact_match": exact_match,
        "probes": rows,
    })
    if not exact_match or valid_count != len(probes):
        raise RuntimeError(f"Reload failed probe validation. Inspect {args.output}")


if __name__ == "__main__":
    main()
