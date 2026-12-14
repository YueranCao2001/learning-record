"""Measure saved LoRA weight increments on CPU, independently of development scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors.torch import load_file
import torch

from run_lr_study import ARCHIVE, PROJECT, STUDY_SHA256, checked_json


WIDTHS = {"q_proj": 2048, "k_proj": 1024, "v_proj": 1024, "o_proj": 2048}
LAYERS = 28


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_weights(path, scale):
    weights = load_file(str(path), device="cpu")
    squared = dict.fromkeys(WIDTHS, 0.0)
    for layer in range(LAYERS):
        for projection, width in WIDTHS.items():
            prefix = f"base_model.model.model.language_model.layers.{layer}.self_attn.{projection}"
            a, b = (weights.pop(f"{prefix}.lora_{side}.weight").double() for side in "AB")
            if a.shape != (8, 2048) or b.shape != (width, 8):
                raise ValueError(f"unexpected LoRA shape for {prefix}")
            # ||s BA||_F^2 = s^2 tr((B^T B)(A A^T)). Only the spot check expands BA.
            value = scale ** 2 * torch.sum((b.T @ b) * (a @ a.T)).item()
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid norm for {prefix}")
            if layer == 0:
                direct = (scale * (b @ a)).square().sum().item()
                if not math.isclose(value, direct, rel_tol=1e-10):
                    raise ValueError(f"Gram and explicit products disagree for {prefix}")
            squared[projection] += value
    if weights or not all(squared.values()):
        raise ValueError("unexpected tensors or an empty projection group")
    return {"all": math.sqrt(sum(squared.values())), **{k: math.sqrt(v) for k, v in squared.items()}}


def measure(reference, root):
    torch.set_num_threads(1)
    study = checked_json(PROJECT / "lr-study-v3.json", STUDY_SHA256)
    plan = checked_json(PROJECT / "difference-protocol-v3.json", study["reference_protocol_sha256"])["training"]
    anchor = checked_json(ARCHIVE / "scores/dev/selection.json", study["reference_selection_sha256"])
    trials = [{"name": arm, "arm": arm, "lr": plan["lr"]} for arm in ("control", "operands")]
    norms, results = {}, {}
    for trial in trials + study["training"]["trials"]:
        name, arm, rate = trial["name"], trial["arm"], trial["lr"]
        folder = (reference if name == arm else root) / "train" / name
        receipt = folder / "train-receipt.json"
        sha = digest(receipt)
        baseline = anchor["runs"][arm]
        if name == arm and sha != baseline["training_receipt_sha256"]:
            raise ValueError(f"unrecognized reference receipt for {name}")
        run = checked_json(receipt, sha)
        if (run["parameter_sha256_before"] != anchor["initial_parameter_sha256"]
                or run["optimizer"]["lr"] != rate or run["manifest_sha256"] != plan["manifest_sha256"][arm]
                or run["steps"] != plan["steps"] or run["seed"] != plan["seed"]):
            raise ValueError(f"training settings differ for {name}")
        adapter = folder / "adapter"
        weights = adapter / "adapter_model.safetensors"
        artifacts = {"adapter_config.json": digest(adapter / "adapter_config.json"), weights.name: digest(weights)}
        if (artifacts != run["artifact_sha256"]
                or artifacts["adapter_config.json"] != baseline["adapter_sha256"]["adapter_config.json"]):
            raise ValueError(f"unexpected adapter files for {name}")
        config = checked_json(adapter / "adapter_config.json", artifacts["adapter_config.json"])
        if (config["r"] != run["lora"]["r"] or config["lora_alpha"] != run["lora"]["alpha"]
                or (config["r"], config["lora_alpha"]) != (8, 16) or config["use_dora"] or config["use_rslora"]
                or config["rank_pattern"] or config["alpha_pattern"] or config["revision"] != run["revision"]
                or config["base_model_name_or_path"] != run["model_id"]):
            raise ValueError(f"unsupported LoRA settings for {name}")
        norms[name] = measure_weights(weights, config["lora_alpha"] / config["r"])
        results[name] = {
            "arm": arm, "learning_rate": rate, "training_receipt_sha256": sha, "artifact_sha256": artifacts,
            "frobenius": {k: round(v, 12) for k, v in norms[name].items()},
            "ratio_to_same_arm_reference": {k: round(v / norms[arm][k], 12) for k, v in norms[name].items()},
        }
    return {
        "scope": "Diagnostic only. Frobenius norm of the scaled LoRA update across modules. No base or predictions.",
        "study_sha256": STUDY_SHA256, "script_sha256": digest(Path(__file__)),
        "method": "CPU float64, sqrt(sum((alpha/r)^2 * trace((B.T @ B) @ (A @ A.T))))",
        "modules_per_adapter": LAYERS * len(WIDTHS), "rank": 8, "alpha": 16,
        "explicit_check": "Layer 0 of each projection in every adapter, squared norm relative tolerance 1e-10",
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.reference, args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
