"""Compare two saved LoRA updates in effective weight space, independently of scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from measure_lr_updates import LAYERS, WIDTHS, digest
from run_development_v3 import check_hash, checked_json
from run_point_training import ARMS, PLAN, frozen
from select_difference_v3 import check, check_training


PLAN_SHA256 = "fb2a6664586628c1ae2e2333f6222da6d3e88202d5d85d426c4ddbf0460b991f"
TOL = 1e-10


def load_adapter(root, arm, cfg, pf, reference):
    counts = pf["supervised_tokens_by_case"]
    receipt = check_training(root, arm, cfg, list(counts), pf, replay=False)
    check(all(step["supervised_tokens"] == counts[step["case_id"]] for step in receipt["step_logs"]),
          f"{arm}: different supervision")
    for field in ("model_id", "revision", "weight_sha256", "parameter_sha256_before",
                  "lora", "execution", "trainable_parameters"):
        check(receipt[field] == reference[field], f"{arm}: changed {field}")
    folder = root / "train" / arm
    config = checked_json(folder / "adapter/adapter_config.json", reference["artifact_sha256"]["adapter_config.json"])
    check((config["r"], config["lora_alpha"], config["target_modules"]) ==
          (8, 16, receipt["lora"]["target_modules"]) and not config["use_dora"] and not config["use_rslora"]
          and not config["rank_pattern"] and not config["alpha_pattern"] and not config["fan_in_fan_out"]
          and config["base_model_name_or_path"] == receipt["model_id"] and config["revision"] == receipt["revision"],
          f"{arm}: unexpected LoRA configuration")
    weights = load_file(str(folder / "adapter/adapter_model.safetensors"), device="cpu")
    # Recreate the trainer's named-parameter digest, restoring the PEFT adapter name.
    h = hashlib.sha256()
    modules = {}
    for layer in range(LAYERS):
        for projection, width in WIDTHS.items():
            prefix = f"base_model.model.model.language_model.layers.{layer}.self_attn.{projection}"
            factors = []
            for side, shape in (("A", (8, 2048)), ("B", (width, 8))):
                key = f"{prefix}.lora_{side}"
                factor = weights.pop(f"{key}.weight")
                check(factor.shape == shape, f"{arm}: wrong shape for {key}")
                h.update(f"{key}.default.weight".encode("utf-8"))
                h.update(factor.float().contiguous().numpy().tobytes())
                factors.append(factor.double())
            modules[layer, projection] = factors
    check(not weights and len(modules) == 112, f"{arm}: unexpected module set")
    check(h.hexdigest() == receipt["parameter_sha256_after"], f"{arm}: parameter digest mismatch")
    return modules, {
        "training_receipt_sha256": digest(folder / "train-receipt.json"),
        "artifact_sha256": receipt["artifact_sha256"], "parameter_sha256_after": h.hexdigest(),
    }


def products(left, right, scale):
    """Cross-check both norms, the dot product and squared distance for one module."""
    def gram(x, y):
        a, b = x
        c, d = y
        return scale ** 2 * ((b.T @ d) * (a @ c.T)).sum().item()

    xx, yy, xy = gram(left, left), gram(right, right), gram(left, right)
    x, y = (scale * (b @ a) for a, b in (left, right))
    direct = (x.square().sum().item(), y.square().sum().item(), (x * y).sum().item(),
              (x - y).square().sum().item())
    expected = (xx, yy, xy, math.fsum((xx, yy, -2 * xy)))
    # Bound cancellation near zero relative to the larger squared norm.
    bound = TOL * max(xx, yy)
    check(all(math.isfinite(v) and abs(v - g) <= bound for v, g in zip(direct, expected, strict=True)),
          "Gram and expanded products disagree")
    return direct


def aggregate(rows):
    xx, yy, xy, distance_sq = (math.fsum(col) for col in zip(*rows, strict=True))
    check(xx > 0 and yy > 0, "empty weight increment")
    return {
        "palette_frobenius": round(math.sqrt(xx), 12),
        "distractor_frobenius": round(math.sqrt(yy), 12),
        "difference_frobenius": round(math.sqrt(distance_sq), 12),
        "cosine_similarity": round(xy / math.sqrt(xx * yy), 12),
    }


def compare(root):
    torch.set_num_threads(2)
    check_hash(PLAN, PLAN_SHA256)
    cfg, pf, reference = frozen()
    weights, runs = {}, {}
    for arm in ARMS:
        weights[arm], runs[arm] = load_adapter(root, arm, cfg, pf, reference)
    scale = reference["lora"]["alpha"] / reference["lora"]["r"]
    rows = {key: products(weights["palette"][key], weights["distractor"][key], scale)
            for key in weights["palette"]}
    return {
        "scope": "Post hoc weight geometry only. No inference or selection.",
        "protocol_sha256": PLAN_SHA256, "script_sha256": digest(Path(__file__)),
        "base_weight_sha256": reference["weight_sha256"], "initial_parameter_sha256": cfg["initial_sha256"],
        "runs": runs, "scale": scale, "modules_per_arm": len(rows),
        "method": "CPU float64. Concatenate scaled B @ A matrices conceptually, sum products before normalization.",
        "cross_check": {"expanded_module_pairs": len(rows), "quantities": ["xx", "yy", "xy", "squared_distance"],
                        "absolute_tolerance": "1e-10 * max(xx, yy) per module"},
        "all": aggregate(rows.values()),
        "by_projection": {name: aggregate([rows[i, name] for i in range(LAYERS)]) for name in WIDTHS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["all"]))
