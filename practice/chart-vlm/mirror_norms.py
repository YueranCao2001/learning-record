"""CPU comparison of effective LoRA updates at matching small-fit and mirror steps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from build_offset import OUT, PROJECT, check, check_hash, load_json, sha256

SOURCE = OUT.parent / "small-fit"
RECEIPT = "train/train-receipt.json"
SOURCE_SHA = "3f9ea95374fd05ee0a5435c3040a86b9c9906f04a3fdf41f46d138c4759e325d"
STEPS = {"e1": 32, "e2": 64, "e4": 128}
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
LAYERS = 28
FILE = "update-norms.json"


def provenance(root):
    check_hash(SOURCE / RECEIPT, SOURCE_SHA)
    old, new = (load_json(p / RECEIPT) for p in (SOURCE, root))
    for name in ("weight_sha256", "model_id", "revision", "parameter_sha256_before", "optimizer",
                 "trainable_parameters", "seed"):
        check(old[name] == new[name], "different training setup: " + name)
    runs = {}
    for name, directory, run in (("small-fit", SOURCE, old), ("mirror", root, new)):
        marks = run["checkpoints"]
        check(set(marks) == set(STEPS), "checkpoint coverage")
        for epoch, step in STEPS.items():
            hashes = marks[epoch]["artifact_sha256"]
            check(marks[epoch]["step"] == step and set(hashes) == {"adapter_config.json", "adapter_model.safetensors"}
                  and hashes["adapter_config.json"] == old["checkpoints"][epoch]["artifact_sha256"]["adapter_config.json"],
                  "incompatible adapter configuration or checkpoint")
        runs[name] = dict(receipt_sha256=sha256(directory / RECEIPT), checkpoints=marks)
    scripts = {p.name: sha256(p) for p in (Path(__file__), PROJECT / "compare_point_updates.py",
                                          PROJECT / "measure_lr_updates.py")}
    return dict(runs=runs, scripts=scripts, scale=2, columns=["old_sq", "new_sq", "cross", "distance_sq"])


def load_modules(directory, mark):
    import torch
    from safetensors.torch import load_file
    from measure_lr_updates import WIDTHS

    for name, fingerprint in mark["artifact_sha256"].items():
        check_hash(directory / name, fingerprint)
    config = load_json(directory / "adapter_config.json")
    check(config["r"] == 8 and config["lora_alpha"] == 16 and config["bias"] == "none" and
          not any(config[k] for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern",
                                      "fan_in_fan_out", "lora_bias")), "unexpected scaling or bias")
    tensors = load_file(str(directory / "adapter_model.safetensors"), device="cpu")
    digest = hashlib.sha256()
    modules = {}
    for i in range(LAYERS):
        for proj in PROJECTIONS:
            prefix = f"base_model.model.model.language_model.layers.{i}.self_attn.{proj}"
            factors = []
            for side, shape in (("A", (8, 2048)), ("B", (WIDTHS[proj], 8))):
                key = f"{prefix}.lora_{side}"
                value = tensors.pop(key + ".weight")
                check(value.shape == shape and value.dtype == torch.float32, "unexpected factor: " + key)
                digest.update((key + ".default.weight").encode())
                digest.update(value.contiguous().numpy().tobytes())
                factors.append(value.double())
            modules[i, proj] = factors
    check(not tensors and digest.hexdigest() == mark["parameter_sha256"], "loaded parameter digest mismatch")
    return modules


def aggregate(rows):
    for row in rows:
        check(len(row) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in row), "invalid product")
        xx, yy, xy, dd = row
        check(xx > 0 and yy > 0 and dd >= 0 and abs(xy) <= math.sqrt(xx * yy) * (1 + 1e-12)
              and abs(math.fsum((xx, yy, -2 * xy, -dd))) <= 1e-10 * max(xx, yy), "inconsistent product")
    # Concatenate the effective updates first. Averaging cosines weights small layers too heavily.
    xx, yy, xy, dd = (math.fsum(column) for column in zip(*rows, strict=True))
    return dict(projections=len(rows), changed=sum(r[3] > 0 for r in rows),
                old_norm=math.sqrt(xx), new_norm=math.sqrt(yy), distance=math.sqrt(dd),
                distance_over_old_norm=math.sqrt(dd / xx), cosine=xy / math.sqrt(xx * yy))


def summarize(data, root):
    check(data["sources"] == provenance(root), "weight provenance changed")
    check(set(data["products"]) == set(STEPS), "missing epoch")
    report = {}
    for epoch, groups in data["products"].items():
        check(set(groups) == set(PROJECTIONS) and all(len(v) == LAYERS for v in groups.values()),
              "missing projection")
        report[epoch] = {k: aggregate(groups[k]) for k in PROJECTIONS}
        report[epoch]["all"] = aggregate([row for k in PROJECTIONS for row in groups[k]])
    return report


def audit(root):
    """Read only the two training receipts, source fingerprints and saved products."""
    root = Path(root)
    return summarize(load_json(root / FILE), root)


def compare(source, root):
    import torch
    from compare_point_updates import products

    torch.set_num_threads(2)
    check_hash(source / RECEIPT, SOURCE_SHA)
    meta = provenance(root)
    epochs = {}
    for epoch in STEPS:
        old, new = (load_modules(directory / "train" / epoch / "adapter", meta["runs"][name]["checkpoints"][epoch])
                    for name, directory in (("small-fit", source), ("mirror", root)))
        epochs[epoch] = {k: [products(old[i, k], new[i, k], meta["scale"]) for i in range(LAYERS)]
                         for k in PROJECTIONS}
    data = dict(sources=meta, products=epochs)
    summarize(data, root)
    with (root / FILE).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    return audit(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    for name, report in compare(args.source, args.root).items():
        print(name, report["all"])
