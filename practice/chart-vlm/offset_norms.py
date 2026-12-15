"""Optional post-training check of the difference between two low-rank updates."""
import argparse
import math
from pathlib import Path
import re

from build_offset import check, check_hash, encode, load_json, sha256
from train_offset import CONTROL


def compare(old, new, run):
    import numpy as np
    from safetensors.numpy import load_file

    states = []
    for directory, receipt in ((old, load_json(CONTROL)), (new, run)):
        for name, expected in receipt["artifact_sha256"].items():
            check_hash(directory / name, expected)
        config = load_json(directory / "adapter_config.json")
        check(config["r"] == 8 and config["lora_alpha"] == 16 and not config["use_dora"]
              and not config["use_rslora"] and not config["rank_pattern"] and not config["alpha_pattern"]
              and config["bias"] == "none", "unsupported adapter")
        states.append(load_file(directory / "adapter_model.safetensors"))
    left, right = states
    check(left.keys() == right.keys() and len(left) == 224, "module mismatch")
    layer = re.compile(r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.([qkvo])_proj\.lora_A\.weight")
    output = []
    for name in sorted(left):
        match = layer.fullmatch(name)
        if not match:
            continue
        partner = name.replace("lora_A", "lora_B")
        (a, b), (u, v) = [(state[name].astype("float64"), state[partner].astype("float64")) for state in states]
        check(a.shape == u.shape == (8, 2048) and b.shape == v.shape and b.shape[1] == 8, "rank")
        # <B A, V U> = sum((B.T @ V) * (A @ U.T)), including the two alpha/r multipliers.
        def inner(b1, a1, b2, a2):
            return float(4 * np.sum((b1.T @ b2) * (a1 @ a2.T)))
        xx, yy, xy = inner(b, a, b, a), inner(v, u, v, u), inner(b, a, v, u)
        if not output:
            # Verify the cheap identity once against an explicit dense update.
            direct = float(np.sum((2 * (b @ a - v @ u)) ** 2))
            check(math.isclose(direct, xx + yy - 2 * xy, rel_tol=1e-10), "norm formula")
        output.append(dict(layer=int(match[1]), projection=match[2], old_sq=xx, new_sq=yy, cross=xy))
    return dict(source=sha256(Path(__file__)), numpy=np.__version__, projections=output,
                unit=load_json(CONTROL)["artifact_sha256"], offset=run["artifact_sha256"])


def summarize(data, run):
    check(data["source"] == sha256(Path(__file__)) and data["unit"] == load_json(CONTROL)["artifact_sha256"]
          and data["offset"] == run["artifact_sha256"], "wrong sources")
    modules = data["projections"]
    check(len(modules) == 112 and {(v["layer"], v["projection"]) for v in modules} ==
          {(i, m) for i in range(28) for m in "qkvo"}, "missing projection")
    for s in modules:
        check(0 < s["old_sq"] < math.inf and 0 < s["new_sq"] < math.inf and
              abs(s["cross"]) <= math.sqrt(s["old_sq"] * s["new_sq"]), "invalid inner product")
    xx, yy, xy = (math.fsum(r[k] for r in modules) for k in ("old_sq", "new_sq", "cross"))
    return dict(projections=len(modules), changed=sum(
        s["old_sq"] + s["new_sq"] > 2 * s["cross"] for s in modules),
        old_norm=math.sqrt(xx), new_norm=math.sqrt(yy),
        distance_over_old_norm=math.sqrt((xx + yy - 2 * xy) / xx), cosine=xy / math.sqrt(xx * yy))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--old-adapter", type=Path, required=True)
    args = cli.parse_args()
    receipt = load_json(args.root / "train/offset/train-receipt.json")
    data = compare(args.old_adapter, args.root / "train/offset/adapter", receipt)
    print(summarize(data, receipt))
    with (args.root / "update-norms.json").open("xb") as handle:
        handle.write(encode(data))
