"""Compose the two frozen attention updates by rank concatenation. No decoding changes."""
import argparse
from pathlib import Path

from build_short_contrast import check, sha
from build_offset import encode
from score_response_v4 import DAY, P, archive, load, inputs, screen, V3
from score_short_contrast import exact_reload
from score_follow_v4 import choose, compare, regression_ok

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
PLAN = P/"compose-plan-v4.json"


def sources(root):
    plan = load(PLAN)
    check(sha(Path(__file__)) == plan["code"] and sha(DAY/"candidate.json") == plan["previous"]
          and sha(root/"follow/scores/selection.json") == plan["follow"], "source drift")
    decision = load(root/"follow/scores/selection.json")
    check(decision["selected"] is None and decision["diagnostic"] == "names", "follow-up")
    return (decision["training"]["names"]["adapter"], load(DAY/"candidate.json")["adapter_sha256"])


def stack(style, numeric, fraction):
    import torch
    check(style.keys() == numeric.keys() and len(style) > 0, "different modules")
    tensors = {}
    for key, left in sorted(style.items()):
        right = numeric[key]
        check(left.shape == right.shape and left.ndim == 2 and
              left.dtype == right.dtype == torch.float32, "factor shape or dtype")
        if key.endswith(".lora_A.weight"):
            check(left.shape[0] == 8 and key.replace("lora_A", "lora_B") in style, "A shape or pair")
            tensors[key] = torch.cat([left, right], dim=0)
        else:
            check(key.endswith(".lora_B.weight") and left.shape[1] == 8 and
                  key.replace("lora_B", "lora_A") in style, "B shape or pair")
            tensors[key] = torch.cat([left, right*(fraction*14/16)], dim=1)
    return tensors


def prepare(root, previous):
    from safetensors.torch import load_file, save_file
    import torch
    inputs()
    folders = root/"follow/train/names/adapter", previous
    src = sources(root)
    for folder, keys in zip(folders, src, strict=True):
        check(all(sha(folder/f) == v for f, v in keys.items()), "wrong component")
    left, right = (load(f/CONFIG) for f in folders)
    check(left == dict(right, lora_alpha=16) and right["lora_alpha"] == 14 and left["r"] == 8 and
          not any(left[k] for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "lora_dropout")),
          "unsupported scaling")
    a, b = (load_file(f/WEIGHTS) for f in folders)
    artifacts = {}
    for key, weight in load(PLAN)["weights"].items():
        path = root/"compose/adapters"/key
        path.mkdir(parents=True, exist_ok=False)
        (path/CONFIG).write_bytes(encode(dict(left, r=16, lora_alpha=32)))
        tensors = stack(a, b, weight)
        save_file(tensors, path/WEIGHTS, metadata={"format": "pt"})
        saved = load_file(path/WEIGHTS)
        # Check the effective update in every attention projection without materializing dense weights.
        delta = []
        for name in sorted(a):
            if not name.endswith(".lora_A.weight"):
                continue
            second = name.replace("lora_A", "lora_B")
            x = torch.linspace(-1., 1., a[name].shape[1], dtype=torch.float64)
            def apply(values):
                return values[second].double() @ (values[name].double() @ x)
            expected = 2*apply(a) + (14/8)*weight*apply(b)
            diff = float((2*apply(saved)-expected).abs().max())
            check(diff < 1e-5, "composition error")
            delta.append(diff)
        artifacts[key] = dict(adapter={f: sha(path/f) for f in (CONFIG, WEIGHTS)},
                              modules=len(delta), max_abs_error=max(delta))
    archive(root/"compose", {"build.json": encode(dict(sources=src, plan=sha(PLAN), arms=artifacts))}, False)


def evaluate(root, replay):
    check(choose(root, True)["selected"] is None, "follow-up drift")
    info = load(root/"compose/build.json")
    check(list(sources(root)) == info["sources"] and sha(PLAN) == info["plan"], "build inputs")
    adapters = {}
    for name in load(PLAN)["weights"]:
        spec = info["arms"][name]
        check(spec["modules"] == 112 and 0 <= spec["max_abs_error"] < 1e-5, "algebra")
        path = root/"compose/adapters"/name
        for file, digest in spec["adapter"].items():
            if file == CONFIG or not replay:
                check(sha(path/file) == digest, "adapter mismatch")
        adapters[name] = spec["adapter"]
    folders = {"base": V3/"dev/base", **{n: root/"compose/dev"/n for n in adapters}}
    result, rows = screen(folders, adapters, inputs()[0])
    result.update(adapters=adapters, plan=sha(PLAN))
    archive(root/"compose/scores", {"dev.jsonl": rows, "selection.json": encode(result)}, replay)
    for n, row in result["original"]["checks"].items():
        print(n, sum(v["passed"] for v in row["changes"].values()), "/7", row["rank"],
              "schema", result["protection"][n]["schema"])
    print("Composition", result["selected"])
    return result


def verify(root, replay):
    result = evaluate(root, True)
    key = result["selected"]
    check(key is not None, "no eligible adapter")
    adapter = result["adapters"][key]
    folder = root/"compose"
    repeat = exact_reload(folder/"dev"/key, folder/"repeat", adapter)
    info, paired, gaps = compare(V3/"data/holdout", DAY/"independent/base", folder/"regression", adapter)
    info.update(selected=key, dev_reload=repeat, may_open_fresh=not repeat["changed"] and regression_ok(info),
                scope="Previously observed v3, blocking regression check only.")
    archive(folder/"scores", {"regression.json": encode(info), "regression.jsonl": lines(paired),
                              "gaps.jsonl": lines(gaps)}, replay)
    print("May open fresh:", info["may_open_fresh"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.prepare)
    else:
        (verify if args.regression else evaluate)(args.root, args.replay)
