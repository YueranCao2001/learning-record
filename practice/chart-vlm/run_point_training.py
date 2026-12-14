"""Reproduce the palette versus distractor training contrast, development data only."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from compare_release import load_json
from run_development_v3 import check_hash, checked_json
from score_dev import read_cases
from select_difference_v3 import check


PROJECT = Path(__file__).resolve().parent
DAY = PROJECT / "results/2026-12-14"
ARCHIVE = DAY / "v3-point-train"
PLAN = PROJECT / "point-training-protocol.json"
PANELS = {"dev": DAY / "v3/dev/base", "points": DAY / "v3-points/base"}
ARMS = ("palette", "distractor")
REFERENCE = "a564b8e93d8adc1e97f9fc5ca78484b146b2f9963c50df9f718452d63c50eb91"


def frozen():
    plan = load_json(PLAN)
    for filename, digest in plan["sources_sha256"].items():
        check_hash(PROJECT / filename, digest)
    reference = checked_json(DAY / "v3-gap/train/operands/train-receipt.json", REFERENCE)
    pf = checked_json(ARCHIVE / "preflight.json", plan["preflight_sha256"])
    data = checked_json(ARCHIVE / "data/data-receipt.json", plan["data_receipt_sha256"])
    cfg = plan["training"]
    check(tuple(cfg["order"]) == ARMS and (cfg["lr"], cfg["seed"], cfg["steps"]) == (5e-7, 608, 192),
          "unexpected schedule")
    check(reference["parameter_sha256_before"] == cfg["initial_sha256"], "initialization mismatch")
    check(len(pf["supervised_tokens_by_case"]) == cfg["steps"], "unexpected preflight length")
    for name in ARMS:
        expected = cfg["manifest_sha256"][name]
        check(expected == pf["arms"][name]["manifest_sha256"] == data["files_sha256"][name + ".jsonl"],
              f"{name}: wrong manifest")
        check(pf["arms"][name]["supervised_tokens"] == sum(pf["supervised_tokens_by_case"].values()),
              f"{name}: supervision mismatch")
    for split, folder in PANELS.items():
        for key, filename in (("receipt", "run-receipt.json"), ("predictions", "predictions.jsonl")):
            check_hash(folder / filename, plan["panels"][split][key + "_sha256"])
    return cfg, pf, reference


def verify(args):
    cfg, pf, reference = frozen()
    check(not args.root.exists(), "use a new output directory")
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == reference["revision"] == pf["revision"], "unexpected model revision")
    check_hash(snapshot / "model.safetensors", reference["weight_sha256"])
    for filename, digest in pf["processor_files_sha256"].items():
        check_hash(snapshot / filename, digest)
    train = {name: args.data / (name + ".jsonl") for name in ARMS}
    panels = {"dev": args.dev / "combined.jsonl", "points": args.points / "combined.jsonl"}
    for name, path in train.items():
        check_hash(path, cfg["manifest_sha256"][name])
        check(list(read_cases(path)) == list(pf["supervised_tokens_by_case"]), "preflight order changed")
    for split, path in panels.items():
        check_hash(path, load_json(PANELS[split] / "run-receipt.json")["manifest_sha256"])
    for name, path in (train | panels).items():
        for row in read_cases(path).values():
            check(row["split"] == ("train" if name in ARMS else "dev"), "unexpected split")
            check_hash(path.parent / row["image_path"], row["image_sha256"])
    return cfg, train, panels


def guarded_trainer():
    """Check the pinned trainer's own first parameter digest before any optimizer step."""
    import train_lora

    cfg, _, _ = frozen()
    digest = train_lora.parameter_digest

    def verify_initial(params):
        value = digest(params)
        check(value == cfg["initial_sha256"], "aborting before first step: unexpected initialization")
        print("Verified initial LoRA parameters.", flush=True)
        train_lora.parameter_digest = digest
        return value

    train_lora.parameter_digest = verify_initial
    try:
        train_lora.main()
    finally:
        train_lora.parameter_digest = digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "dev", "points", "root", "model-snapshot"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cfg, training, panels = verify(args)
    print("Verified training, dev, point panel and snapshot.", flush=True)
    if args.check_only:
        return
    args.root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    common = ["--model-snapshot", args.model_snapshot]
    settings = [arg for key in ("steps", "seed", "lr") for arg in (f"--{key}", str(cfg[key]))]
    for name, path in training.items():
        print("Training", name, flush=True)
        output = args.root / "train" / name
        subprocess.run([sys.executable, Path(__file__), "--guarded-trainer", *common, *settings,
                        "--manifest", path, "--output", output], env=env, check=True)
        check(load_json(output / "train-receipt.json")["parameter_sha256_before"] == cfg["initial_sha256"],
              "wrong initialization")
    for split, path in panels.items():
        for name in ARMS:
            print("Predicting", split, name, flush=True)
            subprocess.run([sys.executable, PROJECT / "run_baseline.py", *common,
                            "--adapter", args.root / "train" / name / "adapter",
                            "--manifest", path, "--output", args.root / split / name], env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--guarded-trainer"]:
        del sys.argv[1]
        guarded_trainer()
    else:
        main()
