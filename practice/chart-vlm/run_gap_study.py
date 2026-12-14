"""Train the two short-gap adapters and run the two registered development comparisons offline."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from run_development_v3 import PROJECT, PROTOCOL_SHA256, check_hash, checked_json


RESULTS = PROJECT / "results/2026-12-14"
REFERENCE_SHA256 = "8f1b9237d5a5f0ff701c86b5d364b306f3e407c77b0543e284bf0cf6c34edbcc"
ARMS = ("control", "operands")


def check_reference(args):
    plan = checked_json(PROJECT / "difference-protocol-v3.json", PROTOCOL_SHA256)
    freeze = checked_json(RESULTS / "v3/input-freeze.json", plan["input_freeze_sha256"])
    preflight = checked_json(RESULTS / "v3/preflight.json", freeze["preflight_sha256"])
    for name, digest in freeze["sources_sha256"].items():
        check_hash(PROJECT / name, digest)
    if args.model_snapshot.resolve().name != preflight["revision"]:
        raise ValueError("expected the frozen Qwen snapshot")
    for name, digest in preflight["processor_files_sha256"].items():
        check_hash(args.model_snapshot / name, digest)
    check_hash(args.prior_data / "dev/combined.jsonl", plan["development"]["combined_sha256"])

    archive = RESULTS / "v3-lr"
    reference = checked_json(archive / "scores/dev/selection.json", REFERENCE_SHA256)
    for name in ("base", "control-5e-7", "operands-5e-7"):
        evidence = reference["runs"][name]
        dev = (RESULTS / "v3" if name == "base" else archive) / "dev" / name
        check_hash(dev / "predictions.jsonl", evidence["predictions_sha256"])
        run = checked_json(dev / "run-receipt.json", evidence["run_receipt_sha256"])
        if name == "base":
            check_hash(args.model_snapshot / "model.safetensors", run["weight_sha256"])
            continue
        receipt = checked_json(archive / "train" / name / "train-receipt.json", evidence["training_receipt_sha256"])
        if (receipt["artifact_sha256"] != evidence["adapter_sha256"]
                or run["adapter_sha256"] != evidence["adapter_sha256"] or evidence["lr"] != 5e-7):
            raise ValueError(f"mismatched reference adapter for {name}")
        for file, digest in evidence["adapter_sha256"].items():
            check_hash(args.reference / "train" / name / "adapter" / file, digest)


def check_inputs(args):
    if args.root.exists():
        raise ValueError(f"use a new output directory: {args.root}")
    study = json.loads((PROJECT / "short-gap-protocol.json").read_text(encoding="utf-8"))
    cfg = study["training"]
    if (study["reference_selection_sha256"] != REFERENCE_SHA256 or tuple(cfg["order"]) != ARMS
            or (cfg["seed"], cfg["steps"], cfg["lr"]) != (608, 192, 5e-7)):
        raise ValueError("unexpected reference or training settings")
    for name, digest in study["sources_sha256"].items():
        check_hash(PROJECT / name, digest)
    check_hash(RESULTS / "v3-gap/preflight.json", study["preflight_sha256"])
    receipt = checked_json(args.data / "data-receipt.json", study["data_receipt_sha256"])
    for split, names in (("train", ("control.jsonl", "operands.jsonl")), ("fresh", ("combined.jsonl",))):
        hashes = receipt["splits"][split]["files_sha256"]
        if not set(names).issubset(hashes):
            raise ValueError(f"missing frozen input for {split}")
        for name, digest in hashes.items():
            check_hash(args.data / split / name, digest)
    check_reference(args)
    train = {arm: args.data / "train" / f"{arm}.jsonl" for arm in ARMS}
    dev = {"dev": args.prior_data / "dev/combined.jsonl", "fresh": args.data / "fresh/combined.jsonl"}
    for path in (*train.values(), *dev.values()):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            check_hash(path.parent / row["image_path"], row["image_sha256"])
    return cfg, train, dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "prior-data", "reference", "root", "model-snapshot"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Check inputs without writing or running models")
    args = parser.parse_args()
    try:
        cfg, train, dev = check_inputs(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("Verified frozen inputs, snapshot, prior adapters and both development sets.", flush=True)
    if args.check_only:
        return

    args.root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    common = ["--model-snapshot", args.model_snapshot]
    settings = [arg for key in ("steps", "seed", "lr") for arg in (f"--{key}", str(cfg[key]))]
    for arm, path in train.items():
        print(f"Training {arm}", flush=True)
        subprocess.run([sys.executable, PROJECT / "train_lora.py", *common, "--manifest", path,
                        "--output", args.root / "train" / arm, *settings], env=env, check=True)

    new = {arm: args.root / "train" / arm / "adapter" for arm in ARMS}
    prior = {f"prior-{arm}": args.reference / "train" / f"{arm}-5e-7" / "adapter" for arm in ARMS}
    for split, models in (("dev", new), ("fresh", {"base": None, **prior, **new})):
        for name, path in models.items():
            print(f"Predicting {split}/{name}", flush=True)
            adapter = ["--adapter", path] if path is not None else []
            subprocess.run([sys.executable, PROJECT / "run_baseline.py", *common, "--manifest", dev[split],
                            "--output", args.root / split / name, *adapter], env=env, check=True)


if __name__ == "__main__":
    main()
