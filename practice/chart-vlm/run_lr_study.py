"""Repeat the registered lower-rate LoRA trials on frozen v3 training and development inputs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from run_development_v3 import PROJECT, PROTOCOL_SHA256, check_hash, checked_json


ARCHIVE = PROJECT / "results/2026-12-14/v3"
STUDY_SHA256 = "84ddd74332dc697ab365a7dc4d44a47570eb4bf22ae7819d551e9e7d2e750e35"


def check_inputs(args):
    if args.root.exists():
        raise ValueError(f"use a new output directory: {args.root}")
    study = checked_json(PROJECT / "lr-study-v3.json", STUDY_SHA256)
    if study["reference_protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("unexpected reference protocol")
    plan = checked_json(PROJECT / "difference-protocol-v3.json", PROTOCOL_SHA256)
    freeze = checked_json(ARCHIVE / "input-freeze.json", plan["input_freeze_sha256"])
    preflight = checked_json(ARCHIVE / "preflight.json", freeze["preflight_sha256"])
    receipt = checked_json(ARCHIVE / "data/data-receipt.json", freeze["data_receipt_sha256"])
    check_hash(args.data / "data-receipt.json", freeze["data_receipt_sha256"])
    for record in (freeze, receipt, preflight):
        for name, digest in record["sources_sha256"].items():
            check_hash(PROJECT / name, digest)

    # The base and two previous-rate runs are reused exactly as recorded.
    reference = checked_json(ARCHIVE / "scores/dev/selection.json", study["reference_selection_sha256"])
    manifests = {arm: args.data / "train" / f"{arm}.jsonl" for arm in ("control", "operands")}
    for arm in ("base", *manifests):
        hashes = reference["runs"][arm]
        inference = ARCHIVE / "dev" / arm
        check_hash(inference / "predictions.jsonl", hashes["predictions_sha256"])
        run = checked_json(inference / "run-receipt.json", hashes["run_receipt_sha256"])
        if arm == "base":
            check_hash(args.model_snapshot / "model.safetensors", run["weight_sha256"])
        else:
            check_hash(ARCHIVE / "train" / arm / "train-receipt.json", hashes["training_receipt_sha256"])
            check_hash(manifests[arm], plan["training"]["manifest_sha256"][arm])
    if args.model_snapshot.resolve().name != preflight["revision"]:
        raise ValueError("expected the pinned model snapshot directory")
    for name, digest in preflight["processor_files_sha256"].items():
        check_hash(args.model_snapshot / name, digest)

    dev = args.data / "dev/combined.jsonl"
    check_hash(dev, plan["development"]["combined_sha256"])
    for split in ("train", "dev"):
        for name, digest in receipt["splits"][split]["files_sha256"].items():
            check_hash(args.data / split / name, digest)
    for path in (*manifests.values(), dev):
        for line in path.read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            check_hash(path.parent / case["image_path"], case["image_sha256"])
    return plan["training"], study["training"]["trials"], manifests, dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model-snapshot", "root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Verify all inputs without launching a model")
    args = parser.parse_args()
    try:
        settings, trials, manifests, dev = check_inputs(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("Verified frozen inputs, local snapshot and archived development references.", flush=True)
    if args.check_only:
        return

    args.root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    common = ["--model-snapshot", args.model_snapshot]
    for trial in trials:
        name = trial["name"]
        print(f"Training {name}", flush=True)
        subprocess.run([sys.executable, PROJECT / "train_lora.py", *common,
                        "--manifest", manifests[trial["arm"]], "--output", args.root / "train" / name,
                        "--seed", str(settings["seed"]), "--steps", str(settings["steps"]),
                        "--lr", str(trial["lr"])], env=env, check=True)
    for trial in trials:
        name = trial["name"]
        print(f"Development inference for {name}", flush=True)
        subprocess.run([sys.executable, PROJECT / "run_baseline.py", *common,
                        "--manifest", dev, "--adapter", args.root / "train" / name / "adapter",
                        "--output", args.root / "dev" / name], env=env, check=True)


if __name__ == "__main__":
    main()
