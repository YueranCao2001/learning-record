"""Reproduce the registered v3 training runs and development predictions offline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
PROTOCOL_SHA256 = "396e4c769111cd47e782415fda892f7be29831a1b7b60de51f7079b3f2fedef5"


def check_hash(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def checked_json(path, expected):
    check_hash(path, expected)
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs(args):
    root, data, snapshot = args.root, args.root / "data", args.model_snapshot.resolve()
    for name in ("train", "dev"):
        if (root / name).exists():
            raise ValueError(f"output already exists: {root / name}")
    plan = checked_json(PROJECT / "difference-protocol-v3.json", PROTOCOL_SHA256)
    freeze = checked_json(root / "input-freeze.json", plan["input_freeze_sha256"])
    receipt = checked_json(data / "data-receipt.json", freeze["data_receipt_sha256"])
    preflight = checked_json(root / "preflight.json", freeze["preflight_sha256"])
    for record in (freeze, receipt, preflight):
        for name, expected in record["sources_sha256"].items():
            check_hash(PROJECT / name, expected)
    for split in ("train", "dev"):
        for name, expected in receipt["splits"][split]["files_sha256"].items():
            check_hash(data / split / name, expected)

    manifests = {"original": args.original, "reinforced": args.reinforced,
                 "control": data / "train/control.jsonl", "operands": data / "train/operands.jsonl"}
    dev = data / "dev/combined.jsonl"
    for arm, path in manifests.items():
        check_hash(path, plan["training"]["manifest_sha256"][arm])
    check_hash(dev, plan["development"]["combined_sha256"])
    # Check every referenced PNG before launching the first expensive process.
    for path in (*manifests.values(), dev):
        for line in path.read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            check_hash(path.parent / case["image_path"], case["image_sha256"])
    if snapshot.name != preflight["revision"]:
        raise ValueError("expected the pinned model snapshot directory")
    for name, expected in preflight["processor_files_sha256"].items():
        check_hash(snapshot / name, expected)
    reference = PROJECT / "results/2026-12-08/release/confirmation-base-run-receipt.json"
    check_hash(snapshot / "model.safetensors", json.loads(reference.read_text(encoding="utf-8"))["weight_sha256"])
    return plan["training"], manifests, dev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "model-snapshot", "original", "reinforced"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true", help="Check inputs without running models or writing files")
    args = parser.parse_args()
    try:
        training, manifests, dev = check_inputs(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("Verified local snapshot, frozen scripts, four training pools and development inputs.", flush=True)
    if args.check_only:
        return

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    common = ["--model-snapshot", args.model_snapshot]
    settings = [value for key in ("seed", "steps", "lr") for value in (f"--{key}", str(training[key]))]
    for arm in training["order"]:
        print(f"Training {arm} for {training['steps']} steps", flush=True)
        subprocess.run([sys.executable, PROJECT / "train_lora.py", *common, "--manifest", manifests[arm],
                        "--output", args.root / "train" / arm, *settings], env=env, check=True)
    for arm in ["base", *training["order"]]:
        print(f"Development predictions for {arm}", flush=True)
        adapter = [] if arm == "base" else ["--adapter", args.root / "train" / arm / "adapter"]
        subprocess.run([sys.executable, PROJECT / "run_baseline.py", *common, "--manifest", dev,
                        "--output", args.root / "dev" / arm, *adapter], env=env, check=True)


if __name__ == "__main__":
    main()
