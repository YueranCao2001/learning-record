"""Run only the registered point-intervention development panel, offline."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from compare_release import load_json, sha256
from run_development_v3 import check_hash, checked_json
from score_dev import read_cases
from score_difference_v2 import check_probes
from select_difference_v3 import check


PROJECT = Path(__file__).resolve().parent
DAY = PROJECT / "results/2026-12-14"
ARCHIVE = DAY / "v3-points"
PLAN = PROJECT / "point-protocol.json"
REFERENCE = "72897b11ab1794b0e4fd19ce28f2ef0d9e2eb71476c45b5db41d16d4ed108893"
MODELS = ("base", "control", "operands")


def frozen():
    plan = load_json(PLAN)
    check(plan["reference_selection_sha256"] == REFERENCE and tuple(plan["models"]) == MODELS,
          "unexpected reference or model list")
    selection = checked_json(DAY / "v3-gap/scores/selection.json", REFERENCE)
    for name, digest in plan["sources_sha256"].items():
        check_hash(PROJECT / name, digest)
    receipt = checked_json(ARCHIVE / "data/data-receipt.json", plan["receipt_sha256"])
    files = receipt["files_sha256"]
    manifest, extra = (ARCHIVE / "data" / name for name in ("manifest.jsonl", "probes.jsonl"))
    for path in (manifest, extra):
        check_hash(path, files[path.name])
    check(hashlib.sha256(manifest.read_bytes() + extra.read_bytes()).hexdigest()
          == files["combined.jsonl"] == plan["combined_sha256"], "combined input mismatch")
    cases, probes = read_cases(manifest), read_cases(extra)
    check(len(cases) == 32 and len(probes) == 64 and all(
        row["task"] == "difference" and row["split"] == "dev" for row in cases.values()), "dev only")
    check_probes(cases, probes)
    return cases, probes, {name: selection["adapter_sha256"][name] for name in MODELS[1:]}


def verify(args):
    cases, _, adapters = frozen()
    check(not args.root.exists(), "use a new output directory")
    snapshot = args.model_snapshot.resolve()
    old = load_json(DAY / "v3-gap/fresh/base/run-receipt.json")
    check(snapshot.name == old["revision"], "unexpected model snapshot")
    check_hash(snapshot / "model.safetensors", old["weight_sha256"])
    for name, digest in load_json(DAY / "v3-gap/preflight.json")["processor_files_sha256"].items():
        check_hash(snapshot / name, digest)
    check_hash(args.data / "combined.jsonl", load_json(PLAN)["combined_sha256"])
    for row in cases.values():
        check_hash(args.data / row["image_path"], row["image_sha256"])
    paths = {}
    for name, hashes in adapters.items():
        paths[name] = args.reference / "train" / name / "adapter"
        for filename, digest in hashes.items():
            check_hash(paths[name] / filename, digest)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "model-snapshot", "reference", "root"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    paths = verify(args)
    print("Verified 32 charts, 96 questions, frozen weights and source files.", flush=True)
    if args.check_only:
        return
    args.root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    for name in MODELS:
        adapter = [] if name == "base" else ["--adapter", paths[name]]
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, PROJECT / "run_baseline.py",
                        "--model-snapshot", args.model_snapshot, "--manifest", args.data / "combined.jsonl",
                        "--output", args.root / name, *adapter], check=True, env=env)


if __name__ == "__main__":
    main()
