"""Repeat two post hoc development scenes in reverse order after loading each model anew."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from compare_release import load_json, sha256
from run_point_dev import ARCHIVE, MODELS, PROJECT, check, verify
from score_dev import read_cases
from score_point_dev import evaluate


SCENES = ("point-dev-02", "point-dev-07")


def subset():
    data = ARCHIVE / "data"
    lines = (data / "manifest.jsonl").read_bytes() + (data / "probes.jsonl").read_bytes()
    chosen = [line for line in lines.splitlines(keepends=True)
              if json.loads(line)["scene_id"] in SCENES]
    check(len(chosen) == 24, "expected eight direct questions and sixteen probes")
    return b"".join(reversed(chosen))


def reproduce(args):
    dest = args.root / "repeat"
    check(args.data and args.model_snapshot and args.reference, "supply data, weights and reference")
    paths = verify(SimpleNamespace(root=dest, data=args.data, reference=args.reference,
                                   model_snapshot=args.model_snapshot))
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as td:
        directory = Path(td)
        manifest = directory / "reverse.jsonl"
        manifest.write_bytes(subset())
        (directory / "images").mkdir()
        for row in read_cases(manifest).values():
            path = Path(row["image_path"])
            if not (directory / path).exists():
                shutil.copyfile(args.data / path, directory / path)
        for name in MODELS:
            adapter = [] if name == "base" else ["--adapter", paths[name]]
            subprocess.run([sys.executable, PROJECT / "run_baseline.py", "--model-snapshot", args.model_snapshot,
                            "--manifest", manifest, "--output", dest / name, *adapter], check=True,
                           env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"))


def compare(root):
    data = subset()
    ids = [json.loads(line)["case_id"] for line in data.splitlines()]
    digest = hashlib.sha256(data).hexdigest()
    result = {
        "scope": "Post hoc repeatability only. Two selected dev scenes. No new accuracy evidence.",
        "scenes": SCENES, "reverse_manifest_sha256": digest, "script_sha256": sha256(Path(__file__)),
        "models": {},
    }
    for name in MODELS:
        original, repeated = root / name, root / "repeat" / name
        before = load_json(original / "run-receipt.json")
        after = load_json(repeated / "run-receipt.json")
        for field in ("model_id", "revision", "weight_sha256", "adapter_sha256", "runner_sha256",
                      "software", "gpu", "model_config", "generation"):
            check(before.get(field) == after.get(field), f"run conditions differ: {name}/{field}")
        check(after["manifest_sha256"] == digest and after["cases"] == len(ids), "repeat manifest")
        old, new = (read_cases(path / "predictions.jsonl") for path in (original, repeated))
        check(list(new) == ids, "unexpected order")
        for key in ids:
            check(all(new[key][f] == old[key][f] for f in ("input_tokens", "image_grid_thw")), key)
        changed = [k for k in ids if new[k]["output"] != old[k]["output"]]
        result["models"][name] = {
            "questions": len(ids), "identical_text": len(ids) - len(changed), "changed_text": changed,
            "original_sha256": sha256(original / "predictions.jsonl"),
            "predictions_sha256": sha256(repeated / "predictions.jsonl"),
            "run_receipt_sha256": sha256(repeated / "run-receipt.json"),
        }
    return (json.dumps(result, indent=2) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for option in ("data", "model-snapshot", "reference"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for name, data in evaluate(args.root).items():
        check((args.root / "scores" / name).read_bytes() == data, "original scores changed")
    path = args.root / "repeat/summary.json"
    if not args.replay:
        reproduce(args)
    report = compare(args.root)
    if args.replay:
        check(path.read_bytes() == report, "repeat summary changed")
    else:
        path.write_bytes(report)
    for model, row in json.loads(report)["models"].items():
        print(model, row["identical_text"], "of", row["questions"], "identical responses")


if __name__ == "__main__":
    main()
