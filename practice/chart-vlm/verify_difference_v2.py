"""Select a development candidate, then audit its independent difference test."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from compare_release import load_json, sha256
from score_dev import read_cases


PROJECT = Path(__file__).resolve().parent
PROTOCOL = PROJECT / "difference-protocol-v2.json"


def check_freeze(root, plan):
    frozen = load_json(root / "input-freeze.json")
    for files in (plan["reference"]["sha256"], frozen["sources_sha256"]):
        for name, digest in files.items():
            if sha256(PROJECT / name) != digest:
                raise ValueError(f"frozen source changed: {name}")
    if sha256(root / "data/data-receipt.json") != frozen["data_receipt_sha256"]:
        raise ValueError("data receipt changed")
    for split, expected in frozen["inputs_sha256"].items():
        folder = root / "data" / split
        if sha256(folder / "manifest.jsonl") != expected["main"]:
            raise ValueError(f"changed primary inputs for {split}")
        if "probes" in expected and sha256(folder / "probes.jsonl") != expected["probes"]:
            raise ValueError(f"changed probe inputs for {split}")


def rescore(root, split, name, target):
    subprocess.run([
        sys.executable, str(PROJECT / "score_difference_v2.py"),
        "--manifest", str(root / "data" / split / "manifest.jsonl"),
        "--base", str(root / split / "base"), "--candidate", str(root / split / name),
        "--protocol", str(PROJECT / "release-protocol-v1.json"), "--output", str(target),
    ], check=True, stdout=subprocess.DEVNULL)
    return load_json(target / "summary.json")


def select(root, plan, scratch):
    original = PROJECT / "results/2026-12-08/release/train-manifest.jsonl"
    training = plan["training"]
    budgets = {item["steps"]: item["lr"] for item in training["pairs"]}
    ranking = plan["selection"]["order_descending"]
    trials = {}
    initial_parameters = set()
    for name in training["order"]:
        data_kind, steps = name.split("-")
        manifest = original if data_kind == "control" else root / "data/train/manifest.jsonl"
        receipt_path = root / "train" / name / "train-receipt.json"
        run = load_json(receipt_path)
        summary = rescore(root, "dev", name, scratch / name)
        if (run["steps"] != int(steps) or run["optimizer"]["lr"] != budgets[int(steps)]
                or run["seed"] != training["seed"] or run["revision"] != plan["reference"]["revision"]
                or run["manifest_sha256"] != sha256(manifest)
                or run["trainer_sha256"] != sha256(PROJECT / "train_lora.py")
                or run["artifact_sha256"] != summary["adapter_sha256"]):
            raise ValueError(f"development adapter or training settings differ for {name}")
        initial_parameters.add(run["parameter_sha256_before"])
        metrics = summary["candidate"]
        rank = []
        for field in ranking:
            mode, group, metric = field.split(".")
            rank.append(metrics[mode][group][metric])
        trials[name] = {
            "rank": rank,
            "training_receipt_sha256": sha256(receipt_path),
            "predictions_sha256": metrics["predictions_sha256"],
            "adapter_sha256": summary["adapter_sha256"],
            "supervised_tokens": run["supervised_tokens"],
            "unit_correct": metrics["formatted"]["numeric"]["unit_correct"],
        }
    if len(initial_parameters) != 1:
        raise ValueError("training runs started from different initial parameters")
    winner = max(trials, key=lambda key: trials[key]["rank"])
    return {
        "input_freeze_sha256": sha256(root / "input-freeze.json"),
        "selection_code_sha256": sha256(Path(__file__)),
        "ranking_fields": ranking, "trials": trials,
        "base_dev": summary["base"]["formatted"],
        "base_dev_predictions_sha256": summary["base"]["predictions_sha256"],
        "selected": winner, "selected_sha256": trials[winner]["adapter_sha256"],
    }


def decide(root, plan, frozen, scratch):
    summary = rescore(root, "holdout", "candidate", scratch / "holdout")
    if summary["adapter_sha256"] != frozen["selected_sha256"] or len(summary["gates"]) != 9:
        raise ValueError("unexpected candidate or incomplete release gates")
    extra = {}
    for field, minimum in plan["acceptance"]["minimum_formatted_deltas"].items():
        group, metric = field.split(".")
        base = summary["base"]["formatted"][group][metric]
        candidate = summary["candidate"]["formatted"][group][metric]
        extra[field] = {"base": base, "candidate": candidate, "minimum_delta": minimum,
                        "delta": candidate - base, "passed": candidate - base >= minimum}
    paired = read_cases(scratch / "holdout/paired.jsonl")
    changes = {}
    pairs = {}
    for key, case in read_cases(root / "data/holdout/manifest.jsonl").items():
        row = paired[key]
        gain = int(row["candidate"]["formatted"]["status"] == "correct") - int(
            row["base"]["formatted"]["status"] == "correct")
        if gain:
            changes[key] = {"task": case["task"], "pair_kind": case["pair_kind"],
                            "value_labels": case["value_labels"], "delta": gain}
        pair_id = case["pair_id"]
        pairs[pair_id] = pairs.get(pair_id, 0) + gain
    summary["formatted_changes"] = changes
    summary["formatted_pair_net_changes"] = pairs
    summary["additional_gates"] = extra
    summary["quality_passed"] = summary["v1_passed"] and all(entry["passed"] for entry in extra.values())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Frozen development result required for holdout scoring")
    args = parser.parse_args()
    plan = load_json(PROTOCOL)
    check_freeze(args.root, plan)
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        result = select(args.root, plan, scratch)
        if args.selection is not None:
            if result != load_json(args.selection):
                raise ValueError("development selection differs from the frozen record")
            result = decide(args.root, plan, result, scratch)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
