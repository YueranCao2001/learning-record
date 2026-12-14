"""Check the preregistered training runs and select from v3 development predictions only."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

from compare_release import load_json, sha256
from score_dev import read_cases
from score_difference_v2 import group_cases, score_run, verify_inputs


PROJECT = Path(__file__).resolve().parent
PLAN = PROJECT / "difference-protocol-v3.json"
OLD = {
    "original": PROJECT / "results/2026-12-08/release/train-manifest.jsonl",
    "reinforced": PROJECT / "results/2026-12-14/v2/data/train/manifest.jsonl",
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def inputs(root, plan):
    check(sha256(root / "input-freeze.json") == plan["input_freeze_sha256"], "unexpected v3 freeze")
    frozen = load_json(root / "input-freeze.json")
    for name, digest in frozen["sources_sha256"].items():
        check(sha256(PROJECT / name) == digest, f"source changed: {name}")
    for name, key in (("preflight.json", "preflight_sha256"), ("data/data-receipt.json", "data_receipt_sha256")):
        check(sha256(root / name) == frozen[key], f"receipt changed: {name}")
    data = root / "data"
    receipts = load_json(data / "data-receipt.json")["splits"]
    # Reconstruct combined inputs from archived parts. No PNGs or model files needed for replay.
    parts = {"control": "control-aux", "operands": "operands-aux", "combined": "probes"}
    records = {name: list(read_cases(path)) for name, path in OLD.items()}
    for arm, extra in parts.items():
        split = "dev" if arm == "combined" else "train"
        main, aux = (data / split / f"{stem}.jsonl" for stem in ("manifest", extra))
        hashes = receipts[split]["files_sha256"]
        for path in (main, aux):
            check(sha256(path) == hashes[path.name], f"changed input: {path}")
        digest = hashlib.sha256(main.read_bytes() + aux.read_bytes()).hexdigest()
        check(digest == hashes[f"{arm}.jsonl"], f"combined bytes changed: {arm}")
        if split == "train":
            check(digest == plan["training"]["manifest_sha256"][arm], arm)
            records[arm] = [*read_cases(main), *read_cases(aux)]
        else:
            check(digest == plan["development"]["combined_sha256"], arm)
    for name, path in OLD.items():
        check(sha256(path) == plan["training"]["manifest_sha256"][name], name)
    check(records["control"] == records["operands"], "different main/auxiliary order")
    return records, load_json(root / "preflight.json")


def check_training(root, arm, config, ids, preflight, replay):
    folder = root / "train" / arm
    path = folder / "train-receipt.json"
    run = load_json(path)
    expected = {
        "manifest_sha256": config["manifest_sha256"][arm], "trainer_sha256": sha256(PROJECT / "train_lora.py"),
        "training_cases": len(ids), "steps": config["steps"], "seed": config["seed"],
        "optimizer": {"name": "AdamW", "lr": config["lr"], "weight_decay": 0, "clip_grad_norm": 1.0},
    }
    check(all(run[k] == v for k, v in expected.items()), f"training settings differ: {arm}")
    rng = random.Random(config["seed"])
    order = []
    for _ in range(config["steps"] // len(ids)):
        epoch = ids.copy()
        rng.shuffle(epoch)
        order.extend(epoch)
    logs = run["step_logs"]
    check(len(order) == len(logs) == config["steps"] and len(set(ids)) == len(ids), arm)
    for i, (row, key) in enumerate(zip(logs, order, strict=True), 1):
        check(row["step"] == i and row["case_id"] == key, f"{arm}: unexpected sample at step {i}")
        check(all(math.isfinite(row[f]) and row[f] >= 0 for f in ("loss", "gradient_norm_before_clip"))
              and type(row["supervised_tokens"]) is int and row["supervised_tokens"] > 0, f"{arm}: bad step {i}")
    tokens = sum(r["supervised_tokens"] for r in logs)
    check(tokens == run["supervised_tokens"], f"{arm}: token accounting")
    if arm in preflight["arms"]:
        check(tokens == preflight["arms"][arm]["supervised_tokens"], f"{arm}: token preflight")
    check(run["parameter_sha256_before"] != run["parameter_sha256_after"], f"{arm}: no update")
    check(set(run["artifact_sha256"]) == {"adapter_config.json", "adapter_model.safetensors"}, arm)
    if not replay:
        for name, digest in run["artifact_sha256"].items():
            check(sha256(folder / "adapter" / name) == digest, f"{arm}: artifact changed: {name}")
    return run


def training_audit(root, plan, records, preflight, replay):
    config = plan["training"]
    runs = {name: check_training(root, name, config, records[name], preflight, replay)
            for name in config["order"]}
    reference = runs["original"]
    fixed = ("model_id", "revision", "weight_sha256", "lora", "trainable_parameters", "execution",
             "parameter_sha256_before")
    for arm, run in runs.items():
        check(all(run[k] == reference[k] for k in fixed), f"different initialization or model: {arm}")
    check(len({r["artifact_sha256"]["adapter_model.safetensors"] for r in runs.values()}) == len(runs),
          "duplicate trained weights")
    deltas = {}
    for a, b in zip(runs["control"]["step_logs"], runs["operands"]["step_logs"], strict=True):
        diff = b["supervised_tokens"] - a["supervised_tokens"]
        if diff:
            deltas[a["case_id"]] = diff
    check(deltas == preflight["nonzero_supervised_token_deltas_by_case"], "per-case token deltas changed")
    return runs


def rank_candidates(metrics, order, policy):
    fields = policy["selection"]["order_descending"]
    limits = policy["acceptance"]["minimum_formatted_deltas"]
    ranking = {}
    for arm in order:
        rank = [metrics[arm][mode][group][metric] for mode, group, metric in (k.split(".") for k in fields)]
        changes = {}
        for field, floor in limits.items():
            group, key = field.split(".")
            change = metrics[arm]["formatted"][group][key] - metrics["base"]["formatted"][group][key]
            changes[field] = {"delta": change, "minimum": floor, "passed": change >= floor}
        ranking[arm] = {"rank": rank, "changes": changes,
                        "eligible": all(v["passed"] for v in changes.values())}
    # Python's stable sort preserves the preregistered order on a tie.
    ordered = sorted(order, key=lambda arm: ranking[arm]["rank"], reverse=True)
    selected = next((arm for arm in ordered if ranking[arm]["eligible"]), None)
    return {"rank_fields": fields, "checks": ranking, "dev_ranking": ordered, "selected": selected}


def changes(before, after, cases):
    changed = {"gains": [], "losses": []}
    for key in cases:
        old = before[key]["formatted"]["status"] == "correct"
        new = after[key]["formatted"]["status"] == "correct"
        if old != new:
            changed["gains" if new else "losses"].append(key)
    changed["affected_pairs"] = sorted({cases[k]["pair_id"] for ids in changed.values() for k in ids})
    return changed


def compact(score):
    fmt = score["formatted"]
    result = {"raw": score["raw"]["status"], "formatted": fmt["status"],
              "answer": fmt["observed"], "unit": fmt["observed_unit"]}
    if "diagnosis" in score:
        result.update(diagnosis=score["diagnosis"])
    return result


def gap_coverage(rows):
    """Descriptive slice only. Count each main chart once, never count auxiliary reads."""
    diff = [r for r in rows.values() if r["task"] == "difference"]
    small = [r for r in diff if r["expected"] < r["tick_step"]]
    return {
        "difference": len(diff), "axis_only": sum(not r["value_labels"] for r in diff),
        "smaller_than_one_tick": [r["case_id"] for r in small],
        "axis_only_smaller_than_one_tick": [r["case_id"] for r in small if not r["value_labels"]],
        "distinct_small_gap_pairs": len({r["pair_id"] for r in small}),
    }


def select(root, replay):
    check(sha256(PLAN) == "396e4c769111cd47e782415fda892f7be29831a1b7b60de51f7079b3f2fedef5",
          "preregistered v3 protocol changed")
    plan = load_json(PLAN)
    records, preflight = inputs(root, plan)
    trained = training_audit(root, plan, records, preflight, replay)
    main_path = root / "data/dev/manifest.jsonl"
    probe_path = main_path.with_name("probes.jsonl")
    cases, probes = read_cases(main_path), read_cases(probe_path)
    split, groups = group_cases(cases, probes)
    check(split == "dev" and all(len(groups[k]) == plan["development"][k if k != "all" else "main"]
                                 for k in ("all", "probes", "axis_only_difference")), "dev composition changed")
    scores, metrics, results = {}, {}, {}
    for name in ("base", *trained):
        folder = root / "dev" / name
        receipt = load_json(folder / "run-receipt.json")
        evidence = {"run_receipt_sha256": sha256(folder / "run-receipt.json")}
        if name != "base":
            args = SimpleNamespace(manifest=main_path, protocol=PROJECT / "release-protocol-v1.json",
                                   base=root / "dev/base", candidate=folder)
            verified = verify_inputs(args, probe_path, len(cases) + len(probes))
            run = trained[name]
            check(verified["adapter_sha256"] == run["artifact_sha256"]
                  and all(run[k] == receipt[k] for k in ("model_id", "revision", "weight_sha256")),
                  f"adapter or base mismatch: {name}")
            evidence.update(training_receipt_sha256=sha256(root / "train" / name / "train-receipt.json"),
                            adapter_sha256=run["artifact_sha256"], supervised_tokens=run["supervised_tokens"])
        rows = read_cases(folder / "predictions.jsonl")
        signature = [(k, v["input_tokens"], v["image_grid_thw"]) for k, v in rows.items()]
        if name == "base":
            reference = signature
        check(signature == reference, f"image grid or prompt lengths differ: {name}")
        scores[name], metrics[name] = score_run(folder, cases, probes, groups)
        stats = metrics[name]
        raw = Counter(scores[name][k]["raw"]["status"] for k in cases)
        evidence.update(predictions_sha256=stats["predictions_sha256"], raw_main_status=dict(raw),
                        raw_schema_valid=sum(n for status, n in raw.items() if not status.startswith("invalid_")),
                        raw_main_strict=stats["raw"]["all"]["strict_correct"],
                        formatted=stats["formatted"], diagnostics=stats["diagnostics"])
        results[name] = evidence
    policy = load_json(PROJECT / "difference-protocol-v2.json")
    decision = rank_candidates(metrics, plan["training"]["order"], policy)
    selected = decision["selected"]
    paired = [
        {"case_id": key, "pair_id": row["pair_id"], "pair_kind": row["pair_kind"], "task": row["task"],
         "probe": key in probes, "value_labels": row["value_labels"], "position": row["position"],
         "expected": row["expected"], "unit": row["unit"],
         **{name: compact(arm[key]) for name, arm in scores.items()}}
        for key, row in (cases | probes).items()
    ]
    lines = "".join(json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n" for p in paired)
    comparisons = [("base", name) for name in trained] + [("original", "reinforced"), ("control", "operands")]
    report = {
        "scope": "Development only. The independent release gates have not been evaluated.",
        "protocol_sha256": sha256(PLAN), "input_freeze_sha256": plan["input_freeze_sha256"],
        "selection_code_sha256": sha256(Path(__file__)), "paired_sha256": hashlib.sha256(lines.encode()).hexdigest(),
        "initial_parameter_sha256": trained["original"]["parameter_sha256_before"],
        **decision, "selected_sha256": trained[selected]["artifact_sha256"] if selected else None,
        "posthoc_coverage_not_used_for_selection": {
            "v3_main_train": gap_coverage(read_cases(root / "data/train/manifest.jsonl")),
            "v3_main_dev": gap_coverage(cases),
        },
        "runs": results,
        "formatted_strict_transitions": {
            f"{a}_to_{b}": {label: changes(scores[a], scores[b], items)
                            for label, items in (("main", cases), ("probes", probes))}
            for a, b in comparisons
        },
    }
    return {"paired.jsonl": lines.encode(), "selection.json": (json.dumps(report, indent=2) + "\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true",
                        help="Read-only comparison against archived scores without local adapter files")
    args = parser.parse_args()
    folder = args.root / "scores/dev"
    files = select(args.root, args.replay)
    if args.replay:
        for name, content in files.items():
            check((folder / name).read_bytes() == content, f"replay mismatch: {name}")
        print("Replayed scores and selection match the archive. No model files loaded.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            (folder / name).write_bytes(content)
        print("Development candidate:", json.loads(files["selection.json"])["selected"])


if __name__ == "__main__":
    main()
