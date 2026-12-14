"""Audit every prefix completion, including bad JSON, and separate diagnostics from selection."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from compare_release import load_json, sha256
from prefix_metrics import changes, evaluate
from run_development_v3 import check_hash
from run_prefix_dev import FREE, MODELS, PLAN, PREFIXES, PROJECT, references
from score_dev import read_cases
from select_difference_v3 import check


PLAN_SHA256 = "634b5b9388e384c170da3859b00fc6ba03a5b8a43b184f9c984be26c84004357"
TOKEN_IDS = {
    "compact": [4913, 9217, 788],
    "multiline": [515, 220, 330, 9217, 788, 220],
    "fenced": [73594, 2236, 198, 515, 220, 330, 9217, 788, 220],
}


def verify_run(folder, model, mode, free, weights):
    receipt = load_json(folder / "run-receipt.json")
    previous = load_json(FREE[model] / "run-receipt.json")
    for field in ("revision", "model_id", "weight_sha256", "adapter_sha256", "software", "model_config",
                  "generation", "cases", "manifest_sha256"):
        check(receipt.get(field) == previous.get(field), f"changed {field}: {folder}")
    prefix, ids = PREFIXES[mode], TOKEN_IDS[mode]
    limit = previous["generation"]["max_new_tokens"] - len(ids)
    expected = dict(prefix=prefix, prefix_ids=ids, model=model, mode=mode, protocol_sha256=PLAN_SHA256,
                    runner_sha256=sha256(PROJECT / "run_prefix_dev.py"), max_continuation_tokens=limit,
                    adapter_sha256=weights.get(model), exact_loaded_tensors=0 if model == "base" else 224,
                    peft=load_json(PLAN)["peft"])
    check(all(receipt[k] == v for k, v in expected.items()), f"wrong treatment: {folder}")
    path = folder / "predictions.jsonl"
    check_hash(path, receipt["predictions_sha256"])
    predictions = read_cases(path)
    check(list(predictions) == list(free), "out-of-order responses")
    for key, row in predictions.items():
        check(row["input_tokens"] == free[key]["input_tokens"] + len(ids)
              and row["image_grid_thw"] == free[key]["image_grid_thw"], f"unexpected inputs: {key}")
        check(type(row["generated_tokens"]) is int and 0 < row["generated_tokens"] <= limit
              and type(row["ends_with_eos"]) is bool and row["output"].startswith(prefix + row["first_token"]),
              f"bad completion: {key}")
    return predictions


def treatment_summary(predictions, free, mode):
    prefix = PREFIXES[mode]
    matched = [k for k, r in free.items() if r["output"].startswith(prefix)]
    exact = [k for k in matched if predictions[k]["output"] == free[k]["output"]]
    return {
        "free_already_has_prefix": len(matched), "exact_text_among_matches": len(exact),
        "changed_despite_same_prefix": [k for k in matched if k not in exact],
        "non_eos_ids": [k for k, r in predictions.items() if not r["ends_with_eos"]],
        "next_token_frequencies": dict(Counter(r["first_token"] for r in predictions.values())),
    }


def compress(summary):
    """Keep the source-level scorecard readable. Full per-case outputs remain in JSONL."""
    for group in summary.values():
        for name in ("distractor", "target"):
            group[name] = {k: group[name][k] for k in (
                "total", "valid", "changed", "both_correct", "delta_correct",
                "unchanged_wrong", "probes_exact", "probes_exact_changed")}


def by_model(root, model, cases, probes, weights):
    free = read_cases(FREE[model] / "predictions.jsonl")
    rows, summary, continuation = {}, {}, {}
    for mode in ("free", *PREFIXES):
        folder = FREE[model] if mode == "free" else root / model / mode
        if mode != "free":
            predicted = verify_run(folder, model, mode, free, weights)
            continuation[mode] = treatment_summary(predicted, free, mode)
        rows[mode], summary[mode] = evaluate(folder, cases, probes)
        compress(summary[mode])
        summary[mode]["predictions_sha256"] = sha256(folder / "predictions.jsonl")
        summary[mode]["receipt_sha256"] = sha256(folder / "run-receipt.json")
    pairs = [("free", k) for k in PREFIXES] + [("compact", "multiline"), ("multiline", "fenced")]
    flips = {f"{a}_to_{b}": changes(rows[a], rows[b], cases, probes) for a, b in pairs}
    files = {}
    for label, source in (("difference", cases), ("read", probes)):
        lines = []
        for key, case in source.items():
            record = dict(case_id=key, expected=case["expected"], unit=case["unit"],
                          value_labels=case["value_labels"], outputs={m: r[key] for m, r in rows.items()})
            lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[f"{model}-{label}.jsonl"] = "".join(lines).encode("utf-8")
    report = {
        "scope": "Development diagnosis. Score the entire reconstructed response, not the suffix alone.",
        "model": model, "protocol_sha256": PLAN_SHA256, "scorer_sha256": sha256(Path(__file__)),
        "paired_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        "modes": summary, "strict_changes": flips, "continuation": continuation,
    }
    files[f"{model}.json"] = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return files


def score(root):
    check_hash(PLAN, PLAN_SHA256)
    cases, probes, weights = references()
    return {k: v for model in MODELS for k, v in by_model(root, model, cases, probes, weights).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    results = score(args.root)
    target = args.root / "scores"
    if args.replay:
        for name, content in results.items():
            check((target / name).read_bytes() == content, f"replay mismatch: {name}")
        print("Replayed all models, prefixes and free controls.")
    else:
        target.mkdir(parents=True, exist_ok=False)
        for name, content in results.items():
            (target / name).write_bytes(content)
        print("Saved development comparisons. No selection performed.")


if __name__ == "__main__":
    main()
