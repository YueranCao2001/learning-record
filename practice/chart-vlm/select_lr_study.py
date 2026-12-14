"""Re-score the preregistered v3 learning-rate study and its matched archived controls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from compare_release import load_json, sha256
from run_lr_study import ARCHIVE, PROJECT, STUDY_SHA256, checked_json
from score_dev import read_cases
from score_difference_v2 import group_cases, score_run, verify_inputs
from select_difference_v3 import PLAN, changes, check, check_training, inputs, rank_candidates


REFERENCE = ("base", "control", "operands")
DEV = ARCHIVE / "data/dev"


def verify_reference():
    study = checked_json(PROJECT / "lr-study-v3.json", STUDY_SHA256)
    plan = checked_json(PLAN, study["reference_protocol_sha256"])
    ref = checked_json(ARCHIVE / "scores/dev/selection.json", study["reference_selection_sha256"])
    check(sha256(PROJECT / "select_difference_v3.py") == ref["selection_code_sha256"], "selector changed")
    check(ref["protocol_sha256"] == sha256(PLAN), "wrong reference protocol")
    for name in REFERENCE:
        hashes = ref["runs"][name]
        folder = ARCHIVE / "dev" / name
        check(sha256(folder / "run-receipt.json") == hashes["run_receipt_sha256"], name)
        check(sha256(folder / "predictions.jsonl") == hashes["predictions_sha256"], name)
        if name != "base":
            check(sha256(ARCHIVE / "train" / name / "train-receipt.json") == hashes["training_receipt_sha256"],
                  f"training reference changed: {name}")
    return study, plan, ref


def compare_schedule(run, previous):
    fixed = ("model_id", "revision", "weight_sha256", "seed", "training_cases", "steps",
             "trainer_sha256", "manifest_sha256", "supervised_tokens", "parameter_sha256_before",
             "lora", "trainable_parameters", "execution")
    for field in fixed:
        check(run[field] == previous[field], f"changed training condition: {field}")
    for a, b in zip(run["step_logs"], previous["step_logs"], strict=True):
        check(all(a[k] == b[k] for k in ("step", "case_id", "supervised_tokens")),
              f"matched schedule differs at step {a['step']}")


def verify_trials(root, plan, trials, replay):
    ids, preflight = inputs(ARCHIVE, plan)
    runs = {}
    digests = set()
    for trial in trials:
        name, arm, lr = trial["name"], trial["arm"], trial["lr"]
        template = plan["training"]
        config = dict(template, lr=lr, manifest_sha256={name: template["manifest_sha256"][arm]})
        budget = {"arms": {name: preflight["arms"][arm]}}
        run = check_training(root, name, config, ids[arm], budget, replay)
        old = load_json(ARCHIVE / "train" / arm / "train-receipt.json")
        compare_schedule(run, old)
        check(old["optimizer"]["lr"] == template["lr"] > lr > 0, "unexpected learning rate")
        weights = run["artifact_sha256"]["adapter_model.safetensors"]
        check(weights != old["artifact_sha256"]["adapter_model.safetensors"] and weights not in digests,
              f"reused adapter: {name}")
        digests.add(weights)
        runs[name] = run
    return runs


def prediction_signature(folder):
    rows = read_cases(folder / "predictions.jsonl")
    return [(k, row["input_tokens"], row["image_grid_thw"]) for k, row in rows.items()]


def shared_reads(before, after, cases):
    """Use a common subset so a change in read accuracy cannot change just one denominator."""
    shared = {k: c for k, c in cases.items() if c["task"] == "difference"
              and before[k]["diagnosis"]["both_read_exact"] and after[k]["diagnosis"]["both_read_exact"]}
    return {
        "cases": list(shared), "pairs": len({r["pair_id"] for r in shared.values()}),
        "strict_before": sum(before[k]["formatted"]["status"] == "correct" for k in shared),
        "strict_after": sum(after[k]["formatted"]["status"] == "correct" for k in shared),
        **changes(before, after, shared),
    }


def evidence(scores, metrics, cases):
    raw = Counter(scores[k]["raw"]["status"] for k in cases)
    return {
        "predictions_sha256": metrics["predictions_sha256"],
        "raw_status": dict(raw),
        "raw_schema_valid": sum(n for status, n in raw.items() if not status.startswith("invalid_")),
        "formatted": {key: metrics["formatted"][key] for key in (
            "all", "axis_only_difference", "difference", "read", "highest", "numeric", "probes")},
        "diagnostics": metrics["diagnostics"],
        "both_read_exact_but_direct_wrong": [
            key for key in cases if scores[key].get("diagnosis", {}).get("direct_wrong_both_read_exact")],
        "cancellations": [key for key in cases if scores[key].get("diagnosis", {}).get("cancellation")],
    }


def paired_rows(questions, probes, scores):
    for key, row in (questions | probes).items():
        outputs = {}
        for name, table in scores.items():
            r = table[key]
            fmt = r["formatted"]
            outputs[name] = dict(answer=fmt["observed"], unit=fmt["observed_unit"],
                                 strict=fmt["status"], raw=r["raw"]["status"])
        yield dict(case_id=key, pair_id=row["pair_id"], task=row["task"], probe=key in probes,
                   value_labels=row["value_labels"], expected=row["expected"], unit=row["unit"], outputs=outputs)


def evaluate(root, replay=False):
    study, plan, reference = verify_reference()
    trials = {t["name"]: t for t in study["training"]["trials"]}
    trained = verify_trials(root, plan, trials.values(), replay)
    cases, probes = read_cases(DEV / "manifest.jsonl"), read_cases(DEV / "probes.jsonl")
    split, groups = group_cases(cases, probes)
    check(split == "dev" and len(cases) == len(probes) == 24, "development inputs required")
    base = ARCHIVE / "dev/base"
    signature = prediction_signature(base)
    base_text = read_cases(base / "predictions.jsonl")
    scores, metrics, runs = {}, {}, {}
    for name in (*REFERENCE, *trials):
        source = root if name in trained else ARCHIVE
        folder = source / "dev" / name
        receipt = folder / "run-receipt.json"
        check(prediction_signature(folder) == signature, f"input order or image dimensions changed: {name}")
        if name != "base":
            args = SimpleNamespace(manifest=DEV / "manifest.jsonl", base=base, candidate=folder,
                                   protocol=PROJECT / "release-protocol-v1.json")
            info = verify_inputs(args, DEV / "probes.jsonl", len(signature))
            train = trained[name] if name in trained else load_json(source / "train" / name / "train-receipt.json")
            inference = load_json(receipt)
            check(train["artifact_sha256"] == info["adapter_sha256"] and
                  all(train[k] == inference[k] for k in ("model_id", "revision", "weight_sha256")),
                  f"weights differ between training and development: {name}")
        scores[name], metrics[name] = score_run(folder, cases, probes, groups)
        runs[name] = evidence(scores[name], metrics[name], cases)
        runs[name]["run_receipt_sha256"] = sha256(receipt)
        if name != "base":
            # Descriptive only. Equal scores need not mean equal replies.
            text = read_cases(folder / "predictions.jsonl")
            runs[name]["response_comparison_to_base"] = {
                group: {
                    "total": len(items),
                    "same_text": sum(text[k]["output"] == base_text[k]["output"] for k in items),
                    "same_formatted_fields": sum(scores[name][k]["formatted"] == scores["base"][k]["formatted"]
                                                 for k in items),
                }
                for group, items in (("main", cases), ("probes", probes))
            }
        if name in REFERENCE:
            ref = reference["runs"][name]
            check(all(ref[k] == metrics[name][k] for k in ("formatted", "diagnostics")), f"reference drift: {name}")
        if name != "base":
            runs[name].update(lr=train["optimizer"]["lr"], supervised_tokens=train["supervised_tokens"],
                              training_receipt_sha256=sha256(source / "train" / name / "train-receipt.json"),
                              adapter_sha256=train["artifact_sha256"])

    decision = rank_candidates(metrics, list(trials), load_json(PROJECT / "difference-protocol-v2.json"))
    selected = decision["selected"]
    transitions = {}
    for name, trial in trials.items():
        for prior in ("base", trial["arm"]):
            comparison = {
                key: changes(scores[prior], scores[name], subset)
                for key, subset in (("main", cases), ("probes", probes))
            }
            comparison["direct_on_shared_exact_reads"] = shared_reads(scores[prior], scores[name], cases)
            transitions[f"{prior}_to_{name}"] = comparison
    paired = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                     for row in paired_rows(cases, probes, scores)).encode("utf-8")
    summary = {
        "scope": "Repeat development comparison. No independent evaluation or release decision.",
        "study_sha256": STUDY_SHA256, "prior_selection_sha256": study["reference_selection_sha256"],
        "code_sha256": {name: sha256(PROJECT / name) for name in (
            "run_lr_study.py", "run_development_v3.py", "select_lr_study.py", "select_difference_v3.py")},
        "paired_sha256": hashlib.sha256(paired).hexdigest(),
        "selected_sha256": trained[selected]["artifact_sha256"] if selected else None,
        **decision, "runs": runs, "formatted_strict_transitions": transitions,
    }
    return {"paired.jsonl": paired, "selection.json": (json.dumps(summary, indent=2) + "\n").encode("utf-8")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="store_true", help="Verify archived scores without local weight files")
    args = parser.parse_args()
    files = evaluate(args.root, args.replay)
    folder = args.root / "scores/dev"
    if args.replay:
        for name, content in files.items():
            check((folder / name).read_bytes() == content, f"replay mismatch: {name}")
        print("Development replay matches both archived files.")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            (folder / name).write_bytes(content)
        print("Selected on development:", json.loads(files["selection.json"])["selected"])


if __name__ == "__main__":
    main()
