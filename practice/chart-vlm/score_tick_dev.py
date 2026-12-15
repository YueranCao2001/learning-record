"""Validate archived inference and score the matched tick study without GPU dependencies."""

import argparse
import hashlib
import json
from pathlib import Path

from inspect_tick_errors import inspect_modes
from prefix_metrics import evaluate
from run_tick_dev import (FREE, MODELS, MODES, PLAN, PROJECT, PROTOCOL, SHARED, check, check_hash, load_json,
                          read_cases, references, selected_ids, sha256, validate_inputs)
from tick_metrics import compare, summarize


PROTOCOL_HASH = "f3e065b769f38e354f1f888733b986c28c5287d6a661c0c881d1cd1417f5cba0"


def verify_run(folder, name, mode, repeated, prior, weights, old, ids):
    path = folder / "predictions.jsonl"
    data = load_json(folder / "run-receipt.json")
    expected = {f: prior[f] for f in ("model_id", "revision", "software", "generation",
                                      "weight_sha256", "model_config")}
    expected.update(model=name, mode=mode, recheck=repeated, cases=len(ids), peft=load_json(PLAN)["peft"],
                    adapter_sha256=weights.get(name), exact_loaded_tensors=0 if name == "base" else 224,
                    protocol_sha256=PROTOCOL_HASH, runner_sha256=sha256(PROJECT / "run_tick_dev.py"),
                    predictions_sha256=sha256(path))
    check(data == expected, f"run receipt mismatch: {folder}")
    rows = read_cases(path)
    check(list(rows) == ids, f"wrong order or subset: {folder}")
    for k, row in rows.items():
        check(row["input_tokens"] == old[k]["input_tokens"] and row["image_grid_thw"] == old[k]["image_grid_thw"]
              and 0 < row["generated_tokens"] <= prior["generation"]["max_new_tokens"]
              and type(row["ends_with_eos"]) is bool and row["output"].startswith(row["first_token"]), k)
        if mode == "original":
            check(all(row[f] == old[k][f] for f in SHARED), "different original: " + k)
    return rows


def joined(cases, probes, by_mode):
    """Keep the three separate model calls together without inferring an internal subtraction."""
    for k, c in cases.items():
        labels = [k + "-high", k + "-low", k]
        data = {}
        for mode, rows in by_mode.items():
            answers = [rows[label] for label in labels]
            data[mode] = dict(values=[r["answer"] for r in answers], units=[r["unit"] for r in answers],
                              status=[r["strict"] for r in answers], raw=[r["raw"] for r in answers])
        yield dict(case_id=k, labelled=c["value_labels"], original_step=c["tick_step"], unit=c["unit"],
                   expected=[(cases | probes)[x]["expected"] for x in labels], outputs=data)


def per_scene(rows, cases, probes):
    reports = {}
    for scene in sorted({r["scene_id"] for r in cases.values()}):
        direct, reads = [{k: v for k, v in group.items() if v["scene_id"] == scene}
                         for group in (cases, probes)]
        sub = {k: rows[k] for k in direct.keys() | reads.keys()}
        s = summarize(sub, direct, reads)["all"]
        reports[scene] = dict(read=s["read"]["strict_correct"], read_invalid=s["read"]["invalid"],
                              read_valid=s["read"]["valid"], read_abs_sum=s["read"]["abs_sum"],
                              direct=s["difference"]["strict_correct"], both=s["both_probes_correct"],
                              triple=s["all_three_correct"])
    return reports


def encode(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def score(root):
    check_hash(PROTOCOL, PROTOCOL_HASH)
    validate_inputs(root / "images.json")
    cases, probes, weights = references()
    primary, repeat = selected_ids(False), selected_ids(True)
    result = dict(scope="Development only. No selection or release change. Repeats excluded from scores.",
                  protocol_sha256=PROTOCOL_HASH, scorer_sha256=sha256(Path(__file__)),
                  model_ids=list(MODELS), primary=len(primary)*len(MODES)*len(MODELS),
                  repeat=len(repeat)*len(MODES)*len(MODELS), replay_ids=repeat, runs={})
    reports = {}
    scenes = {}
    extra = {"scope": "Post hoc sensitivity checks only. Common valid reads for tick alignment. "
                      "Fixed denominator for strict leave-one-scene-out counts.",
             "source_sha256": sha256(PROJECT / "inspect_tick_errors.py"), "models": {}}
    for name in MODELS:
        prior = load_json(FREE[name] / "run-receipt.json")
        old = read_cases(FREE[name] / "predictions.jsonl")
        results, rows, scenes[name] = {}, {}, {}
        for mode in MODES:
            folder = root / "run" / name / mode
            subset = root / "recheck" / name / mode
            raw = verify_run(folder, name, mode, False, prior, weights, old, primary)
            again = verify_run(subset, name, mode, True, prior, weights, old, repeat)
            check(all(again[k] == raw[k] for k in repeat), f"unstable repeat: {name}/{mode}")
            rows[mode], check_scores = evaluate(folder, cases, probes)
            stats = summarize(rows[mode], cases, probes)
            for group, group_stats in stats.items():
                for field in ("read", "difference"):
                    for metric in ("strict_correct", "invalid"):
                        check(group_stats[field][metric] == check_scores[group][field][metric],
                              f"inconsistent counts: {name}/{mode}/{group}")
                check(group_stats["both_probes_correct"] == check_scores[group]["both_probes_correct"],
                      "different joint totals")
            results[mode] = dict(scores=stats, repeated_exact=len(again),
                                 missing_eos=[k for k, r in raw.items() if not r["ends_with_eos"]],
                                 original_match=len(raw) if mode == "original" else None,
                                 receipt_sha256=sha256(folder / "run-receipt.json"),
                                 replay_receipt_sha256=sha256(subset / "run-receipt.json"))
            scenes[name][mode] = per_scene(rows[mode], cases, probes)
        differences = {}
        for key in load_json(PROTOCOL)["comparisons"]:
            before, after = key.split("_to_")
            differences[key] = compare(rows[before], rows[after], cases, probes)
        result["runs"][name] = results
        extra["models"][name] = inspect_modes(rows, probes)
        reports[f"{name}-changes.json"] = encode(differences)
        reports[f"{name}-charts.jsonl"] = b"".join(encode(r) for r in joined(cases, probes, rows))
    reports["scenes.json"] = encode(scenes)
    reports["sensitivity.json"] = (json.dumps(extra, indent=2) + "\n").encode()
    result["reports_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in reports.items()}
    reports["summary.json"] = (json.dumps(result, indent=2) + "\n").encode()
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    content = score(args.root)
    folder = args.root / "scores"
    if not args.replay:
        folder.mkdir()
    for name, data in content.items():
        path = folder / name
        if args.replay:
            check(path.read_bytes() == data, f"replay failed for {name}")
        else:
            path.write_bytes(data)
    print("Verified original answers, first-pass scoring and reversed fresh-load repeats.")
