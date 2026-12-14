"""Screen the matched training arms on v3 only. Audit point interventions separately."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from compare_release import load_json, sha256
from point_metrics import analyze
from run_development_v3 import check_hash
from run_point_training import ARCHIVE, ARMS, DAY, PANELS, PLAN, PROJECT, frozen
from score_dev import read_cases
from score_difference_v2 import check_probes, group_cases, score_run, verify_inputs
from score_point_dev import breakdown, compare_to_base, json_lines, subtract
from select_difference_v3 import changes, check, check_training, rank_candidates
from select_lr_study import evidence, paired_rows, prediction_signature


PLAN_SHA256 = "fb2a6664586628c1ae2e2333f6222da6d3e88202d5d85d426c4ddbf0460b991f"
DATA = {"dev": DAY / "v3/data/dev", "points": DAY / "v3-points/data"}


def training_manifest(arm, cfg):
    pieces = [(ARCHIVE / f"data/{arm}-{i:02}.jsonl").read_bytes() for i in range(1, 5)]
    check(all(len(b.splitlines()) == 48 for b in pieces), f"{arm}: manifest part length")
    blob = b"".join(pieces)
    check(hashlib.sha256(blob).hexdigest() == cfg["manifest_sha256"][arm], f"{arm}: input digest")
    return [json.loads(line) for line in blob.splitlines()]


def match_inputs(a, b):
    """Each repeated chart is either a palette-only or an off-target edit."""
    check(len(a) == len(b) == 192, "wrong sample count")
    images = {}
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        key = left["case_id"]
        variable = {"image_sha256", "image_path", "values", "color"}
        check(left.keys() == right.keys() and all(left[k] == right[k] for k in left.keys() - variable),
              f"questions or labels differ: {key}")
        check(left["split"] == "train" and left["task"] == ("difference" if i < 64 else "read"),
              "unexpected split or task")
        if i < 64:
            images[key] = left, right
            if left["variant"][1] == "0":
                check(left == right, f"shared chart differs: {key}")
            else:
                check(left["image_sha256"] != right["image_sha256"], f"missing intervention: {key}")
        else:
            main, role = key.rsplit("-", 1)
            check(role in ("high", "low"), "unknown point")
            for row, chart in zip((left, right), images[main], strict=True):
                pos = ("high", "low").index(role)
                check(row["image_sha256"] == chart["image_sha256"]
                      and row["read_label"] == chart["operand_labels"][pos]
                      and row["expected"] == chart["operands"][pos], f"wrong read: {key}")
    for key, (left, right) in images.items():
        if left["variant"][1] == "0":
            continue
        original = images[key[:-1] + "0"][0]
        check(left["values"] == original["values"] and left["color"] != original["color"],
              f"invalid palette change: {key}")
        moved = [label for label, before, after in zip(original["labels"], original["values"],
                                                       right["values"], strict=True) if before != after]
        check(right["color"] == original["color"] and moved == [original["distractor_label"]]
              and moved[0] not in original["operand_labels"], f"invalid distractor: {key}")


def training(root, replay):
    check_hash(PLAN, PLAN_SHA256)
    cfg, pf, reference = frozen()
    inputs = {arm: training_manifest(arm, cfg) for arm in ARMS}
    match_inputs(*inputs.values())
    audit = {}
    for arm, rows in inputs.items():
        ids = [r["case_id"] for r in rows]
        check(ids == list(pf["supervised_tokens_by_case"]), "preflight ID mismatch")
        run = check_training(root, arm, cfg, ids, pf, replay)
        for field in ("revision", "weight_sha256", "model_id", "lora", "trainable_parameters",
                      "optimizer", "parameter_sha256_before", "seed", "execution", "steps"):
            check(run[field] == reference[field], f"{arm}: changed {field}")
        for row in run["step_logs"]:
            check(row["supervised_tokens"] == pf["supervised_tokens_by_case"][row["case_id"]],
                  f"{arm}: unmatched supervision at step {row['step']}")
        audit[arm] = {"receipt_sha256": sha256(root / "train" / arm / "train-receipt.json"),
                      "adapter_sha256": run["artifact_sha256"], "supervised_tokens": run["supervised_tokens"]}
    return audit


def point_report(cases, scores):
    derived = subtract(cases, scores)
    report = {}
    for group, labels in (("all", None), ("axis", False), ("labelled", True)):
        keys = [k for k, row in cases.items() if labels is None or row["value_labels"] is labels]
        report[group] = breakdown(keys, scores, derived)
    return report


def contrast(cases, probes, scores):
    summary = {}
    for name in ARMS:
        summary[name] = {}
        for ref in ["base"] + (["palette"] if name == "distractor" else []):
            diff = compare_to_base(cases, probes, scores[ref], scores[name])
            diff["probe_strict"] = changes(scores[ref], scores[name], probes)
            summary[name][ref] = diff
    return summary


def panel(root, split, audit):
    manifest, extra = (DATA[split] / f"{stem}.jsonl" for stem in ("manifest", "probes"))
    cases, probes = read_cases(manifest), read_cases(extra)
    if split == "dev":
        role, groups = group_cases(cases, probes)
        check(role == "dev", "unexpected primary split")
    else:
        check_probes(cases, probes)
        groups = {"difference": list(cases), "probes": list(probes)}
    folders = {"base": PANELS[split], **{a: root / split / a for a in ARMS}}
    metrics, scores, result, edges = {}, {}, {}, []
    baseline = prediction_signature(folders["base"])
    for name, folder in folders.items():
        if name != "base":
            args = SimpleNamespace(manifest=manifest, protocol=PROJECT / "release-protocol-v1.json",
                                   base=folders["base"], candidate=folder)
            verified = verify_inputs(args, extra, len(cases) + len(probes))
            check(verified["adapter_sha256"] == audit[name]["adapter_sha256"], f"wrong weights: {name}")
        check(prediction_signature(folder) == baseline, f"changed model inputs: {name}")
        table, stats = score_run(folder, cases, probes, groups)
        scores[name], metrics[name] = table, stats
        if split == "dev":
            result[name] = evidence(table, stats, cases)
        else:
            direct, rows = analyze(cases, table)
            edges.extend({"model": name, **row} for row in rows)
            result[name] = {"questions": point_report(cases, table), "direct": direct,
                            "predictions_sha256": stats["predictions_sha256"]}
        result[name]["run_receipt_sha256"] = sha256(folder / "run-receipt.json")
    files = {f"{split}.jsonl": json_lines(paired_rows(cases, probes, scores))}
    if edges:
        files["edges.jsonl"] = json_lines(edges)
    return metrics, {"runs": result, "vs": contrast(cases, probes, scores)}, files


def evaluate(root, replay):
    audit = training(root, replay)
    metrics, primary, files = panel(root, "dev", audit)
    selection = rank_candidates(metrics, ARMS, load_json(PROJECT / "difference-protocol-v2.json"))
    # No diagnostic panel result enters a gate or tie-break.
    _, diagnostic, other = panel(root, "points", audit)
    files.update(other)
    report = {
        "scope": "Development only. Point contrasts are diagnostic and not selection data.",
        "protocol_sha256": PLAN_SHA256, "score_code_sha256": sha256(Path(__file__)),
        "training": audit, **selection,
        "selected_sha256": audit.get(selection["selected"], {}).get("adapter_sha256"),
        "paired_sha256": {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()},
        "dev": primary, "points": diagnostic,
    }
    files["selection.json"] = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    files = evaluate(args.root, args.replay)
    target = args.root / "scores"
    if args.replay:
        for name, content in files.items():
            check((target / name).read_bytes() == content, f"replay mismatch: {name}")
        print("Verified primary scores, diagnostic questions, contrasts and selection.")
    else:
        target.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            (target / name).write_bytes(content)
        print("Selected on original dev:", json.loads(files["selection.json"])["selected"])


if __name__ == "__main__":
    main()
