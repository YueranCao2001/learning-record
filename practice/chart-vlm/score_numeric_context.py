"""Screen the two numeric-context LoRAs on original v3 development questions."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from score_point_training import (
    ARCHIVE, DATA, PANELS, PROJECT, changes, check, check_hash, check_probes, check_training,
    compare_to_base, evidence, group_cases, json_lines, load_json, paired_rows, point_report,
    prediction_signature, rank_candidates, read_cases, score_run, sha256, verify_inputs,
)
from train_numeric_context import audit_receipt, reference_data

PLAN = PROJECT / "numeric-protocol.json"
DIGEST = "912027c64ced0034ff84602be95a992c513d6ca0fac09959df4a37099c0056f5"
ARMS = ("space", "digits")


def training(root, replay):
    check_hash(PLAN, DIGEST)
    plan = load_json(PLAN)
    for name, digest in plan["files"].items():
        check_hash(PROJECT / name, digest)
    ref, pf, cases = reference_data()
    config = plan["training"].copy()
    check(tuple(config["order"]) == ARMS, "candidate order changed")
    config["manifest_sha256"] = dict.fromkeys(ARMS, config["manifest_sha256"])
    prior = load_json(ARCHIVE / "scores/selection.json")
    audit = {"compact": prior["training"]["distractor"]}
    check(audit["compact"]["adapter_sha256"] == ref["artifact_sha256"], "wrong compact control")
    for arm in ARMS:
        run = check_training(root, arm, config, list(cases), pf, replay)
        audit_receipt(run, arm, ref, cases)
        audit[arm] = dict(receipt_sha256=sha256(root / "train" / arm / "train-receipt.json"),
                          adapter_sha256=run["artifact_sha256"],
                          supervised_tokens=run["supervised_tokens"], mask_policy=run["mask_policy"])
    check(len({row["adapter_sha256"]["adapter_model.safetensors"] for row in audit.values()}) == 3,
          "duplicate weights")
    return audit


def absolute_errors(keys, cases, table):
    """Report coverage alongside error. Do not silently give credit for missing outputs."""
    errors, missing = [], []
    for k in keys:
        row = table[k]["formatted"]
        value = row["observed"]
        if row["status"].startswith("invalid_") or not row["unit_correct"] or type(value) not in (int, float):
            missing.append(k)
        else:
            errors.append(abs(value - cases[k]["expected"]))
    return dict(total=len(keys), valid=len(errors), invalid=missing, sum_abs=sum(errors),
                mae=sum(errors) / len(errors) if errors else None)


def axis_errors(cases, probes, table):
    keys = [k for k, row in cases.items() if row["value_labels"] is False]
    reads = [k + "-" + side for k in keys for side in ("high", "low")]
    return {"difference": absolute_errors(keys, cases, table),
            "reads": absolute_errors(reads, probes, table)}


def panel(root, split, audit):
    manifest, extra = (DATA[split] / f"{stem}.jsonl" for stem in ("manifest", "probes"))
    cases, probes = read_cases(manifest), read_cases(extra)
    if split == "dev":
        role, groups = group_cases(cases, probes)
        check(role == "dev", "unexpected primary split")
    else:
        check(split == "points", "unknown panel")
        check_probes(cases, probes)
        groups = {"difference": list(cases), "probes": list(probes)}
    folders = {"base": PANELS[split], "compact": ARCHIVE / split / "distractor",
               **{arm: root / split / arm for arm in ARMS}}
    check(load_json(folders["base"] / "run-receipt.json")["manifest_sha256"] ==
          load_json(PLAN)["panels"][split], "changed baseline manifest")
    previous = load_json(ARCHIVE / "scores/selection.json")[split]["runs"]
    metrics, scores, result = {}, {}, {}
    signature = prediction_signature(folders["base"])
    for name, folder in folders.items():
        if name != "base":
            args = SimpleNamespace(manifest=manifest, protocol=PROJECT / "release-protocol-v1.json",
                                   base=folders["base"], candidate=folder)
            verified = verify_inputs(args, extra, len(cases) + len(probes))
            check(verified["adapter_sha256"] == audit[name]["adapter_sha256"], f"wrong weights: {name}")
        check(prediction_signature(folder) == signature, f"changed model inputs: {name}")
        table, stats = score_run(folder, cases, probes, groups)
        scores[name], metrics[name] = table, stats
        if split == "dev":
            result[name] = evidence(table, stats, cases)
        else:
            result[name] = dict(questions=point_report(cases, table),
                                axis_errors=axis_errors(cases, probes, table),
                                predictions_sha256=stats["predictions_sha256"])
        result[name]["run_receipt_sha256"] = sha256(folder / "run-receipt.json")
        if name in ("base", "compact"):
            old = previous["base" if name == "base" else "distractor"]
            for key in ("predictions_sha256", "run_receipt_sha256"):
                check(result[name][key] == old[key], f"{name}: changed control {key}")
    contrasts = {}
    for name in ARMS:
        contrasts[name] = {}
        for ref in ("base", "compact") + (("space",) if name == "digits" else ()):
            delta = compare_to_base(cases, probes, scores[ref], scores[name])
            delta["probe_strict"] = changes(scores[ref], scores[name], probes)
            contrasts[name][ref] = delta
    summary = dict(runs=result, vs=contrasts)
    if split == "points":
        def improves(name):
            return all(result[name]["questions"]["axis"][k] > result["base"]["questions"]["axis"][k]
                       for k in ("direct_correct", "probe_correct"))
        summary["joint_axis_gain"] = {name: improves(name) for name in ARMS}
        summary["common_axis_errors"] = {}
        for task, items in (("reads", probes), ("difference", cases)):
            excluded = {k for r in result.values() for k in r["axis_errors"][task]["invalid"]}
            common = [k for k, row in items.items() if row["value_labels"] is False and k not in excluded]
            summary["common_axis_errors"][task] = dict(
                excluded=sorted(excluded), runs={n: absolute_errors(common, items, t) for n, t in scores.items()})
    return metrics, summary, json_lines(paired_rows(cases, probes, scores))


def evaluate(root, replay):
    audit = training(root, replay)
    scores, primary, dev_rows = panel(root, "dev", audit)
    selection = rank_candidates(scores, ARMS, load_json(PROJECT / "difference-protocol-v2.json"))
    # Never select on the additional charts, their probes or derived metrics.
    _, diagnostic, points_rows = panel(root, "points", audit)
    files = {"dev.jsonl": dev_rows, "points.jsonl": points_rows}
    report = dict(scope="Development only. Separate point diagnostics do not determine selection.",
                  protocol_sha256=DIGEST, score_code_sha256=sha256(Path(__file__)), training=audit,
                  **selection, selected_sha256=audit.get(selection["selected"], {}).get("adapter_sha256"),
                  paired_sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                  dev=primary, points=diagnostic)
    files["selection.json"] = (json.dumps(report, ensure_ascii=False, indent=1) + "\n").encode()
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    output = evaluate(args.root, args.replay)
    folder = args.root / "scores"
    if args.replay:
        for filename, blob in output.items():
            check((folder / filename).read_bytes() == blob, f"replay mismatch: {filename}")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for filename, blob in output.items():
            (folder / filename).write_bytes(blob)
    print("Selected on original dev:", json.loads(output["selection.json"])["selected"])
