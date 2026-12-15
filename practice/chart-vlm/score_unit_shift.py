"""Score the frozen v3 panel first. Keep the two point panels diagnostic only."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from audit_unit_pixels import check_evidence
from build_unit_shift import ROOT, lines
from score_numeric_context import (
    DATA, PANELS, PROJECT, axis_errors, changes, check, check_hash, check_probes, check_training,
    compare_to_base, evidence, group_cases, load_json, paired_rows, point_report, prediction_signature,
    rank_candidates, read_cases, score_run, sha256, verify_inputs,
)
from train_numeric_context import reference_data
from train_unit_shift import CONTROL, audit, prepare
from unit_shift_metrics import analyze

PLAN = PROJECT / "unit-shift-protocol.json"
PLAN_HASH = "4fd56f55c1c8ef5f253cb1290a5ae401a2bbf250a940eaa1968f8556a23697c6"
PIXEL_HASH = "93171bbafd902f74065b4e74cda4e19fc1750c43886fbf9b6b7ba102567f2707"
PRIOR = ROOT.parent / "numeric"
NAMES = ("base", "space", "unit")


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()


def distribution(cases):
    gaps = [r["expected"] for r in cases.values() if r["task"] == "difference"]
    return dict(range=[min(gaps), max(gaps)], distinct=len(set(gaps)), one_digit=sum(v < 10 for v in gaps),
                frequencies=dict(sorted(Counter(gaps).items())))


def training(root, replay):
    check_hash(PLAN, PLAN_HASH)
    plan = load_json(PLAN)
    for file, digest in plan["files"].items():
        check_hash(PROJECT / file, digest)
    _, pf, records, manifest = prepare()
    cases = records["train"]
    run = check_training(root, "unit", plan["training"], list(cases), pf, replay)
    audit(run, pf, cases, manifest)
    old = reference_data()[2]
    control = load_json(CONTROL)
    stats = dict(unit=distribution(cases), space=distribution(old),
                 unit_tokens=run["supervised_tokens"], space_tokens=control["supervised_tokens"],
                 changed_images=sum(cases[k]["image_sha256"] != old[k]["image_sha256"]
                                    for k in cases if cases[k]["task"] == "difference"),
                 changed_answers=sum(cases[k]["expected"] != old[k]["expected"] for k in cases),
                 unit_receipt=sha256(root / "train/unit/train-receipt.json"),
                 space_receipt=sha256(CONTROL), unit_adapter=run["artifact_sha256"],
                 space_adapter=control["artifact_sha256"])
    return stats, records["micro"]


def run_folders(root, split):
    if split == "micro":
        return {name: root / split / name for name in NAMES}
    return {"base": PANELS[split], "space": PRIOR / split / "space", "unit": root / split / "unit"}


def compare_panel(root, split, train, data):
    folders = run_folders(root, split)
    manifest, extra = data / "manifest.jsonl", data / "probes.jsonl"
    cases, probes = read_cases(manifest), read_cases(extra)
    if split == "dev":
        role, groups = group_cases(cases, probes)
        check(role == "dev", "primary role")
    else:
        check_probes(cases, probes)
        groups = {"difference": list(cases), "probes": list(probes)}
    pinned = load_json(PLAN)["panels"][split]
    previous = load_json(PRIOR / "scores/selection.json")
    signature = prediction_signature(folders["base"])
    tables, scores, results, contrasts = {}, {}, {}, {}
    for name, folder in folders.items():
        receipt = folder / "run-receipt.json"
        check(load_json(receipt)["manifest_sha256"] == pinned, f"{name}: panel fingerprint")
        if name != "base":
            args = SimpleNamespace(base=folders["base"], candidate=folder, manifest=manifest,
                                   protocol=PROJECT / "release-protocol-v1.json")
            run = verify_inputs(args, extra, len(cases) + len(probes))
            check(run["adapter_sha256"] == train[name + "_adapter"], f"adapter mismatch: {name}")
        check(prediction_signature(folder) == signature, f"changed input: {name}")
        table, metrics = score_run(folder, cases, probes, groups)
        tables[name], scores[name] = table, metrics
        if split == "dev":
            result = evidence(table, metrics, cases)
        else:
            result = dict(questions=point_report(cases, table), axis_errors=axis_errors(cases, probes, table),
                          predictions_sha256=metrics["predictions_sha256"])
        result["run_receipt_sha256"] = sha256(receipt)
        if split != "micro" and name != "unit":
            check(result == previous[split]["runs"][name], f"changed control: {split}/{name}")
        results[name] = result
    for name in ("base", "space"):
        delta = compare_to_base(cases, probes, tables[name], tables["unit"])
        delta["probe_strict"] = changes(tables[name], tables["unit"], probes)
        contrasts[name] = delta
    return cases, probes, scores, tables, dict(runs=results, unit_vs=contrasts)


def check_anchors(root, records):
    """A changed anchor reply (including whitespace) is a repeat failure."""
    prior = run_folders(root, "points")
    anchors = {k: k.replace("unit-dev-", "point-dev-") for k, row in records.items() if row["variant"][0] == "0"}
    check(len(anchors) == 48, "expected 16 anchor images with three questions")
    for name, folder in run_folders(root, "micro").items():
        before = read_cases(prior[name] / "predictions.jsonl")
        now = read_cases(folder / "predictions.jsonl")
        for key, old in anchors.items():
            check(all(before[old][k] == now[key][k] for k in
                      ("output", "generated_tokens", "image_grid_thw", "input_tokens")),
                  f"{name}: anchor drift at {key}")
    return {name: len(anchors) for name in NAMES}


def improved_tracking(summaries):
    axis = {k: summaries[k]["axis"] for k in NAMES}
    return all(
        all(axis["unit"]["target"][k] > axis[name]["target"][k] for k in ("all_deltas_correct", "both_strict"))
        and axis["unit"]["distractor"]["all_deltas_correct"] >= axis[name]["distractor"]["all_deltas_correct"]
        for name in ("base", "space"))


def diagnostic(root, train, records):
    check_hash(root / "pixels.json", PIXEL_HASH)
    pixels = load_json(root / "pixels.json")
    check_evidence(pixels, records)
    # Recover deterministic JSONL from the archived image hashes, no PNG or model needed.
    with TemporaryDirectory() as tmp:
        data = Path(tmp)
        for name, task in (("manifest", "difference"), ("probes", "read")):
            (data / (name + ".jsonl")).write_bytes(lines(v for v in records.values() if v["task"] == task))
        cases, probes, _, tables, summary = compare_panel(root, "micro", train, data)
    anchors = check_anchors(root, records)
    files = {"micro-main.jsonl": lines(paired_rows(cases, {}, tables)),
             "micro-probes.jsonl": lines(paired_rows({}, probes, tables))}
    by_model, counts = {}, {}
    images = load_json(ROOT / "inputs.json")["micro"]["images"]
    for name in NAMES:
        groups, rows = analyze(cases, tables[name])
        for item, pair in zip(rows, pixels["pairs"], strict=True):
            check(item["case_ids"] == pair["ids"] and item["kind"] == pair["kind"], "pixel pair order")
            item["changed_rows"] = pair["changed_rows"]
            if item["kind"] != "distractor":
                right = images[item["case_ids"][1]]
                item.update(target_dy=right["dy"], endpoint=right["position"])
        files[name + "-pairs.jsonl"] = lines(rows)
        files[name + "-groups.json"] = encoded(groups)
        by_model[name] = groups
        counts[name] = {
            k: {kind: [group[j] for j in ("total", "all_deltas_correct", "both_strict")]
                for kind, group in g.items()} for k, g in groups.items() if k != "all"}
    summary.update(anchor_matches=anchors, pixels_sha256=PIXEL_HASH,
                   columns=["total", "all_deltas_correct", "both_strict"], paired=counts,
                   improved_tracking=improved_tracking(by_model))
    files["micro.json"] = encoded(summary)
    return files, summary["improved_tracking"]


def evaluate(root, replay):
    train, records = training(root, replay)
    cases, probes, metrics, tables, primary = compare_panel(root, "dev", train, DATA["dev"])
    selection = rank_candidates(metrics, ["unit"], load_json(PROJECT / "difference-protocol-v2.json"))
    files = {"dev.jsonl": lines(paired_rows(cases, probes, tables))}
    # Selection is fixed before either diagnostic panel is scored.
    cases, probes, _, tables, points = compare_panel(root, "points", train, DATA["points"])
    files["points.jsonl"] = lines(paired_rows(cases, probes, tables))
    axis = {name: scores["questions"]["axis"] for name, scores in points["runs"].items()}
    points["joint_axis_gain"] = all(axis["unit"][key] > axis["base"][key]
                                    for key in ("probe_correct", "direct_correct"))
    extra, tracking = diagnostic(root, train, records)
    files.update(extra)
    summary = dict(scope="Original v3 dev only. Other panels are diagnostic.",
                   protocol_sha256=PLAN_HASH, scorer_sha256=sha256(Path(__file__)), training=train,
                   **selection, selected_sha256=train["unit_adapter"] if selection["selected"] else None,
                   dev=primary, points=points, improved_tracking=tracking,
                   diagnostics_sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    files["selection.json"] = encoded(summary)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.root, args.replay)
    folder = args.root / "scores"
    if args.replay:
        for filename, blob in result.items():
            check((folder / filename).read_bytes() == blob, f"replay mismatch: {filename}")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for filename, blob in result.items():
            (folder / filename).write_bytes(blob)
    final = json.loads(result["selection.json"])
    print("Original dev selection:", final["selected"], "Improved tracking:", final["improved_tracking"])
