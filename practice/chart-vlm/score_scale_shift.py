"""Verify free answers, same-case changes and common-grid encoder peaks for the scale test."""

import argparse
import hashlib
import json
from pathlib import Path

from build_scale_shift import manifests
from measure_scale_peaks import (
    HASH, MODES, ORIGINAL, PROJECT, PROTOCOL, ROOT, check, check_hash, encoded, geometry, lines,
    load_json, metadata, original_cell, rebuilt, records, sha256,
)
from run_encoder_shift import near
from score_encoder_shift import read_rows
from score_unit_shift import axis_errors, check_probes, paired_rows, point_report, read_cases, score_run
from unit_shift_metrics import analyze

ENC = ROOT.parent / "encoder"
ALL = ("original", *MODES)
GROUPS = (("axis", False), ("labelled", True))


def panel(root, mode, panels):
    folder = ORIGINAL if mode == "original" else root / mode
    data = panels[mode]
    rows = rebuilt(data["hashes"])
    for filename, raw in manifests(rows).items():
        check(hashlib.sha256(raw).hexdigest() == data["files"][filename], "changed manifest")
    cases = {k: v for k, v in rows.items() if v["task"] == "difference"}
    probes = {k: v for k, v in rows.items() if v["task"] == "read"}
    check_probes(cases, probes)
    ref = load_json(ORIGINAL / "run-receipt.json")
    receipt = load_json(folder / "run-receipt.json")
    for field in ("model_id", "revision", "weight_sha256", "runner_sha256", "software", "model_config",
                  "generation", "cases", "gpu"):
        check(ref[field] == receipt[field], f"changed {field}")
    check("adapter_sha256" not in receipt and receipt["cases"] == 144 and
          receipt["manifest_sha256"] == data["files"]["combined.jsonl"], "wrong scale inputs")
    before = read_cases(ORIGINAL / "predictions.jsonl")
    raw = read_cases(folder / "predictions.jsonl")
    grid, added = ([1, 32, 50], 0) if mode == "original" else ([1, 64, 100], 1200)
    check(list(raw) == list(before), "case order changed")
    for k, item in raw.items():
        check(item["input_tokens"] == before[k]["input_tokens"] + added and item["image_grid_thw"] == grid
              and 0 < item["generated_tokens"] <= ref["generation"]["max_new_tokens"], "wrong token budget")
    table, stats = score_run(folder, cases, probes, dict(difference=list(cases), probes=list(probes)))
    groups, edges = analyze(cases, table)
    info = dict(questions=point_report(cases, table), axis_errors=axis_errors(cases, probes, table),
                predictions_sha256=stats["predictions_sha256"], receipt_sha256=sha256(folder / "run-receipt.json"),
                visual_tokens=grid[1]*grid[2]//4,
                generation_seconds=sum(round(x["generation_seconds"]*10000) for x in raw.values()) / 10000,
                groups=groups)
    if mode == "original":
        old = load_json(ROOT / "scores/micro.json")["runs"]["base"]
        check(info["receipt_sha256"] == old["run_receipt_sha256"] and
              all(info[k] == old[k] for k in ("questions", "axis_errors", "predictions_sha256")),
              "changed base evidence")
        check(groups == load_json(ROOT / "scores/base-groups.json"), "changed base groups")
    return cases, probes, table, info, edges


def original_panel():
    ref = load_json(ROOT / "inputs.json")["micro"]
    return dict(hashes={k: v["sha256"] for k, v in ref["images"].items()}, files=ref["files"])


def gate(before, after):
    return dict(
        all_deltas=after["groups"]["axis"]["target"]["all_deltas_correct"] >
                   before["groups"]["axis"]["target"]["all_deltas_correct"],
        all_strict=after["groups"]["axis"]["target"]["both_strict"] >
                   before["groups"]["axis"]["target"]["both_strict"],
        direct=after["questions"]["axis"]["direct_correct"] > before["questions"]["axis"]["direct_correct"],
        reads=after["questions"]["axis"]["probe_correct"] > before["questions"]["axis"]["probe_correct"],
        labelled_direct=after["questions"]["labelled"]["direct_correct"] >=
                        before["questions"]["labelled"]["direct_correct"],
        distractor=after["groups"]["axis"]["distractor"]["all_deltas_correct"] >=
                   before["groups"]["axis"]["distractor"]["all_deltas_correct"])


def strict_changes(records, before, after):
    def ok(table, k):
        return table[k]["formatted"]["status"] == "correct"
    return {key: [k for k in records if ok(before, k) is old and ok(after, k) is not old]
            for key, old in (("gains", False), ("losses", True))}


def score_peaks(root, cases, edges):
    ref = load_json(ORIGINAL / "run-receipt.json")
    check_hash(ENC / "run/micro.jsonl", load_json(PROTOCOL)["encoder_micro_sha"])
    check_hash(ENC / "run/train.jsonl", load_json(PROTOCOL)["encoder_train_sha"])
    first = load_json(root / "peaks/receipt.json")
    second = load_json(root / "recheck/receipt.json")
    check(first["reverse"] is False and second == dict(first, reverse=True), "reverse encodings changed")
    check(first["script"] == sha256(PROJECT / "measure_scale_peaks.py") and first["protocol"] == HASH
          and first["software"] == ref["software"] and first["weights"] == ref["weight_sha256"],
          "wrong peak extraction")
    result = {}
    for mode in ALL:
        if mode == "original":
            peak_rows = read_rows(ENC / "run/micro.jsonl")
        else:
            features = first["features"][mode]
            check(list(features) == list(cases) and len(set(features.values())) == 48, "missing features")
            filename = mode + ".jsonl"
            check_hash(root / "peaks" / filename, first["hashes"][mode])
            if (root / "recheck" / filename).exists():
                check_hash(root / "recheck" / filename, first["hashes"][mode])
            peak_rows = read_rows(root / "peaks" / filename)
        for geom, peak, edge in zip(geometry("micro", cases), peak_rows, edges[mode], strict=True):
            check(geom["ids"] == peak["ids"] == edge["case_ids"], "pair mismatch")
            peaks = (peak["deep_peaks"] + [peak["l2"]["peak"]] if mode == "original" else
                     [original_cell(mode, p) for p in peak["peaks"]])
            check(len(peaks) == 4, "wrong layers")
            edge["located"] = [p is not None and near(p, geom["centers"][geom["moved"]]) for p in peaks]
        result[mode] = {}
        for group, flag in GROUPS:
            rows = [e for e in edges[mode] if e["value_labels"] == flag and e["kind"] != "distractor"]
            result[mode][group] = dict(total=len(rows), hits=[sum(e["located"][i] for e in rows) for i in range(4)],
                                      final_and_direct=sum(e["located"][-1] and e["direct_delta_correct"] for e in rows),
                                      first_and_direct=sum(e["located"][0] and e["direct_delta_correct"] for e in rows))
    return result


def evaluate(root):
    panels = dict(original=original_panel(), **metadata())
    tables, runs, edges, files = {}, {}, {}, {}
    for mode in ALL:
        cases, probes, tables[mode], runs[mode], edges[mode] = panel(root, mode, panels)
    spatial = score_peaks(root, cases, edges)
    summary = dict(scope="Base development diagnostics only. Not an adapter or release test.", protocol=HASH,
                   scorer=sha256(Path(__file__)), layers=["deep5", "deep11", "deep17", "final"],
                   spatial=spatial, contrasts={}, scores={},
                   receipts={r: sha256(root / r / "receipt.json") for r in ("peaks", "recheck")})
    for mode in ALL:
        info = runs[mode]
        summary["scores"][mode] = {k: info[k] for k in ("visual_tokens", "generation_seconds")}
        files[mode + ".json"] = encoded(info)
        files[mode + "-pairs.jsonl"] = lines(edges[mode])
        if mode != "original":
            checks = gate(runs["original"], info)
            change = dict(checks=checks, continue_study=all(checks.values()))
            for group, flag in GROUPS:
                change[group] = {kind: strict_changes([k for k, r in data.items() if r["value_labels"] == flag],
                                                       tables["original"], tables[mode])
                                 for kind, data in (("direct", cases), ("reads", probes))}
            summary["contrasts"][mode] = change
    files["main.jsonl"] = lines(paired_rows(cases, {}, tables))
    files["probes.jsonl"] = lines(paired_rows({}, probes, tables))
    summary["files"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["summary.json"] = encoded(summary)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    scores = evaluate(args.root)
    folder = args.root / "scores"
    if args.replay:
        for name, blob in scores.items():
            check((folder / name).read_bytes() == blob, f"replay mismatch: {name}")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for name, blob in scores.items():
            (folder / name).write_bytes(blob)
    print({k: v["continue_study"] for k, v in json.loads(scores["summary.json"])["contrasts"].items()})
