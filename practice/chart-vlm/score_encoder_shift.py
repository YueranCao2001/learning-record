"""Recompute the spatial readout, direction checks and independent answer cross-tab."""

import argparse
import json
from pathlib import Path

from run_encoder_shift import (GRIDS, METRICS, PLAN_FILE, PROJECT, ROOT, check, check_hash, choose,
                               geometry, load_json, near, records, sha256, stable)
from score_unit_shift import encoded

ENCODER_PLAN = "8dc8fc0e9f206d38ba38dd64559a191efa2f89c59bb8f3fd8d1ac2d6274926e5"
NAMES = ("base", "space", "unit")


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def validate(row, expected, split):
    check(all(row[k] == v for k, v in json.loads(json.dumps(expected)).items()), "pair geometry")
    h, w = GRIDS[split]

    def valid(p):
        return len(p) == 2 and all(type(i) == int and 0 <= i < limit for i, limit in zip(p, (h, w)))

    check(10 < row["blank_cells"] < h*w and len(row["deep_peaks"]) == 3
          and all(valid(p) for p in row["deep_peaks"]), "grid error")
    for name in METRICS:
        d = row[name]
        check(valid(d["peak"]) and len(d["windows"]) == 5 and 0 < d["maximum"] < float("inf"),
              "invalid spatial summary")
        check(all(0 <= x <= d["maximum"] for x in d["windows"] + [d["background"]]), "invalid distance")
        for i, center in enumerate(row["centers"]):
            if near(d["peak"], center):
                check(d["windows"][i] == d["maximum"], "peak inconsistent with window")
    if split == "micro" and row["kind"] != "distractor":
        check(abs(row["direction_score"]) <= 1.00001, "direction range")
    else:
        check("direction_score" not in row, "unexpected direction score")


def location(row, metric):
    return near(row[metric]["peak"], row["centers"][row["moved"]])


def summarize(rows, metric):
    hits, restricted, above, blank, alternate = 0, 0, 0, 0, 0
    deep = [0, 0, 0]
    for r in rows:
        hits += location(r, metric)
        i = r["moved"]
        values = r[metric]["windows"]
        restricted += values[i] > max(values[:i] + values[i+1:])
        above += values[i] > r[metric]["background"]
        blank += r[metric]["maximum"] == r[metric]["background"]
        alternate += location(r, next(name for name in METRICS if name != metric))
        for j, p in enumerate(r["deep_peaks"]):
            deep[j] += near(p, r["centers"][i])
    signed = [r for r in rows if "direction_score" in r]
    return dict(total=len(rows), global_hits=hits, other_metric_hits=alternate,
                peak_on_background_or_tie=blank, moved_above_other_four=restricted, moved_above_background=above,
                deep_l2_hits=deep, crossed_grid_rows=sum(r["crossed"] for r in rows),
                direction_hits=sum(r["delta"] * r["direction_score"] > 0 for r in signed) if signed else None)


def cross_tab(rows, answers, metric):
    """No scoring thresholds are decided by the prior responses."""
    result = {}
    for label, test in (("global", lambda r: location(r, metric)),
                        ("first_branch", lambda r: near(r["deep_peaks"][0], r["centers"][r["moved"]]))):
        subset = [answers[tuple(r["ids"])] for r in rows if test(r)]
        result[label] = dict(located=len(subset), target_delta_correct=sum(r["target_delta_correct"] for r in subset),
                             direct_delta_correct=sum(r["direct_delta_correct"] for r in subset),
                             all_deltas_correct=sum(r["all_deltas_correct"] for r in subset))
    return result


def report(root):
    check_hash(PLAN_FILE, ENCODER_PLAN)
    cases = records()
    receipt = load_json(root / "run/receipt.json")
    repeat = load_json(root / "recheck/receipt.json")
    check(receipt["repeat"] is False and repeat == dict(receipt, repeat=True), "reverse run differs")
    ref = load_json(ROOT / "micro/base/run-receipt.json")
    check(receipt["protocol"] == ENCODER_PLAN and receipt["revision"] == ref["revision"]
          and receipt["weights"] == ref["weight_sha256"] and receipt["software"] == ref["software"]
          and receipt["source"] == sha256(PROJECT / "run_encoder_shift.py"), "wrong model or code")
    edges = {}
    for split, panel in cases.items():
        features = receipt["features"][split]
        check(list(features) == list(panel) and len(set(features.values())) == len(panel)
              and all(len(x) == 64 for x in features.values()), "missing feature signatures")
        name = split + ".jsonl"
        check_hash(root / "run" / name, receipt["files"][name])
        if (root / "recheck" / name).exists():
            check_hash(root / "recheck" / name, receipt["files"][name])
        edges[split] = read_rows(root / "run" / name)
        for row, target in zip(edges[split], geometry(split, panel), strict=True):
            validate(row, target, split)
    metric, counts = choose(edges["train"])
    check(metric == receipt["chosen"] and counts == receipt["train_hits"], "changed metric choice")
    output = dict(scope="Diagnostic only. Localization is distinct from exact decoding.",
                  protocol=ENCODER_PLAN, scorer=sha256(Path(__file__)), metric=metric, train_hits=counts,
                  receipts={s: sha256(root / s / "receipt.json") for s in ("run", "recheck")},
                  training=summarize(edges["train"], metric), stable=stable(edges["micro"], metric))
    answers = {}
    for name in NAMES:
        raw = read_rows(ROOT / "scores" / f"{name}-pairs.jsonl")
        check([r["case_ids"] for r in raw] == [r["ids"] for r in edges["micro"]], "wrong answer order")
        answers[name] = {tuple(r["case_ids"]): r for r in raw}
    for group, labelled in (("axis", False), ("labelled", True)):
        group_rows = [r for r in edges["micro"] if r["labelled"] is labelled]
        target = [r for r in group_rows if r["kind"] != "distractor"]
        scenes = sorted({r["ids"][0][:-3] for r in target})
        sub = dict(target=summarize(target, metric),
                   scenes={s: summarize([r for r in target if r["ids"][0][:-3] == s], metric) for s in scenes},
                   answers={k: cross_tab(target, v, metric) for k, v in answers.items()})
        for kind in ("widen", "narrow", "distractor"):
            sub[kind] = summarize([r for r in group_rows if r["kind"] == kind], metric)
        output[group] = sub
    return encoded(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = report(args.root)
    path = args.root / "summary.json"
    if args.replay:
        check(path.read_bytes() == data, "encoder summary mismatch")
    else:
        with path.open("xb") as f:
            f.write(data)
    print("Stable on unlabelled targets:", json.loads(data)["stable"])
