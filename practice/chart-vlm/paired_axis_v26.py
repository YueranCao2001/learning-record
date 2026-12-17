"""Post-decision paired diagnosis of v26. Never changes the candidate or release checks."""
import argparse
from collections import Counter
from pathlib import Path

from range_residual_v25 import coverage
from train_axis_v26 import development
from transfer_axis_v26 import panel, score
from transfer_layout_v19 import (MANIFEST, REFERENCE, archive, changes, check, encode,
                                 lines, load, read_cases, read_run, sha)


ARMS = ("base", "parent", "axis")
FROZEN = "2eadad8d3b77d146a622772dec2c8692e1b3096f8705ff3469c425da771ffb04"


def compare(rows):
    check(rows and len({q["case_id"] for q in rows}) == len(rows), "missing or duplicate case")
    flags, counts = {}, {}
    for name in ARMS:
        obs = {q["case_id"]: q["outputs"][name]["formatted"] for q in rows}
        flags[name] = {k: val["status"] == "correct" for k, val in obs.items()}
        numeric = [q for q in rows if type(obs[q["case_id"]]["observed"]) is int
                   and obs[q["case_id"]]["unit_correct"]]
        errors = Counter(obs[q["case_id"]]["observed"] - q["expected"] for q in numeric)
        check(errors[0] == sum(flags[name].values()), "strict score mismatch")
        counts[name] = dict(correct=errors[0], minus_one=errors[-1], plus_one=errors[1],
                            numeric_and_unit=len(numeric), other_numeric=len(numeric) -
                            errors[0] - errors[1] - errors[-1])
    delta = {k: changes(flags[k], flags["axis"]) for k in ARMS[:-1]}
    for name, entry in delta.items():
        scene = Counter()
        for q in rows:
            key = q["case_id"]
            scene[q["scene"]] += flags["axis"][key] - flags[name][key]
        net = entry["gained"] - entry["lost"]
        check(sum(scene.values()) == net, "scene totals")
        entry["by_scene"] = {str(k): v for k, v in sorted(scene.items())}
        entry["net"] = net
        if len(scene) > 1:
            entry["drop_one_scene_net"] = [net - max(scene.values()), net - min(scene.values())]
    return dict(n=len(rows), arms=counts, axis_vs=delta)


def matched_reads(rows):
    """Same target with/without point labels. All counts require a correct unit."""
    views = {}
    for flag in (False, True):
        part = [q for q in rows if q["task"] == "read" and q["value_labels"] is flag]
        views[flag] = {(q["scene"], q["role"]): q for q in part}
        check(len(part) == len(views[flag]) == 48, "read pair coverage")
    check(views[False].keys() == views[True].keys(), "unmatched reads")
    pairs = [(q, views[True][key]) for key, q in views[False].items()]
    for a, b in pairs:
        check(all(a[k] == b[k] for k in ("values", "expected", "question", "unit",
                                         "top_tick", "chart_type", "tick_step")), "read pair drift")
    result = {}
    for arm in ARMS:
        counts = dict(both=0, neither=0, labels_only=0, axis_only=0)
        for a, b in pairs:
            x, y = (q["outputs"][arm]["formatted"]["status"] == "correct" for q in (a, b))
            counts[("both" if x else "labels_only") if y else ("axis_only" if x else "neither")] += 1
        result[arm] = counts
    return result


def diagnose(rows):
    check(len(rows) == 192, "panel length")
    groups = {}
    for task in ("difference", "read"):
        part = [q for q in rows if q["task"] == task]
        for flag in (False, True):
            subset = [q for q in part if q["value_labels"] is flag]
            check(len(subset) == 48, "stratum missing")
            group = task + ("_labels" if flag else "_axis")
            cuts = {}
            for q in subset:
                cuts.setdefault(str(coverage(q)), []).append(q)
            groups[group] = dict(all=compare(subset), above_eight={n: compare(v)
                                 for n, v in sorted(cuts.items())})
        if task == "read":
            groups["read_total"] = compare(part)
    return dict(groups=groups, read_pairs=matched_reads(rows))


def run(root, replay):
    dev = development(root, True)
    frozen = panel(root)
    check(frozen["manifest"] == FROZEN and frozen["intervals"] == 10, "wrong v26 panel")
    decision = score(root, frozen, True)
    manifest = root / "transfer/data" / MANIFEST
    cases = read_cases(manifest)
    scores, runs, sizes = {}, {}, {}
    for arm in ARMS:
        folder = root / ("extra" if arm == "parent" else "transfer") / arm
        scores[arm], sizes[arm], runs[arm] = read_run(
            folder, cases, load(REFERENCE), dev["adapters"].get(arm), manifest)
        check(sizes[arm] == sizes["base"], "unequal input lengths")
        if arm != "parent":
            check(runs[arm] == decision["runs"][arm], "changed decision input")
    rows = [dict(q, outputs={m: scores[m][k] for m in ARMS}) for k, q in cases.items()]
    original = [dict(q, outputs={m: q["outputs"][m] for m in ("base", "axis")}) for q in rows]
    archive(root / "scores", {"transfer.jsonl": lines(original)}, True)
    report = dict(scope="Descriptive after scoring. No selection. above_eight counts endpoints "
                        "strictly above 8 tick steps. Error = observed minus expected, valid unit only. "
                        "Drop-one ranges are counts, not confidence intervals.",
                  decision=sha(root / "scores/transfer.json"), script=sha(Path(__file__)),
                  runs=runs, **diagnose(rows))
    archive(root / "scores", {"paired.json": encode(report), "paired.jsonl": lines(rows)}, replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for key, result in run(args.root, args.replay)["groups"].items():
        item = result.get("all", result)
        print(key, {n: m["correct"] for n, m in item["arms"].items()})
