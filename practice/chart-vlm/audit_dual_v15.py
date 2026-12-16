"""Audit the known v12 panel by scene and role. Never change the v15 decision."""
import argparse
from itertools import combinations
from pathlib import Path

from build_ratio_v14 import DAY, PANEL, check, encode, lines, load, panel, sha
from frequency_v13 import analyze
from score_origin_v13 import paired
from score_response_v4 import archive

V13, V14 = DAY/"origin-v13", DAY/"ratio-v14"
PIN = "0e57d5f26b2e331a6cf1864d755d92245c2bea015abe5e25c842cdf171dce18b"
MODELS = ("local", "balanced", "repeat", "dual")
STATES = ("neither", "axis_only", "labels_only", "both")


def view_pairs(rows):
    """The same numerical question without and with labels is one opportunity."""
    index = {}
    for row in rows:
        if row["task"] != "difference":
            continue
        key = (row["scene"], row["role"], row["value_labels"])
        check(key not in index, "duplicate view")
        index[key] = row
    check(len(index) == 96, "expected 96 differences")
    result = {}
    for scene in range(1, 17):
        for role in ("hl", "hm", "ml"):
            key = f"{scene:02d}-{role}"
            a, b = (index.get((scene, role, flag)) for flag in (False, True))
            check(a and b and all(a[k] == b[k] for k in ("unit", "expected", "chart_type", "tick_step")),
                  "mismatched views: "+key)
            answers = {}
            for arm in MODELS:
                x, y = a["outputs"][arm], b["outputs"][arm]
                for out in (x, y):
                    check(type(out["correct"]) is bool and out["correct"] == (out["status"] == "correct"),
                          "inconsistent strict status")
                    check(not out["correct"] or (out["observed"], out["observed_unit"]) == (a["expected"], a["unit"]),
                          "incorrect success")
                answers[arm] = dict(axis=x["observed"], labels=y["observed"],
                                    state=STATES[x["correct"] + 2*y["correct"]])
            result[key] = dict(expected=a["expected"], unit=a["unit"], axis=a["case_id"],
                               labels=b["case_id"], answers=answers)
    return result


def summarize(rows):
    rows = list(rows)
    pairs = view_pairs(rows)
    states = {arm: {k: p["answers"][arm]["state"] for k, p in pairs.items()} for arm in MODELS}
    counts = {arm: {s: list(table.values()).count(s) for s in STATES} for arm, table in states.items()}
    comparisons, transitions = {}, {}
    for a, b in combinations(MODELS, 2):
        name = a+"_to_"+b
        groups = comparisons[name] = analyze(rows, a, b)
        matrix = transitions[name] = {s: {t: [] for t in STATES} for s in STATES}
        for key in pairs:
            matrix[states[a][key]][states[b][key]].append(key)
        for arm in (a, b):
            for view in ("axis", "labels"):
                check(groups[view]["correct"][arm] == counts[arm]["both"]+counts[arm][view+"_only"],
                      "unreconciled strict totals")
    return dict(views=counts, transitions=transitions, comparisons=comparisons,
                scene07={role: pairs["07-"+role] for role in ("hm", "ml")})


def seen(root, replay=False):
    from train_dual_v15 import development
    dev = development(root, True)
    manifest = PANEL/panel.MANIFEST
    prior = V14/"scores/seen.json"
    check(sha(prior) == PIN, "v14 seen scores changed")
    ref = load(prior)
    check(sha(manifest) == ref["panel"] and sha(V14/"scores/dev.json") == ref["dev"],
          "old panel or development changed")
    old = load(V14/"scores/dev.json")["adapters"]
    adapters = dev["adapters"]
    check(adapters["local"] == old["local"], "different v8 parent")
    folders = dict(local=(V13/"post/local", old["local"]), balanced=(V14/"post/balanced", old["balanced"]))
    folders.update({k: (root/"post"/k, adapters[k]) for k in ("repeat", "dual")})
    rows, runs = paired(manifest, folders)
    check(all(runs[k] == ref["runs"][k] for k in ("local", "balanced")), "reference run drift")
    report = dict(scope="Previously seen v12 inputs. Descriptive only, no selection. Views pair 48 differences.",
                  dev=sha(root/"scores/dev.json"), panel=sha(manifest), prior=PIN, runs=runs, **summarize(rows))
    archive(root/"scores", {"seen.json": encode(report), "seen.jsonl": lines(rows)}, replay)
    for arm, counts in report["views"].items():
        print(arm, counts)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    seen(args.root, args.replay)
