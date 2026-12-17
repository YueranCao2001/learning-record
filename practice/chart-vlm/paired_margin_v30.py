"""Post-training v30 comparison on the already scored v29 charts. No selection."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import re

from audit_triad_v23 import VIEWS, summarize as triads
from plot_margin_v30 import svg
from scale_teacher_v29 import bins, error
from transfer_layout_v19 import (MANIFEST, P, REFERENCE, REF_SHA, archive, changes, check,
                                 encode, lines, load, read_cases, read_run, sha)


V29 = P/"results/2026-12-17/teacher-v29"
PATH = V29/"transfer/data"/MANIFEST
PINS = {
    "scores/dev.json": "5a505a8f5aac853aa545ec80232b984db0ba41f580b704516a16fb2cdb973379",
    "scores/transfer.json": "14aff83b471e85db0e16e8618566b0711d64cfd5b1a662923a660250f89da16a",
    "scores/transfer.jsonl": "dd78bd0a8dbdcb8c2fa21c51da68ccaad01957df12f5b9db603dd3baaadb43c5",
    "scores/triad.json": "5bffe652718db2004505c5c64d7d67a509cf74b865604e9e3c10bf41c559b818",
    "transfer/data/"+MANIFEST: "41fd6a9fef78d53f002b744226d24f6bb9b431950372ce98c106818b385de14e",
}
ARMS = ("parent", "plain", "margin")
GAPS = ("all", "sub_tick", "at_least_one")


def previous():
    """Reparse the exact v29 align run and compare every original scored answer."""
    check(sha(REFERENCE) == REF_SHA and all(sha(V29/k) == v for k, v in PINS.items()), "v29 input drift")
    decision = load(V29/"scores/transfer.json")
    audit = V29/"transfer/data/audit.json"
    source = load(audit)
    adapter = decision["adapter"]
    check(sha(audit) == decision["audit"] and source["manifest"] == sha(PATH) and
          source["sources"]["development"] == PINS["scores/dev.json"] and decision["candidate"] == "align" and
          adapter == source["sources"]["adapter"] == load(V29/"scores/dev.json")["adapters"]["align"],
          "v29 identity drift")
    cases = read_cases(PATH)
    answers, layout, run = read_run(V29/"transfer/align", cases, load(REFERENCE), adapter, PATH)
    original = read_cases(V29/"scores/transfer.jsonl")
    check(len(cases) == 192 and list(cases) == list(original) == list(answers) == list(layout) and
          run == decision["runs"]["align"] and
          all(answers[k] == original[k]["outputs"]["align"] for k in cases), "v29 answers changed")
    counts = Counter("probes" if q["task"] == "read" else VIEWS[q["value_labels"]]
                     for k, q in cases.items() if answers[k]["formatted"]["status"] == "correct")
    check(counts == {"axis": 2, "labels": 24, "probes": 61} and
          all(counts[k] == v["formatted"]["correct"]["align"] for k, v in decision["metrics"].items()),
          "v29 direct or read counts changed")
    return adapter, cases, answers, layout, run


def identities(dev, parent):
    adapters = dev["adapters"]
    check(dev["candidate"] == "margin" and set(adapters) == set(ARMS) and
          adapters["parent"] == parent, "candidate or parent mismatch")
    for hashes in adapters.values():
        check(set(hashes) == {"adapter_model.safetensors", "adapter_config.json"} and
              all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values()), "bad adapter identity")
    check(len({v["adapter_model.safetensors"] for v in adapters.values()}) == 3, "duplicate weights")
    return adapters


def contrasts(flags):
    result = {}
    for a, b in combinations(ARMS, 2):
        d = changes(flags[a], flags[b])
        d["net"] = d["gained"] - d["lost"]
        result[a+"_to_"+b] = d
    return result


def gap_stats(part):
    models, flags = {}, {}
    for m in ARMS:
        states = {q["case_id"]: error(q, m) for q in part}
        flags[m] = {k: v == "correct" for k, v in states.items()}
        totals = Counter(states.values())
        models[m] = {k: totals[k] for k in ("correct", "under", "over", "invalid")}
    return dict(n=len(part), series=len({q["scene"] for q in part}), models=models, comparisons=contrasts(flags))


def both_views(pairs):
    """One vote per question across its two views. IDs below use the unlabelled case."""
    models, flags = {}, {}
    for m in ARMS:
        labels = {(True, True):"both_correct", (True, False):"axis_only",
                  (False, True):"labels_only", (False, False):"neither"}
        states = {a["case_id"]: labels[tuple(q["outputs"][m]["formatted"]["status"] == "correct"
                                           for q in (a,b))] for a,b in pairs}
        flags[m] = {k: v == "both_correct" for k, v in states.items()}
        totals = Counter(states.values())
        models[m] = {k: totals[k] for k in labels.values()}
    return dict(n=len(pairs), models=models, comparisons=contrasts(flags))


def summarize(rows):
    check(all(set(q["outputs"]) == set(ARMS) for q in rows), "wrong model coverage")
    # The shared audit verifies each question, role, image, operand and strict scoring flag.
    ordered = [dict(q, outputs={m: q["outputs"][m] for m in ARMS}) for q in rows]
    result = triads(ordered)
    for by_arm in result["comparisons"].values():
        for report in by_arm.values():
            for name in ("direct", "read", "triad"):
                d = report[name]
                d["net"] = d["gained"] - d["lost"]
    images = {(q["scene"], q["role"], q["value_labels"]): q for q in ordered}
    buckets = {name: [] for name in (*GAPS, "reads")}
    for q in ordered:
        if q["value_labels"]:
            continue
        b = images[q["scene"], q["role"], True]
        check(q["tick_step"] == b["tick_step"] and q["pair_id"] == b["pair_id"], "pair scale drift")
        if q["task"] == "read":
            buckets["reads"].append((q,b))
        else:
            buckets["all"].append((q,b))
            buckets["sub_tick" if bins(q)["sub_tick"] else "at_least_one"].append((q,b))
    check([len(part) for part in buckets.values()] == [48, 38, 10, 48], "v29 gap coverage changed")
    result["gaps"] = {view: {name: gap_stats([pair[int(flag)] for pair in buckets[name]]) for name in GAPS}
                      for flag, view in VIEWS.items()}
    result["both_views"] = {name: both_views(part) for name, part in buckets.items()}
    return result


def paired(root, replay):
    from train_margin_v30 import development
    parent, cases, old, reference, run = previous()
    dev = development(root, True)
    check(encode(dev) == (root/"scores/dev.json").read_bytes(), "development result changed")
    adapters = identities(dev, parent)
    scores, runs = {"parent": old}, {"parent": run}
    for m in ARMS[1:]:
        scores[m], layout, runs[m] = read_run(root/"post"/m, cases, load(REFERENCE), adapters[m], PATH)
        check(list(scores[m]) == list(cases) and layout == reference, "answer or prompt alignment mismatch")
    rows = [dict(q, outputs={m: scores[m][k] for m in ARMS}) for k, q in cases.items()]
    stats = summarize(rows)
    prior = load(V29/"scores/triad.json")
    check(all(stats["groups"][view]["parent"] == prior["groups"][view]["align"]
              for view in VIEWS.values()), "parent triad mismatch")
    report = dict(scope="Seen v29 charts only. No selection, substitution or retry. Fresh transfer is separate.",
                  definitions="Formatted strict integer and unit. Direct bins compare the true difference to one "
                              "tick step. Both-view changes use unlabelled IDs for the 48 matched questions. "
                              "Triad consistency means hm + ml = hl; it need not imply correct differences.",
                  script=sha(Path(__file__)), plot=sha(Path(__file__).with_name("plot_margin_v30.py")),
                  old=PINS, dev=sha(root/"scores/dev.json"), manifest=sha(PATH), adapters=adapters, runs=runs,
                  **stats)
    archive(root/"scores", {"paired.json": encode(report), "paired.jsonl": lines(rows),
                            "paired.svg": svg(report)}, replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report = paired(args.root, args.replay)
    for view, groups in report["gaps"].items():
        for name, part in groups.items():
            print(view, name, {m: v["correct"] for m, v in part["models"].items()}, "of", part["n"])
