"""Read-only replay of the primary v30 transfer, then two diagnostic arms.

Parent and plain never substitute for margin, trigger a retry or alter the veto.
"""
import argparse
from pathlib import Path
import re

import transfer_margin_v30 as transfer
from audit_triad_v23 import GAPS, SCENES, answer, group
from transfer_layout_v19 import (MANIFEST, REFERENCE, REF_SHA, SIZES, archive, changes, check,
                                 encode, lines, load, read_cases, read_run, sha)

ARMS = ("base", "parent", "plain", "margin")
PRIMARY = ("base", "margin")
CONTRASTS = (("base", "margin"), ("parent", "margin"), ("plain", "margin"), ("parent", "plain"))


def validate(root, frozen, decision):
    """panel() has replayed development. Bind the four runs to that same decision."""
    folder = root/"scores"
    sources = frozen["sources"]
    check(sha(folder/"dev.json") == sources["development"] and
          (folder/"transfer.json").read_bytes() == encode(decision) and
          decision["audit"] == sha(root/"transfer/data/audit.json") and
          set(decision["runs"]) == set(PRIMARY), "primary decision drift")
    dev = load(folder/"dev.json")
    adapters = dev["adapters"]
    check(decision["candidate"] == sources["candidate"] == "margin" and
          transfer.authorize(dev, "margin") == decision["adapter"] == sources["adapter"] and
          set(adapters) == {"parent", "plain", "margin"} and
          adapters["parent"] == load(transfer.V29/"scores/dev.json")["adapters"]["align"],
          "unexpected candidate or parent")
    for hashes in adapters.values():
        check(set(hashes) == {"adapter_model.safetensors", "adapter_config.json"} and
              all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values()), "bad adapter identity")
    check(len({h["adapter_model.safetensors"] for h in adapters.values()}) == 3, "duplicate weights")
    return {"base": None, **adapters}


def collect(root, frozen, decision, adapters):
    path = root/"transfer/data"/MANIFEST
    check(sha(REFERENCE) == REF_SHA and sha(path) == frozen["manifest"], "transfer inputs changed")
    cases, ref = read_cases(path), load(REFERENCE)
    runs, scores = {}, {}
    for arm in (*PRIMARY, "parent", "plain"):
        folder = root/("transfer" if arm in PRIMARY else "extra")/arm
        scores[arm], layout, runs[arm] = read_run(folder, cases, ref, adapters[arm], path)
        if arm == "base":
            reference = layout
        check(len(cases) == 192 and list(scores[arm]) == list(cases) == list(layout) and
              layout == reference, "missing answer or different prompt")
        if arm in PRIMARY:
            check(runs[arm] == decision["runs"][arm], "changed official run")
    def joined(names):
        return [dict(q, outputs={arm: scores[arm][k] for arm in names}) for k, q in cases.items()]
    check(lines(joined(PRIMARY)) == (root/"scores/transfer.jsonl").read_bytes(), "official answers changed")
    return joined(ARMS), runs


def pair_reads(rows):
    """Join each gap to its two independent reads on exactly the same view."""
    pairs = {}
    for chart in group(rows, ARMS).values():
        scores = {m: answer(chart, m) for m in ARMS}
        for key in GAPS:
            pairs[chart[key]["case_id"]] = dict(
                read_ids=[chart[k]["case_id"] for k in key],
                both_reads={m: key in scores[m]["both_reads"] for m in ARMS})
    return [dict(q, **pairs.get(q["case_id"], {})) for q in rows]


def flags(rows, arm):
    return {q["case_id"]: q["outputs"][arm]["formatted"]["status"] == "correct" for q in rows}


def metrics(rows):
    return dict(n=len(rows), correct={m: sum(flags(rows, m).values()) for m in ARMS})


def compare(rows, left, right):
    before, after = flags(rows, left), flags(rows, right)
    result = changes(before, after)
    result["net"] = result["gained"] - result["lost"]
    by_scene = {}
    for i in SCENES:
        ids = [q["case_id"] for q in rows if q["scene"] == i]
        gained = sum(after[k] and not before[k] for k in ids)
        lost = sum(before[k] and not after[k] for k in ids)
        by_scene[str(i)] = dict(gained=gained, lost=lost, net=gained-lost)
    scenes = list(by_scene.values())
    check(sum(q["net"] for q in scenes) == result["net"], "series delta mismatch")
    result["clusters"] = dict(improved=sum(q["net"] > 0 for q in scenes),
                              tied=sum(q["net"] == 0 for q in scenes),
                              worse=sum(q["net"] < 0 for q in scenes),
                              mixed=sum(q["gained"] > 0 and q["lost"] > 0 for q in scenes),
                              by_scene=by_scene)
    return result


def observer_groups(part, observer):
    """Keep the same observer-defined subset for all four direct answer counts."""
    groups = {}
    for name, state in (("both", True), ("other", False)):
        block = [q for q in part if q["both_reads"][observer] is state]
        gains = {m+"_to_margin": changes(flags(block, m), flags(block, "margin"))
                 for m in ("base", "parent", "plain")}
        groups[name] = dict(**metrics(block), comparisons=gains)
    return groups


def recoveries(part, control):
    """Of answers correct for base but lost by a control, which does margin restore?"""
    base, before, after = (flags(part, m) for m in ("base", control, "margin"))
    lost = [k for k in base if base[k] and not before[k]]
    restored = [k for k in lost if after[k]]
    additional = [k for k in base if base[k] and before[k] and not after[k]]
    return dict(lost_by_control=len(lost), restored=len(restored), still_wrong=len(lost)-len(restored),
                new_losses=len(additional), restored_ids=restored, new_loss_ids=additional)


def summarize(rows):
    """Return diagnostics plus 192 individual scored questions with matched endpoint IDs."""
    paired = pair_reads(rows)
    parts = {name: [] for name in SIZES}
    for q in paired:
        key = "probes" if q["task"] == "read" else ("labels" if q["value_labels"] else "axis")
        parts[key].append(q)
    check({k: len(v) for k, v in parts.items()} == SIZES, "missing transfer stratum")
    observers = {k: {m: observer_groups(parts[k], m) for m in ARMS} for k in ("axis", "labels")}
    recover = {m: {k: recoveries(part, m) for k, part in parts.items()} for m in ("parent", "plain")}
    # The pooled summaries are descriptive only. The original three vetoes stay separate.
    parts["direct"] = [q for q in paired if q["task"] == "difference"]
    parts["all"] = paired
    contrasts = {a+"_to_"+b: {k: compare(part, a, b) for k, part in parts.items()} for a, b in CONTRASTS}
    return dict(metrics={k: metrics(part) for k, part in parts.items()},
                comparisons=contrasts, observers=observers, recovery=recover), paired


def contrast(root, replay):
    # Do not generate a panel or make an initial decision, even in write mode.
    check((root/"scores/transfer.json").is_file(), "missing primary transfer decision")
    frozen = transfer.panel(root, None)
    decision = transfer.score(root, frozen, True)
    adapters = validate(root, frozen, decision)
    rows, runs = collect(root, frozen, decision, adapters)
    stats, paired = summarize(rows)
    for key in SIZES:
        original = decision["metrics"][key]["formatted"]
        change = stats["comparisons"]["base_to_margin"][key]
        check({m: stats["metrics"][key]["correct"][m] for m in PRIMARY} == original["correct"] and
              {k: change[k] for k in original["changes"]} == original["changes"], "primary metrics changed")
    target = root/"scores"
    report = dict(scope="Post-transfer diagnosis only. Parent and plain cannot replace margin, prompt "
                        "a retry, alter the primary decision, or authorize further evaluation.",
                  definitions="Strict formatted integer and unit. A cluster is one series across both views. "
                              "Improved, tied and worse use net correct counts. Mixed means both gains and "
                              "losses. Observer groups use the two independent responses on the same chart "
                              "and target pair. Recovery counts only answers originally correct for base.",
                  script=sha(Path(__file__)), transfer=sha(target/"transfer.json"),
                  dev=sha(target/"dev.json"), manifest=frozen["manifest"], adapters=adapters, runs=runs,
                  original_checks=decision["transfer_checks"], **stats)
    archive(target, {"contrast.json": encode(report), "contrast.jsonl": lines(paired)}, replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = contrast(args.root, args.replay)
    for key in SIZES:
        print(key, result["metrics"][key]["correct"])
        for comparison in ("parent_to_margin", "plain_to_margin"):
            diff = result["comparisons"][comparison][key]
            print(comparison, f'+{diff["gained"]}/-{diff["lost"]}', "net", diff["net"])
