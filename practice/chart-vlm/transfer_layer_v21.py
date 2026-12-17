"""v21 transfer veto. Require a failed v20 transfer and a passing late-layer screen.

No predictions participate in scene construction. Preserve v11/v12 question
templates, ranks, chart types, scales, and each gap's relation to one tick.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import re

from transfer_layout_v19 import authorize, inputs as previous_inputs
from transfer_pair_v20 import (
    MANIFEST, SCENES, archive, assign, check, cooccurrences, encode, exclude_seen,
    historical_pairs, lines, load, rank_order, read,
    regression, reload_check, render_panel, replacements, run_panel, sha, templates,
)

ARM, SEED = "late", 211217


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path), ARM)
    from layer_v21 import development
    dev = development(root, True)
    check(authorize(dev, ARM) == adapter and encode(dev) == path.read_bytes(), "development drift")
    previous = root.parent/"pair-v20"
    # development replays the entire amended v20 panel and checks its pinned score digest.
    audit_path = previous/"transfer/data/audit.json"
    audit = load(audit_path)
    result = load(previous/"scores/transfer.json")
    check(result["candidate"] == "pair" and result["audit"] == sha(audit_path) and
          result["may_check_reload"] is False and not all(result["transfer_checks"].values()),
          "v20 must have stopped at transfer")
    prior, train, record = previous_inputs(previous, "pair")
    check(record["adapter"] == result["adapter"] == dev["adapters"]["parent"], "parent identity")
    manifest = previous/"transfer/data"/MANIFEST
    extra = read(manifest)
    check(sha(manifest) == audit["manifest"] and len(extra) == 192 and
          len(historical_pairs(extra)) == 48 and len({tuple(r["values"]) for r in extra}) == 16,
          "v20 coverage")
    sources = dict(development=sha(path), candidate=ARM, adapter=adapter, script=sha(Path(__file__)),
                   parent=record["adapter"], previous_transfer=sha(previous/"scores/transfer.json"),
                   previous_manifest=audit["manifest"], previous_audit=result["audit"])
    return prior + extra, train, sources


def relation(gap, step):
    return (gap > step) - (gap < step)


def variations(triple, step):
    """Enumerate nearest legal alternatives by L1 distance over all three gaps."""
    h, m, l = triple
    a, b = h-m, m-l
    check(0 < a < step and 0 < b < step, "unexpected v11 component")
    for x, y in product(range(1, step), repeat=2):
        if relation(x+y, step) == relation(a+b, step):
            cost = abs(x-a) + abs(y-b) + abs(x+y-a-b)
            yield cost, x, y


def options(ref, positions, blocked, seen, avoid, rng):
    h, _, l = ref["triplet"]
    # Preserve the number of distractors on each side of the three points.
    lower = max((v for v in ref["values"] if v < l), default=0) + 1
    upper = min((v for v in ref["values"] if v > h), default=8*ref["tick_step"]) - 1
    variants = list(variations(ref["triplet"], ref["tick_step"]))
    rng.shuffle(variants)
    ordered = sorted(variants, key=lambda v: v[0])
    choices = []
    for distance, x, y in ordered:
        if upper - x - y < lower:
            continue
        origin = min(l, upper-x-y)
        source = dict(ref, triplet=[origin+x+y, origin+y, origin])
        # replacements excludes prior series, previous targets and training co-occurrences.
        for overlap, values, pairs in replacements(source, positions, blocked, seen, avoid, rng):
            choices.append(((distance, overlap), values, pairs))
    return sorted(choices, key=lambda v: v[0])


def design(prior, train):
    old = templates()
    seen = {tuple(q["values"]) for q in prior if "values" in q}
    blocked = historical_pairs(prior) | cooccurrences(train)
    avoid = cooccurrences(prior)
    rng = Random(SEED)
    choices = {r["scene"]: options(r, SCENES[r["scene"]-1][1], blocked, seen, avoid, rng)
               for r in old[::12]}
    check(len(choices) == 16 and all(choices.values()), "no admissible scene")
    series = assign(choices)
    check(series is not None, "no collision-free assignment")
    rows, changes = [], []
    for ref in old:
        scene, step = ref["scene"], ref["tick_step"]
        values = series[scene]
        triple = [values[k] for k in SCENES[scene-1][1]]
        row = dict(ref, values=values, triplet=triple)
        check(rank_order(row) == rank_order(ref) and len(set(values)) == 5 and
              all(n % step for n in triple) and 0 < min(values) < max(values) < 8*step,
              "changed rank or range")
        for key in ("case_id", "image_id", "image_path", "pair_id"):
            row[key] = ref[key].replace("triangle-v11-", "triangle-v21-")
        if ref["task"] == "difference":
            hi, lo = row["operands"] = [values[i] for i in row["indices"]]
            row["expected"] = hi-lo
            check(hi > lo and relation(hi-lo, step) == relation(ref["expected"], step),
                  "changed per-question gap stratum")
            if not ref["value_labels"] and hi-lo != ref["expected"]:
                changes.append(dict(scene=scene, role=ref["role"], before=ref["expected"], after=hi-lo))
        else:
            row["expected"] = triple["hml".index(ref["role"])]
        rows.append(row)
    check(len(rows) == len({q["case_id"] for q in rows}) == 192, "transfer coverage")
    check(Counter((q["task"], q["value_labels"]) for q in rows) ==
          {(task, labels): 48 for task in ("difference", "read") for labels in (False, True)},
          "stratum sizes")
    targets = {tuple(r["operands"]) for r in rows if r["task"] == "difference"}
    check(len(targets) == 48 and not targets & blocked, "transfer pair contamination")
    check(sum(q["task"] == "difference" and q["expected"] < q["tick_step"] for q in rows) == 76,
          "short-gap count")
    exact = {str(k): sum(cost[0] == 0 for cost, _, _ in v) for k, v in choices.items()}
    return rows, dict(seed=SEED, exact_options=exact, changed_gaps=changes, training_cooccurrences=0,
                      previous_chart_cooccurrences=sorted(map(list, targets & avoid)))


def panel(root, font=None):
    prior, train, sources = inputs(root)
    rows, extra = design(prior, train)
    folder = root/"transfer/data"
    audit = folder/"audit.json"
    if font is not None:
        check(not folder.parent.exists(), "transfer already opened")
        rebuild = root/"transfer/rebuild"
        env = render_panel(folder, rows, font)
        check(render_panel(rebuild, rows, font) == env, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k, v in images.items()), "rebuild mismatch")
    else:
        env = load(audit)["environment"]
        images = {r["image_path"]: r["image_sha256"] for r in read(folder/MANIFEST)}
        if (folder/"images").exists():
            for r in rows[::6]:
                k = r["image_path"]
                check(sha(folder/k) == images[k], "transfer image changed")
    check(len(images) == len(set(images.values())) == 32 and
          all(re.fullmatch("[0-9a-f]{64}", h) for h in images.values()), "image coverage")
    manifest = [dict(r, image_sha256=images[r["image_path"]]) for r in rows]
    coverage = exclude_seen(manifest, prior)
    archive(folder, {MANIFEST: lines(manifest)}, font is None)
    result = dict(scope="Training-source transfer veto only. No candidate selection or release.",
                  environment=env, sources=sources, manifest=sha(folder/MANIFEST), **coverage, **extra)
    archive(folder, {"audit.json": encode(result)}, font is None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--font", type=Path)
    actions.add_argument("--score", action="store_true")
    actions.add_argument("--reload", action="store_true")
    actions.add_argument("--regression", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.font and args.replay:
        parser.error("cannot render in replay mode")
    frozen = panel(args.root, args.font)
    print("Transfer manifest", frozen["manifest"])
    if args.score or args.reload or args.regression:
        transfer = run_panel(args.root, frozen, args.replay or not args.score, ARM)
        if args.reload or args.regression:
            reload = reload_check(args.root, transfer, args.replay or args.regression)
            if args.regression:
                regression(args.root, reload, args.replay)
