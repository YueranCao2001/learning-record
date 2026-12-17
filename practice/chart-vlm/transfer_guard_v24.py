"""Independent, pre-scoring transfer veto for the v24 guard candidate.

Retain the v23 prompts, five-point ranks, step sizes and gap strata. Test
8, 10 and 12 axis intervals in that order, choosing one count for every
chart. No prediction or score participates in the assignment.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import re

from build_point_v18 import P, all_pairs
from transfer_layout_v19 import (
    MANIFEST, SCENES, archive, authorize, check, cooccurrences, encode,
    exclude_seen, historical_pairs, lines, load, rank_order, read, regression,
    reload_check, run_panel, sha,
)
from transfer_layer_v21 import relation, variations
from transfer_triad_v23 import V21, ANCESTOR_PIN, RECEIPT_PIN, inventory

ARM, SEED = "guard", 241217
INTERVALS = (8, 10, 12)
TEMPLATES = V21.parent / "triad-v23/transfer/data" / MANIFEST
HISTORY_PIN = "e5ddba2cfed6ec9cbaeb67fc4182f4f3a500b1f304db75dae7ec2a1f4800d693"
RENDER_PIN = "65c2da6a743575035f076f42d04a6404d091ff02001c636bef30d0f2439e0f21"


def inputs(root):
    path = root / "scores/dev.json"
    adapter = authorize(load(path), ARM)
    from train_guard_v24 import development
    from build_guard_v24 import history, parent_pools

    dev = development(root, True)
    check(authorize(dev, ARM) == adapter and encode(dev) == path.read_bytes(), "development drift")
    parent = V21 / "variants/late/receipt.json"
    audit = TEMPLATES.parent / "audit.json"
    check(sha(parent) == RECEIPT_PIN and sha(audit) == RENDER_PIN and
          dev["adapters"]["parent"] == load(parent)["artifact_sha256"] and
          sha(TEMPLATES) == load(audit)["manifest"], "parent or v23 identity")
    paths, parents = list(history()), list(parent_pools())
    current = root / "data/manifest.jsonl"
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path),
                   parent_receipt=RECEIPT_PIN, templates=sha(TEMPLATES),
                   prior=inventory(paths, HISTORY_PIN), ancestors=inventory(parents, ANCESTOR_PIN),
                   training={current.name:sha(current)}, script=sha(Path(__file__)), dependencies={
                       name:sha(P/(name+".py")) for name in (
                           "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                           "build_panel_v12", "build_triangle_v11", "build_release_data",
                           "build_difference_v3", "build_guard_v24", "train_guard_v24",
                           "audit_triad_v23", "score_prompt_v10", "score_transfer_v6",
                           "format_chart_output")})
    prior = [r for f in paths+[current] for r in read(f)]
    train = [r for f in parents+[current] for r in read(f)]
    return prior, train, sources


def options(ref, intervals, blocked, avoid):
    """All legal target triples, before assigning the two distractors."""
    step = ref["tick_step"]
    top = step * intervals
    below = sum(x < ref["triplet"][2] for x in ref["values"])
    check(below + sum(x > ref["triplet"][0] for x in ref["values"]) == 2, "spare ranks")
    rng = Random(SEED + ref["scene"])
    choices = []
    for cost, hm, ml in variations(ref["triplet"], step):
        for low in range(2+3*below, top-1-3*(2-below)-hm-ml):
            triple = (low+hm+ml, low+ml, low)
            if any(v % step == 0 or v == old for v,old in zip(triple, ref["triplet"], strict=True)):
                continue
            pairs = all_pairs(triple)
            if pairs & blocked:
                continue
            priority = (cost, len(pairs & avoid), rng.random())
            choices.append((priority, triple, pairs))
    return sorted(choices, key=lambda item:item[0])


def complete(ref, intervals, triple, seen):
    """Try every allowed distractor pair in deterministic order until a new series fits."""
    indices = SCENES[ref["scene"]-1][1]
    outside = [i for i in rank_order(ref) if i not in indices]
    check([ref["values"][i] for i in indices] == list(ref["triplet"]), "target positions")
    top = intervals * ref["tick_step"]
    rng = Random(SEED + ref["scene"])
    domains = []
    for i in outside:
        old = ref["values"][i]
        domain = (range(2, triple[2]-2) if old < ref["triplet"][2] else range(triple[0]+3, top-1))
        pool = [v for v in domain if v != old]
        rng.shuffle(pool)
        domains.append(pool)
    for a,b in product(*domains):
        if b - a < 3:
            continue
        values = [0]*5
        for i,v in zip([*indices,*outside], (*triple,a,b), strict=True):
            values[i] = v
        if tuple(values) not in seen:
            return values
    return None


def choose(refs, intervals, pools, seen, taken=frozenset()):
    if not refs:
        return {}
    first, *rest = refs
    k = first["scene"]
    for _, triple, pairs in pools[k]:
        if taken & pairs:
            continue
        values = complete(first, intervals, triple, seen)
        if values is None:
            continue
        solution = choose(rest, intervals, pools, seen | {tuple(values)}, taken | pairs)
        if solution is not None:
            return {k:values, **solution}
    return None


def allocate(refs, seen, blocked, avoid):
    attempts = []
    for intervals in INTERVALS:
        pools = {r["scene"]:options(r, intervals, blocked, avoid) for r in refs}
        order = sorted(refs, key=lambda r:len(pools[r["scene"]]))
        solution = choose(order, intervals, pools, seen)
        attempts.append(dict(intervals=intervals, legal_triples=[len(v) for v in pools.values()],
                             assigned=solution is not None))
        if solution is not None:
            return intervals, solution, attempts
    raise ValueError("no disjoint assignment within registered axis limits")


def substitute(ref, values, intervals):
    step = ref["tick_step"]
    hml = [values[k] for k in SCENES[ref["scene"]-1][1]]
    q = dict(ref, values=values, triplet=hml, top_tick=intervals*step)
    q.pop("image_sha256")
    check(rank_order(q) == rank_order(ref) and len(set(values)) == 5 and
          all(a != b for a,b in zip(values, ref["values"], strict=True)) and
          intervals in INTERVALS and 0 < min(values) < max(values) < q["top_tick"] and
          all(x % step for x in hml), "rank, scale or tick drift")
    for field in ("case_id", "image_id", "pair_id", "image_path"):
        q[field] = ref[field].replace("triangle-v23-", "triangle-v24-")
        check(q[field] != ref[field], "image group mismatch")
    if q["task"] == "difference":
        hi, lo = q["operands"] = [values[k] for k in q["indices"]]
        q["expected"] = hi-lo
        check(hi > lo and relation(hi-lo,step) == relation(ref["expected"],step),
              "changed per-question gap stratum")
    else:
        check(q["task"] == "read" and q["role"] in ("h", "m", "l"), "invalid read")
        q["expected"] = hml["hml".index(q["role"])]
    return q


def design(prior, train):
    reference = read(TEMPLATES)
    seen = {tuple(q["values"]) for q in prior if "values" in q}
    blocked = historical_pairs(prior) | cooccurrences(train)
    avoid = cooccurrences(prior)
    intervals, series, attempts = allocate(reference[::12], seen, blocked, avoid)
    rows = [substitute(r,series[r["scene"]],intervals) for r in reference]
    check(len(rows) == len({q["case_id"] for q in rows}) == 192 and
          len({tuple(q["values"]) for q in rows}) == 16 and
          len({q["image_path"] for q in rows}) == 32, "transfer coverage")
    check(Counter((q["task"],q["value_labels"]) for q in rows) ==
          {(task,flag):48 for task in ("difference","read") for flag in (False, True)}, "strata")
    differences = [q for q in rows if q["task"] == "difference"]
    targets = {tuple(q["operands"]) for q in differences}
    check(len(targets)==48 and not targets & blocked, "target contamination")
    check(sum(q["expected"] < q["tick_step"] for q in differences)==76, "short-gap count")
    changes = [dict(scene=r["scene"], role=r["role"], before=r["expected"], after=q["expected"])
               for r,q in zip(reference,rows,strict=True) if q["task"] == "difference"
               and not q["value_labels"] and q["expected"] != r["expected"]]
    return rows, dict(seed=SEED, intervals=intervals, attempts=attempts, changed_gaps=changes,
                      training_cooccurrences=0, changed_ranks=[],
                      previous_chart_cooccurrences=sorted(map(list, targets & avoid)))


def render_panel(folder, rows, font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size, plot, bg, palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows[::6]:
        src, step = sources[q["source_group"]], q["tick_step"]
        check([src.labels[i] for i in q["indices"]] == q["operand_labels"] and
              q["unit"] == src.unit and q["color"] in palette, "renderer drift")
        layout = Layout(q["template_family"], size, plot, step, q["top_tick"],
                        q["value_labels"], step==20, bg)
        render(folder/q["image_path"], q["chart_type"], src, layout, q["values"], q["color"], font)
    return {"font":sha(font), "pillow":PIL.__version__}


def panel(root, font=None):
    prior, train, sources = inputs(root)
    rows, extra = design(prior, train)
    folder = root / "transfer/data"
    expected = load(TEMPLATES.parent / "audit.json")["environment"]
    if font is not None:
        check(not folder.parent.exists(), "transfer already opened")
        import PIL
        check(expected == {"font":sha(font), "pillow":PIL.__version__}, "render settings drift")
        rebuild = root / "transfer/rebuild"
        for dest in (folder, rebuild):
            check(render_panel(dest, rows, font) == expected, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k,v in images.items()), "rebuild mismatch")
    else:
        images = {r["image_path"]: r["image_sha256"] for r in read(folder/MANIFEST)}
        if (folder / "images").exists():
            for q in rows[::6]:
                key = q["image_path"]
                check(sha(folder/key) == images[key], "transfer image changed")
    check(len(images) == len(set(images.values())) == 32 and
          all(re.fullmatch("[0-9a-f]{64}", h) for h in images.values()), "image coverage")
    manifest = [dict(q, image_sha256=images[q["image_path"]]) for q in rows]
    coverage = exclude_seen(manifest, prior)
    result = dict(scope="Training-source transfer veto only. No candidate selection or release.",
                  environment=expected, sources=sources,
                  manifest=sha256(lines(manifest)).hexdigest(), **coverage, **extra)
    archive(folder, {MANIFEST:lines(manifest), "audit.json":encode(result)}, font is None)
    return result


def score(root, frozen, replay):
    from audit_triad_v23 import summarize
    report = run_panel(root, frozen, replay, ARM)
    folder = root/"scores"
    metrics = summarize(read(folder/"transfer.jsonl"))
    archive(folder, {"triad.json":encode(metrics)}, replay)
    return report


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
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root, frozen, args.replay or not args.score)
        if args.reload or args.regression:
            reload = reload_check(args.root, transfer, args.replay or args.regression)
            if args.regression:
                regression(args.root, reload, args.replay)
