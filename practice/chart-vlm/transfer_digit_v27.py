"""v27 transfer veto. Score digit only after its direct development replay.

Use the frozen v24 disjoint search on v26's 16 scenes, keeping every prompt,
position, rank and gap stratum. No inference result enters the assignment.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from transfer_guard_v24 import (
    ANCESTOR_PIN, MANIFEST, P, RECEIPT_PIN, SCENES, SEED, V21,
    options, choose, archive, authorize, check, cooccurrences, encode, exclude_seen,
    historical_pairs, inventory, lines, load, rank_order, read, regression,
    relation, reload_check, render_panel, run_panel, sha,
)

ARM = "digit"
INTERVALS = (10, 12, 14)
TEMPLATES = V21.parent/"axis-v26/transfer/data"/MANIFEST
HISTORY_PIN = "924437be917cd12a13f241b5f30758553643cca76cacb2eca7b4cc2e11941985"
RENDER_PIN = "a8911e9c20b8ffcb4b855d1fa192061712a78663fddb618743a0edbb5bedfbe7"
ASSIGNMENT_PIN = "21a3473b0a0e28d64000411424093cf18e09c127fbcf00c73bc1dd22d5d4154c"


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path), ARM)
    from train_digit_v27 import development
    from build_digit_v27 import history, parent_pools

    dev = development(root, True)
    check(authorize(dev, ARM) == adapter and encode(dev) == path.read_bytes(), "development drift")
    parent = V21/"variants/late/receipt.json"
    audit = TEMPLATES.parent/"audit.json"
    check(sha(parent) == RECEIPT_PIN and sha(audit) == RENDER_PIN and
          dev["adapters"]["parent"] == load(parent)["artifact_sha256"] and
          sha(TEMPLATES) == load(audit)["manifest"] and
          sha(P/"transfer_guard_v24.py") == ASSIGNMENT_PIN, "parent, template or allocator drift")
    paths, parents = list(history()), list(parent_pools())
    current = root/"data/manifest.jsonl"
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path),
                   parent_receipt=RECEIPT_PIN, templates=sha(TEMPLATES),
                   prior=inventory(paths,HISTORY_PIN), ancestors=inventory(parents,ANCESTOR_PIN),
                   training={current.name:sha(current)}, script=sha(Path(__file__)), dependencies={
                       name:sha(P/(name+".py")) for name in (
                           "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                           "transfer_guard_v24", "build_panel_v12", "build_triangle_v11",
                           "build_release_data", "build_difference_v3", "build_digit_v27",
                           "train_digit_v27", "audit_triad_v23", "score_prompt_v10",
                           "score_transfer_v6", "format_chart_output")})
    # Origin tags stay in memory. Keep the archive independent of the local run directory.
    current_rows = [dict(r, origin="digit-v27/data/manifest.jsonl") for r in read(current)]
    old = {f:[dict(r, origin=f.relative_to(P).as_posix()) for r in read(f)] for f in paths}
    prior = [r for rows in old.values() for r in rows] + current_rows
    train = [r for p in parents for r in old[p]] + current_rows
    check(current_rows and all(len(r["values"]) == 5 for r in train), "missing training values")
    return prior, train, sources


def allocate(refs, seen, blocked, avoid):
    """First feasible common interval count, with unchanged v24 search priority."""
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


def exposure(rows, targets, visible):
    """Target reuse and background reuse have different denominators."""
    pools = {}
    for row in rows:
        pools.setdefault(row["origin"], set()).update(cooccurrences([row]))
    return {name:dict(target_pairs=sorted(map(list, targets & pairs)),
                      all_pairs_including_distractors=len(visible & pairs))
            for name,pairs in sorted(pools.items())}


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
        q[field] = ref[field].replace("triangle-v26-", "triangle-v27-")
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
    visible = cooccurrences(rows)
    def ranges(panel):
        return dict(intervals=panel[0]["top_tick"]//panel[0]["tick_step"],
                    reads_above_eight=sum(r["expected"]>8*r["tick_step"]
                                          for r in panel if r["task"]=="read"))
    return rows, dict(seed=SEED, intervals=intervals, attempts=attempts, changed_gaps=changes,
                      changed_ranks=[], ranges=dict(before=ranges(reference), after=ranges(rows)),
                      training_cooccurrences=len(targets & cooccurrences(train)),
                      previous_chart_cooccurrences=sorted(map(list,targets & avoid)),
                      visible_pairs=len(visible), known_target_overlap=len(targets & historical_pairs(prior)),
                      overlap_scope="Distinct numeric pairs from explicit chart values. Target pairs exclude distractors.",
                      overlap_by_source=exposure(prior, targets, visible))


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
