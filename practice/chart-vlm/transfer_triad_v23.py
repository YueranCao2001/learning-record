"""v23 transfer: lock a new triad panel only after direct-answer eligibility.

The v21 chart templates supply labels, target order, scale and gap strata. No model
output is passed into the layout search. The registered transfer decision uses
only the original three checks; joint-answer diagnostics cannot change it.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from random import Random
import re

from build_point_v18 import P
from transfer_layout_v19 import (
    MANIFEST, SCENES, archive, assign, authorize, check, cooccurrences, encode,
    exclude_seen, historical_pairs, lines, load, rank_order, read, regression,
    reload_check, render_panel, run_panel, sha,
)
from transfer_layer_v21 import options, relation

ARM, SEED = "triad", 231217
V21 = P / "results/2026-12-17/layer-v21"
TEMPLATES = V21 / "transfer/data" / MANIFEST
HISTORY_PIN = "f11ee9a7a1c14ab5315880c659fbcfe146aa5fd303b50e6b9a1163d283e40f78"
ANCESTOR_PIN = "c6dedfa659ead235080452deb0a0a5c38fb23f0d9fc2083e2f3a41c3b3000f5a"
RECEIPT_PIN = "889fd7c63008e734ad08b21f2fb89c85789ac6cf533338c2c0b5ede3f91b7af8"
RENDER_PIN = "7076845f8cdf5dd1399358f6cf3a7946c914538beacbc5788accc0f8b1e78cd4"


def inventory(paths, pin):
    entries = dict(sorted((f.relative_to(P).as_posix(), sha(f)) for f in paths))
    check(len(entries) == len(paths) and sha256(encode(entries)).hexdigest() == pin,
          "changed input inventory")
    return entries


def inputs(root):
    path = root / "scores/dev.json"
    adapter = authorize(load(path), ARM)
    from train_triad_v23 import development
    from build_triad_v23 import history, parent_pools

    dev = development(root, True)
    check(authorize(dev, ARM) == adapter and encode(dev) == path.read_bytes(), "development drift")
    parent = V21 / "variants/late/receipt.json"
    audit = TEMPLATES.parent / "audit.json"
    check(sha(parent) == RECEIPT_PIN and sha(audit) == RENDER_PIN and
          dev["adapters"]["parent"] == load(parent)["artifact_sha256"] and
          sha(TEMPLATES) == load(audit)["manifest"], "v21 identity")
    paths, parents = history(), parent_pools()
    current = [root / "data" / (name+".jsonl") for name in ("cross", ARM)]
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path),
                   parent_receipt=RECEIPT_PIN, templates=sha(TEMPLATES),
                   prior=inventory(paths, HISTORY_PIN), ancestors=inventory(parents, ANCESTOR_PIN),
                   training={f.name: sha(f) for f in current},
                   script=sha(Path(__file__)), dependencies={
                       name: sha(P / (name+".py")) for name in (
                           "transfer_layout_v19", "transfer_layer_v21", "build_panel_v12",
                           "build_triangle_v11", "build_release_data", "build_difference_v3",
                           "build_triad_v23", "train_triad_v23", "audit_triad_v23", "score_prompt_v10",
                           "score_transfer_v6", "format_chart_output")})
    prior = [r for f in paths+current for r in read(f)]
    train = [r for f in parents+current for r in read(f)]
    return prior, train, sources


def rank_template(ref):
    """Two opposite distractor moves, fixed before generating any predictions.

    The five long step-10 scenes previously required one spare on each
    side. After exclusion only three mutually disjoint triples fit there.
    Give the first two slots two upper / two lower spares respectively.
    The surrogate values set the ordering only, never the rendered data.
    """
    if ref["scene"] not in (2, 3):
        return ref
    positions = SCENES[ref["scene"]-1][1]
    spare = [k for k in rank_order(ref) if k not in positions]
    values = ref["values"][:]
    high, _, low = ref["triplet"]
    check(values[spare[0]] < low < high < values[spare[1]], "unexpected spare ranks")
    if ref["scene"] == 2:
        values[spare[0]] = high + 1
    else:
        values[spare[1]] = low - 1
    check(values[spare[0]] < values[spare[1]], "spare order changed")
    return dict(ref, values=values)


def substitute(ref, values):
    """Change only data-dependent fields, keeping each named comparison intact."""
    step = ref["tick_step"]
    hml = [values[k] for k in SCENES[ref["scene"]-1][1]]
    q = dict(ref, values=values, triplet=hml)
    q.pop("image_sha256")
    check(rank_order(q) == rank_order(rank_template(ref)) and len(set(values)) == 5 and
          all(a != b for a,b in zip(values, ref["values"], strict=True)) and
          0 < min(values) < max(values) < 8*step and all(x % step for x in hml),
          "rank, scale or tick drift")
    for field in ("case_id", "image_id", "pair_id", "image_path"):
        q[field] = ref[field].replace("triangle-v21-", "triangle-v23-")
        check(q[field] != ref[field], "image group mismatch")
    if q["task"] == "difference":
        hi, lo = q["operands"] = [values[k] for k in q["indices"]]
        q["expected"] = hi-lo
        check(hi > lo and relation(hi-lo, step) == relation(ref["expected"], step),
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
    rng = Random(SEED)
    choices, adjusted = {}, []
    for ref in reference[::12]:
        k, template = ref["scene"], rank_template(ref)
        if rank_order(template) != rank_order(ref):
            adjusted.append(dict(scene=k, before=rank_order(ref), after=rank_order(template)))
        pool = options(template, SCENES[k-1][1], blocked, seen, avoid, rng)
        choices[k] = [item for item in pool if all(x != y for x,y in
                      zip(ref["values"], item[1], strict=True))]
    check(len(choices) == 16 and all(choices.values()), "no admissible scene")
    series = assign(choices)
    check(series is not None, "could not isolate all scenes")
    rows = [substitute(ref, series[ref["scene"]]) for ref in reference]
    check(len(rows) == len({q["case_id"] for q in rows}) == 192 and
          len({tuple(q["values"]) for q in rows}) == 16, "transfer coverage")
    differences = [q for q in rows if q["task"] == "difference"]
    targets = {tuple(q["operands"]) for q in differences}
    check(len(differences) == 96 and len(targets) == 48 and not targets & blocked,
          "target contamination")
    check(sum(q["expected"] < q["tick_step"] for q in differences) == 76, "short-gap count")
    changes = [dict(scene=r["scene"], role=r["role"], before=r["expected"], after=q["expected"])
               for r,q in zip(reference, rows, strict=True) if q["task"] == "difference"
               and not q["value_labels"] and q["expected"] != r["expected"]]
    return rows, dict(seed=SEED, changed_gaps=changes, changed_ranks=adjusted, training_cooccurrences=0,
                      previous_chart_cooccurrences=sorted(map(list, targets & avoid)))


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
