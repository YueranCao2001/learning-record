"""v20 transfer generator amendment, before any evaluation images or outputs.

When an exact translation has no legal targets, reflect the middle value.
Each scene keeps its ordered ranks, outer difference, multiset of the three
differences and their relations to the tick step. Only hm and ml trade places.
"""
import argparse
from pathlib import Path
from random import Random
import re

from transfer_layout_v19 import (
    MANIFEST, SCENES, all_pairs, archive, assign, check, cooccurrences, encode,
    exclude_seen, historical_pairs, inputs, lines, load, rank_order, read,
    regression, reload_check, render_panel, replacements, run_panel, sha, templates,
)


def reflected(ref):
    h, m, l = ref["triplet"]
    check(h > m > l, "invalid triplet")
    return dict(ref, triplet=[h, h+l-m, l])


def design(prior, train, *, version="v20", seed=201217):
    old = templates()
    seen = {tuple(q["values"]) for q in prior if "values" in q}
    blocked = historical_pairs(prior) | cooccurrences(train)
    avoid = cooccurrences(prior)
    rng = Random(seed)
    choices = {r["scene"]: replacements(r, SCENES[r["scene"]-1][1], blocked, seen, avoid, rng)
               for r in old[::12]}
    counts = {str(k):len(v) for k,v in choices.items()}
    missing = [k for k,v in choices.items() if not v]
    check(missing == [7, 8], "unregistered fallback")
    for i in missing:
        ref = old[(i-1)*12]
        check(ref["scene"] == i, "scene order")
        choices[i] = replacements(reflected(ref), SCENES[i-1][1], blocked, seen, avoid, rng)
    check(len(choices) == 16 and all(choices.values()), "no admissible scene")
    series = assign(choices)
    check(series is not None, "could not isolate all scenes")
    rows = []
    for ref in old:
        values = series[ref["scene"]]
        triple = [values[i] for i in SCENES[ref["scene"]-1][1]]
        row = dict(ref, values=values, triplet=triple)
        check(rank_order(row) == rank_order(ref), "changed rank")
        for key in ("case_id", "image_id", "image_path", "pair_id"):
            row[key] = ref[key].replace("triangle-v11-", f"triangle-{version}-")
        if ref["task"] == "difference":
            hi, lo = row["operands"] = [values[i] for i in row["indices"]]
            h, m, l = ref["triplet"]
            expected = ref["expected"]
            if ref["scene"] in missing:
                expected = {"hm":m-l, "ml":h-m, "hl":h-l}[ref["role"]]
            check(hi-lo == expected, "changed difference")
            row["expected"] = expected
        else:
            row["expected"] = triple[("h", "m", "l").index(ref["role"])]
        rows.append(row)
    check(len(rows) == len({q["case_id"] for q in rows}) == 192, "transfer coverage")
    targets = {tuple(r["operands"]) for r in rows if r["task"] == "difference"}
    check(len(targets) == 48 and not targets & blocked, "transfer pair contamination")
    for i in range(0, 192, 6):
        gaps = lambda items: sorted(q["expected"] for q in items[i:i+6] if q["task"]=="difference")
        check(gaps(rows)==gaps(old), "changed scene gap distribution")
    return rows, dict(original_translation_options=counts, reflected=missing, training_cooccurrences=0,
                      previous_chart_cooccurrences=sorted(map(list, targets & avoid)))


def panel(root, font=None, *, arm="pair"):
    prior, train, sources = inputs(root, arm)
    check(arm == "pair", "v20 only")
    sources["amendment"] = sha(Path(__file__))
    version, seed = "v20", 201217
    rows, extra = design(prior, train, version=version, seed=seed)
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
    arm = "pair"
    frozen = panel(args.root, args.font, arm=arm)
    print("Transfer manifest", frozen["manifest"])
    if args.score or args.reload or args.regression:
        transfer = run_panel(args.root, frozen, args.replay or not args.score, arm)
        if args.reload or args.regression:
            reload = reload_check(args.root, transfer, args.replay or args.regression)
            if args.regression:
                regression(args.root, reload, args.replay)
