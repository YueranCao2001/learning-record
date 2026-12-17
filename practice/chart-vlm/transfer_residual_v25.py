"""Open the unchanged, unused v24 transfer panel for an eligible v25 residual only.

The archived v24 gate must have failed before any transfer was opened. Keep
the v24 case IDs, manifest, assignment, renderer and strict vetoes unchanged.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re

from build_guard_v24 import history, parent_pools
from transfer_guard_v24 import (
    ANCESTOR_PIN, HISTORY_PIN, MANIFEST, P, RECEIPT_PIN, RENDER_PIN, TEMPLATES, V21,
    archive, authorize, check, design, encode, exclude_seen, inventory, lines, load,
    read, regression, reload_check, render_panel, run_panel, sha,
)

ARM = "residual"
GUARD_PLAN = P / "guard-plan-v24.json"
GUARD_PIN = "ef19eba1f2b7c021c6cdef2f05f976f1c8ca2bb9810d59c90190677fea2cd28e"


def rejected(root):
    old = root.parent/"guard-v24"
    prior = load(old/"scores/dev.json")
    check(prior["candidate"] == "guard" and prior["may_check_transfer"] is False,
          "v24 must have failed development")
    check(not any((old/item).exists() for item in ("transfer", "scores/transfer.json",
              "scores/transfer.jsonl", "scores/triad.json", "scores/reload.json",
              "scores/regression.json", "repeat", "regression")), "v24 transfer already opened")
    check(prior["plan"] == sha(GUARD_PLAN) == GUARD_PIN, "v24 plan drift")
    return old


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path), ARM)
    old = rejected(root)
    from residual_v25 import development

    # The v25 development replay also rechecks the v24 failure against its raw runs.
    dev = development(root, True)
    check(authorize(dev, ARM) == adapter and encode(dev) == path.read_bytes(), "development drift")
    plan = load(GUARD_PLAN)
    template = load(TEMPLATES.parent/"audit.json")
    current = old/"data/manifest.jsonl"
    parent = V21/"variants/late/receipt.json"
    check(sha(current) == plan["manifest"] and sha(parent) == RECEIPT_PIN and
          dev["adapters"]["parent"] == plan["parent"] == load(parent)["artifact_sha256"],
          "v24 training or parent drift")
    check(sha(TEMPLATES.parent/"audit.json") == RENDER_PIN and sha(TEMPLATES) == template["manifest"]
          and sha(P/"transfer_guard_v24.py") == plan["inputs"]["transfer_guard_v24.py"],
          "v24 assignment drift")
    paths, parents = list(history()), list(parent_pools())
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path),
                   parent_receipt=RECEIPT_PIN, templates=sha(TEMPLATES),
                   prior=inventory(paths,HISTORY_PIN), ancestors=inventory(parents,ANCESTOR_PIN),
                   training={current.name:sha(current)}, script=sha(Path(__file__)),
                   guard_plan=GUARD_PIN, guard_development=sha(old/"scores/dev.json"),
                   dependencies={name:sha(P/(name+".py")) for name in
                                 ("transfer_guard_v24","residual_v25","audit_triad_v23")})
    prior = [q for f in paths+[current] for q in read(f)]
    train = [q for f in parents+[current] for q in read(f)]
    return prior, train, sources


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
