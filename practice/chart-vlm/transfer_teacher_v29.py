"""V29 transfer veto. Only the registered align candidate can open the panel.

Keep the v27 allocation rules. Only the first copy of each v28 plain scene
is trained. Exclude the full v28 reservation and all inherited training pools.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from transfer_digit_v27 import (
    ASSIGNMENT_PIN, INTERVALS, MANIFEST, P, SCENES, SEED, allocate, archive, authorize,
    check, cooccurrences, encode, exclude_seen, exposure, historical_pairs, inventory,
    lines, load, rank_order, read, regression, relation, reload_check, render_panel, run_panel, sha,
)

ARM = "align"
V27 = P/"results/2026-12-17/digit-v27"
TEMPLATES = V27/"transfer/data"/MANIFEST
V28 = V27.parent/"palette-v28"
PLAN = P/"teacher-plan-v29.json"
PILOT = "pilot/combined.jsonl"
RESERVED = ("data/plain.jsonl","data/palette.jsonl")
ALTERNATE = "alternate/combined.jsonl"
SCREEN_PIN = "d0296f8872712efd6b08ae5e7d3cb209eb58452e061e7f9a44e2b502356e8af7"
ALT_PIN = "d646c7c4b49b7de0e330220037d6da7798cd02e753db3909068004da2d253fb7"
HISTORY_PIN = "fb52a0ccd53582dce4601e1ea63cf235c13d405105ece46029cf776f6c0ad2b4"
ANCESTOR_PIN = "795f08061a9c5b214f4bdd294292383d8dc856297471cd033cf593727af63c51"
ALLOCATOR_PIN = "984e9b69d8bab408f8618eb73abf7928dafb8810140551e2a684ac1051bf381f"
DECISION_PIN = "e71f392bcfae8e127aa360a0ee97c73eae2dd7aab34636e269f925b64847cfb8"


def provenance(parent):
    """Trace the frozen v27 transfer decision to the renderer, training receipt and parent."""
    decision = V27/"scores/transfer.json"
    audit = TEMPLATES.parent/"audit.json"
    dev = V27/"scores/dev.json"
    receipt = V27/"train/digit/train-receipt.json"
    verdict, rendered, report = load(decision),load(audit),load(dev)
    check(sha(decision)==DECISION_PIN and sha(audit)==verdict["audit"] and
          sha(TEMPLATES)==rendered["manifest"] and sha(dev)==rendered["sources"]["development"]
          and sha(receipt)==report["receipts"]["digit"], "v27 transfer chain drift")
    check(verdict["candidate"]=="digit" and parent==verdict["adapter"]==report["adapters"]["digit"]
          ==load(receipt)["artifact_sha256"] and sha(V27/"data/manifest.jsonl")
          ==load(receipt)["manifest_sha256"], "wrong parent")
    check(sha(P/"transfer_guard_v24.py")==ASSIGNMENT_PIN and
          sha(P/"transfer_digit_v27.py")==rendered["sources"]["script"]==ALLOCATOR_PIN,
          "changed allocator")
    return dict(parent_receipt=sha(receipt), previous_transfer=DECISION_PIN,
                previous_audit=sha(audit), templates=sha(TEMPLATES))


def verify_sources(training):
    """The signed pilot result binds the audit, which in turn pins all three v28 manifests."""
    screen, audit = V28/"scores/pilot.json", V28/"data/audit.json"
    decision, audit_data = load(screen),load(audit)
    check(sha(screen)==SCREEN_PIN and decision["may_train"] is False and
          sha(audit)==decision["audit"] and sha(P/"build_palette_v28.py")==audit_data["design"],
          "v28 pilot or generator drift")
    pins = {PILOT:decision["manifest"],ALTERNATE:ALT_PIN}
    for key,name in zip(("pilot","plain","palette"),(PILOT,*RESERVED),strict=True):
        digest = audit_data["manifests"][key]
        check(pins.setdefault(name,digest)==digest, "v28 pilot mismatch")
    check(all(sha(V28/name)==digest for name,digest in pins.items()), "v28 source drift")
    selected = [q for q in read(V28/RESERVED[0]) if q["copy"]==1]
    check(len(selected)==len({q["scene"] for q in selected})==48 and
          lines(selected)==training.read_bytes(), "expected exactly v28 plain copy 1 in order")
    return pins


def pools(paths, parents):
    """The current 48 training images are already included in the full v28 plain pool."""
    extra = [V28/name for name in (PILOT,*RESERVED,ALTERNATE)]
    rows = {p:[dict(q,origin=p.relative_to(P).as_posix()) for q in read(p)] for p in paths+extra}
    protected = [q for p in parents+extra for q in rows[p]]
    check(all(len(q["values"])==5 and q["image_sha256"] for q in protected), "incomplete source chart")
    return [q for group in rows.values() for q in group],protected


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from train_teacher_v29 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent","plain",ARM} and dev["plan"]==sha(PLAN),"development drift")
    paths, parents = list(history()), list(parent_pools())
    training = root/"data/manifest.jsonl"
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path), plan=sha(PLAN),
                   **provenance(dev["adapters"]["parent"]),
                   prior=inventory(paths,HISTORY_PIN), ancestors=inventory(parents,ANCESTOR_PIN),
                   training={training.name:sha(training)}, v28_sources=verify_sources(training),
                   v28_screen=SCREEN_PIN, script=sha(Path(__file__)), dependencies={
                       name:sha(P/(name+".py")) for name in (
                           "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                           "transfer_guard_v24", "transfer_digit_v27", "build_panel_v12",
                           "build_triangle_v11", "build_release_data", "build_difference_v3",
                           "build_palette_v28", "train_teacher_v29", "audit_triad_v23",
                           "score_prompt_v10", "score_transfer_v6", "format_chart_output")})
    prior, protected = pools(paths,parents)
    return prior,protected,sources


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
        q[field] = ref[field].replace("triangle-v27-", "triangle-v29-")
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
                      protected_scope="v4, v20 and v27 training pools plus v28 pilot, alternate and both reserved arms. Only v28 plain copy 1 trains v29.",
                      blocked_pairs=len(blocked),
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
