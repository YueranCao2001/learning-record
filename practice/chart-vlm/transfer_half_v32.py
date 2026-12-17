"""V32 transfer veto for contrast only. Freeze after replaying development.

Reuse the v30 chart templates and disjoint search. Keep v29 align as the
parent and exclude all target pairs observed in explicitly protected charts,
including v30 training and transfer, v31 and both v32 manifests.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_margin_v30 as previous
import transfer_teacher_v29 as teacher
from transfer_digit_v27 import (
    INTERVALS, MANIFEST, P, SCENES, SEED, allocate, archive, authorize,
    check, cooccurrences, encode, exclude_seen, exposure, historical_pairs, inventory,
    lines, load, rank_order, read, regression, relation, reload_check, render_panel, run_panel, sha,
)

ARM = "contrast"
PLAN = P/"half-plan-v32.json"
V30 = P/"results/2026-12-17/margin-v30"
V31 = V30.parent/"shift-v31"
TEMPLATES = V30/"transfer/data"/MANIFEST
TRAIN = V30/"data/manifest.jsonl"
SHIFT = V31/"data/manifest.jsonl"
DECISION_PIN = "79c72867cb9dadcefeb03370576d71398e8159142279f65bea66f09d6d67b501"
SHIFT_PIN = "ec46359283b48c168074cf6bb986f371961b8efbcf48e0c0b587395e6a184a1b"


def provenance(parent):
    """The v30 transfer provides the template, never the parent adapter."""
    proof = previous.provenance(parent)
    decision = V30/"scores/transfer.json"
    chart_audit = TEMPLATES.parent/"audit.json"
    shift_audit = SHIFT.parent/"audit.json"
    verdict, chart, shift = load(decision),load(chart_audit),load(shift_audit)
    links = chart["sources"]
    check(sha(decision)==DECISION_PIN and sha(chart_audit)==verdict["audit"]
          and verdict["may_check_reload"] is False and sha(TEMPLATES)==chart["manifest"]
          and sha(TRAIN)==links["training"]["manifest.jsonl"]
          and all(links[k]==v for k,v in proof.items()), "v30 template or parent drift")
    check(sha(shift_audit)==SHIFT_PIN and sha(SHIFT)==shift["manifest"]
          and sha(P/"build_shift_v31.py")==shift["script"] and sha(P/"shift-plan-v31.json")==shift["plan"]
          and sha(P/"transfer_margin_v30.py")==links["script"]==shift["sources"]["transfer_margin_v30.py"],
          "v31 or allocator drift")
    return dict(parent_receipt=proof["parent_receipt"], v29_transfer=proof["previous_transfer"],
                v29_audit=proof["previous_audit"], previous_transfer=sha(decision),
                previous_audit=sha(chart_audit), templates=sha(TEMPLATES),
                v28_screen=proof["v28_screen"], v28_sources=proof["v28_sources"],
                v29_sources=proof["v29_sources"], v30_sources={
                    p.relative_to(V30).as_posix():sha(p) for p in (TRAIN,TEMPLATES)},
                v31_sources={SHIFT.relative_to(V31).as_posix():sha(SHIFT)}, v31_audit=sha(shift_audit))


def current_rows(root, plan):
    """Replay both manifests, including probe images that never entered training."""
    from build_half_v32 import build
    train, probe, _ = build(root)
    data = root/"data"
    check(sha(data/"audit.json")==plan["audit"], "v32 audit drift")
    current, signatures = [], {}
    for name, key, rows in (("manifest.jsonl","manifest",train),("probe.jsonl","probe",probe)):
        path = data/name
        check(rows and sha(path)==plan[key] and read(path)==rows, "v32 manifest drift: "+name)
        check(all(len(q["values"])==len(set(q["values"]))==5 and
                  re.fullmatch("[0-9a-f]{64}",q["image_sha256"]) for q in rows),
              "incomplete protected chart: "+name)
        current.extend(dict(q,origin="half-v32/data/"+name) for q in rows)
        signatures[name] = sha(path)
    return current,signatures


def pools(paths, parents, current):
    v30 = [dict(q,origin=TRAIN.relative_to(P).as_posix()) for q in previous.training_rows(TRAIN)]
    prior, protected = previous.pools(paths,parents,v30)
    extra = [dict(q,origin=p.relative_to(P).as_posix()) for p in (TEMPLATES,SHIFT) for q in read(p)]
    check(len(extra)==192+288 and len({q["image_sha256"] for q in extra})==32+96,
          "v30/v31 coverage drift")
    return prior+extra+current, protected+extra+current


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from train_half_v32 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent","plain",ARM} and dev["plan"]==sha(PLAN), "development drift")
    plan = load(PLAN)
    check(dev["adapters"]["parent"]==plan["parent"] and plan["candidate"]==ARM
          and plan["arms"]==["plain",ARM], "unregistered training inputs")
    paths, parents = list(history()), list(parent_pools())
    current, signatures = current_rows(root,plan)
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path), plan=sha(PLAN),
                   **provenance(dev["adapters"]["parent"]),
                   prior=inventory(paths,teacher.HISTORY_PIN), ancestors=inventory(parents,teacher.ANCESTOR_PIN),
                   training=signatures, training_audit=plan["audit"], script=sha(Path(__file__)),
                   dependencies={name:sha(P/(name+".py")) for name in (
                       "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                       "transfer_guard_v24", "transfer_digit_v27", "transfer_teacher_v29",
                       "transfer_margin_v30", "build_panel_v12", "build_triangle_v11",
                       "build_release_data", "build_difference_v3", "build_palette_v28",
                       "build_shift_v31", "build_half_v32", "train_half_v32", "audit_triad_v23",
                       "score_prompt_v10", "score_transfer_v6", "format_chart_output")})
    prior, protected = pools(paths,parents,current)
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
        q[field] = ref[field].replace("triangle-v30-", "triangle-v32-")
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
                      protected_scope="v4, v20, v27 and v29 training pools, v28 pilot, alternate and both "
                                      "reserved arms, v30 train and transfer, v31, v32 train and probe.",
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
