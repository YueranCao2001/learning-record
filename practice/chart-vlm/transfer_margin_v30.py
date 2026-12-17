"""V30 transfer veto for margin. Only a verified development pass can open it.

The v29 align checkpoint is the parent. Reuse its 16 templates, retaining
five-point ranks and per-question gap bins. Exclude all known targets and
every pair visible in a protected chart, including the 48 margin examples.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_teacher_v29 as previous
from transfer_digit_v27 import (
    ASSIGNMENT_PIN, INTERVALS, MANIFEST, P, SCENES, SEED, allocate, archive, authorize,
    check, cooccurrences, encode, exclude_seen, exposure, historical_pairs, inventory,
    lines, load, rank_order, read, regression, relation, reload_check, render_panel, run_panel, sha,
)

ARM = "margin"
PLAN = P/"margin-plan-v30.json"
V29 = P/"results/2026-12-17/teacher-v29"
PARENT_TRAIN = V29/"data/manifest.jsonl"
TEMPLATES = V29/"transfer/data"/MANIFEST
DECISION_PIN = "14aff83b471e85db0e16e8618566b0711d64cfd5b1a662923a660250f89da16a"
TEACHER_PIN = "23177308331f5e462d957eabd1068ee4809b2eff7311daed8e837e076a8421e0"


def provenance(parent):
    """Bind v29 templates, training and parent weights to the archived transfer decision."""
    decision = V29/"scores/transfer.json"
    audit = TEMPLATES.parent/"audit.json"
    dev = V29/"scores/dev.json"
    receipt = V29/"train/align/train-receipt.json"
    verdict, rendered, report, trained = load(decision), load(audit), load(dev), load(receipt)
    links = rendered["sources"]
    check(sha(decision)==DECISION_PIN and sha(audit)==verdict["audit"]
          and sha(TEMPLATES)==rendered["manifest"] and sha(dev)==links["development"]
          and sha(receipt)==report["receipts"]["align"] and sha(previous.PLAN)==links["plan"]
          ==report["plan"]==trained["plan"], "v29 transfer chain drift")
    check(verdict["candidate"]==trained["arm"]=="align"
          and parent==verdict["adapter"]==report["adapters"]["align"]==trained["artifact_sha256"]
          and sha(PARENT_TRAIN)==links["training"]["manifest.jsonl"]==trained["manifest_sha256"],
          "wrong parent or training manifest")
    check(sha(P/"transfer_guard_v24.py")==ASSIGNMENT_PIN and
          sha(P/"transfer_digit_v27.py")==previous.ALLOCATOR_PIN and
          sha(P/"transfer_teacher_v29.py")==links["script"]==TEACHER_PIN, "changed allocator")
    pins = previous.verify_sources(PARENT_TRAIN)
    check(pins==links["v28_sources"] and previous.SCREEN_PIN==links["v28_screen"], "v28 drift")
    return dict(parent_receipt=sha(receipt), previous_transfer=DECISION_PIN,
                previous_audit=sha(audit), templates=sha(TEMPLATES),
                v29_sources={p.relative_to(V29).as_posix():sha(p) for p in (PARENT_TRAIN,TEMPLATES)},
                v28_sources=pins, v28_screen=previous.SCREEN_PIN)


def training_rows(path):
    rows = [dict(q,origin="margin-v30/data/manifest.jsonl") for q in read(path)]
    check(len(rows)==len({q["case_id"] for q in rows})==len({q["image_sha256"] for q in rows})==48
          and {(q["scene"],q["regime"]) for q in rows}==
          {(i,key) for i in range(1,17) for key in ("sub","one","multi")}, "incomplete training triples")
    for q in rows:
        values = q["values"]
        check(len(set(values))==len(values)==5 and q["task"]=="difference" and
              q["operands"]==[values[i] for i in q["indices"]] and
              q["expected"]==q["operands"][0]-q["operands"][1]>0 and
              re.fullmatch("[0-9a-f]{64}",q["image_sha256"]), "invalid training chart")
    return rows


def pools(paths, parents, current):
    # v29's training images duplicate v28 first views. Keep both sources explicit
    # for traceability. Its transfer is historical, never a training pool.
    prior, protected = previous.pools(paths,parents)
    trained, tested = ([dict(q,origin=p.relative_to(P).as_posix()) for q in read(p)]
                       for p in (PARENT_TRAIN,TEMPLATES))
    return prior+trained+tested+current, protected+trained+current


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from train_margin_v30 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent","plain",ARM} and dev["plan"]==sha(PLAN), "development drift")
    paths, parents = list(history()), list(parent_pools())
    training = root/"data/manifest.jsonl"
    plan = load(PLAN)
    check(sha(training)==plan["manifest"] and dev["adapters"]["parent"]==plan["parent"]
          and plan["candidate"]==ARM and plan["arms"]==["plain",ARM], "unregistered training inputs")
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path), plan=sha(PLAN),
                   **provenance(dev["adapters"]["parent"]),
                   prior=inventory(paths,previous.HISTORY_PIN),
                   ancestors=inventory(parents,previous.ANCESTOR_PIN),
                   training={training.name:sha(training)}, script=sha(Path(__file__)), dependencies={
                       name:sha(P/(name+".py")) for name in (
                           "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                           "transfer_guard_v24", "transfer_digit_v27", "transfer_teacher_v29",
                           "build_panel_v12", "build_triangle_v11", "build_release_data",
                           "build_difference_v3", "build_palette_v28", "build_margin_v30",
                           "train_margin_v30", "pixels_margin_v30", "audit_triad_v23",
                           "score_prompt_v10", "score_transfer_v6", "format_chart_output")})
    prior, protected = pools(paths,parents,training_rows(training))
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
        q[field] = ref[field].replace("triangle-v29-", "triangle-v30-")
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
                      protected_scope="v4, v20 and v27 training pools plus v28 pilot, alternate and both reserved arms. Also protect all v29 and v30 training charts.",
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
