"""v35 veto on frozen v34 transfer templates. v33 equation is the sole training parent.

Five constrained scenes require 15 distinct target pairs. Through v34 the
10, 12, 14, 15 and 16 interval domains offer only 0, 0, 3, 3 and 6 pairs.
Keep the first common feasible length and check tick clearance before rendering.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import transfer_paired_v34 as previous
from pixels_margin_v30 import PLOT, SIZE, ticks, y_at
from transfer_paired_v34 import (
    MANIFEST, P, SCENES, SEED, archive, authorize, check, choose, cooccurrences,
    encode, exclude_seen, exposure, historical_pairs, inventory, lines, load, options,
    rank_order, read, regression, relation, reload_check, render_panel, run_panel, sha, teacher,
)

ARM = "ruler"
PLAN = P/"ruler-plan-v35.json"
V34 = P/"results/2026-12-18/paired-v34"
TEMPLATES = V34/"transfer/data"/MANIFEST
TRAIN = V34/"data/manifest.jsonl"
PROBE = V34/"data/probe.jsonl"
EXTENT = V34/"extent/data/probe.jsonl"
PARTIAL = P/"results/2026-12-16/views-v16/partial/data/manifest.jsonl"
INTERVALS = (*previous.INTERVALS,17,18)
DECISION_PIN = "28548c988fea770dccb3fcb002ef8110dbce14333befe22cd91b8ca398b986ff"
REGRESSION_PIN = "de6d597d35ecb60d59993f1a5595c118fb72b9191e059456d1f74dd271590738"
SCRIPT_PIN = "dfdd0cf543328c37d004b246ee431f7cde606ffb02b12ec6d7d5f5e83b47c7b9"
EXTENT_PIN = "e3532ad2c291b453fcfe2a1ddc43fa2d9ddc217c63bc63f256db93a2854f0f02"
EXTENT_AUDIT = "217f5a07f5dc91fe787cbd2af34f214747ee62f3b41350628cb048c0f065afea"
PARTIAL_PIN = "c7470226c891b5f78b84d46f611d844d6cc53d2fc8bf0c54da206a91d0956fa3"


def provenance(parent):
    """The rejected v34 model provides history and templates only, never v35 initial weights."""
    decision,dev,reg = [V34/"scores"/f for f in ("transfer.json","dev.json","regression.json")]
    audit = TEMPLATES.parent/"audit.json"
    receipt = V34/"train/joint/train-receipt.json"
    verdict,chart,report,record = map(load,(decision,audit,dev,receipt))
    links = chart["sources"]
    check(sha(decision)==DECISION_PIN and sha(audit)==verdict["audit"]
          and verdict["may_check_reload"] is True and sha(TEMPLATES)==chart["manifest"]
          and sha(dev)==links["development"] and sha(receipt)==report["receipts"]["joint"]
          and sha(previous.PLAN)==links["plan"]==report["plan"]==record["plan"]
          and sha(P/"transfer_paired_v34.py")==links["script"]==SCRIPT_PIN, "v34 source drift")
    check(verdict["candidate"]==record["arm"]=="joint" and
          verdict["adapter"]==report["adapters"]["joint"]==record["artifact_sha256"]
          and parent==report["adapters"]["parent"]==record["parent"], "wrong parent")
    earlier = previous.provenance(parent)
    check(all(links[k]==v for k,v in earlier.items()), "inherited source drift")
    repeat, result = load(V34/"scores/reload.json"),load(reg)
    check(sha(reg)==REGRESSION_PIN and sha(V34/"scores/reload.json")==result["reload"]
          and repeat["transfer"]==DECISION_PIN and repeat["may_check_regression"] is True
          and result["adapter"]==repeat["adapter"]==verdict["adapter"] and result["may_open_fresh"] is False
          and result["regression"]=={"v3":True,"v4":True,"v5":False}, "v34 verdict drift")
    check(sha(TRAIN)==record["manifest_sha256"]==links["training"]["manifest.jsonl"] and
          sha(PROBE)==links["training"]["probe.jsonl"] and sha(V34/"data/audit.json")==links["training_audit"]
          and sha(EXTENT)==EXTENT_PIN and sha(EXTENT.parent/"audit.json")==EXTENT_AUDIT
          and load(EXTENT.parent/"audit.json")["source"]==sha(PROBE) and sha(PARTIAL)==PARTIAL_PIN,
          "v34 chart or partial history drift")
    return dict(earlier, previous_transfer=sha(decision), previous_audit=sha(audit), templates=sha(TEMPLATES),
                previous_regression=REGRESSION_PIN, v16_partial=PARTIAL_PIN, v34_extent=EXTENT_AUDIT,
                v34_sources={p.relative_to(V34).as_posix():sha(p) for p in (TRAIN,PROBE,TEMPLATES,EXTENT)})


def current_rows(root, plan):
    """Exclude all pairs from each visible five-value series, including read-only training cases."""
    from build_ruler_v35 import build
    from range_ruler_v35 import render
    train = root/"data/manifest.jsonl"
    probe = root/"range/data/manifest.jsonl"
    check(sha(train)==plan["manifest"], "training manifest drift")
    rows = build(root)
    check(read(train)==rows, "training replay drift")
    probes,meta = render(root)
    check(read(probe)==probes and sha(probe)==meta["manifest"] and
          (probe.parent/"audit.json").read_bytes()==encode(meta), "range diagnostic drift")
    current = []
    for path,items in ((train,rows),(probe,probes)):
        check(items and len({q["case_id"] for q in items})==len(items), "empty or duplicate cases")
        check(all(len(q["values"])==5 and all(type(v) is int for v in q["values"])
                  and re.fullmatch("[0-9a-f]{64}",q["image_sha256"]) for q in items),
              "incomplete protected chart")
        current.extend(dict(q,origin="ruler-v35/"+path.relative_to(root).as_posix()) for q in items)
    return current,dict(training={train.name:sha(train)},training_audit=sha(train.parent/"audit.json"),
                        range=sha(probe),range_audit=sha(probe.parent/"audit.json"))


def pools(paths, parents, current):
    archived = [dict(q,origin=p.relative_to(P).as_posix())
                for p in (TRAIN,PROBE,TEMPLATES,EXTENT) for q in read(p)]
    check(len(archived)==192+96+192+48 and len({q["image_sha256"] for q in archived})==64+32+32+16,
          "v34 coverage drift")
    return previous.pools([*paths,PARTIAL],parents,archived+current)


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from train_ruler_v35 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent",ARM} and dev["plan"]==sha(PLAN), "development drift")
    plan = load(PLAN)
    check(dev["adapters"]["parent"]==plan["parent"] and plan["candidate"]==ARM
          and adapter["adapter_model.safetensors"]!=plan["parent"]["adapter_model.safetensors"],
          "unregistered candidate")
    paths, parents = list(history()), list(parent_pools())
    current, signatures = current_rows(root,plan)
    sources = dict(candidate=ARM, adapter=adapter, development=sha(path), plan=sha(PLAN),
                   **provenance(dev["adapters"]["parent"]),
                   prior=inventory(paths,teacher.HISTORY_PIN), ancestors=inventory(parents,teacher.ANCESTOR_PIN),
                   **signatures, script=sha(Path(__file__)), dependencies={name:sha(P/(name+".py")) for name in (
                       "transfer_layout_v19", "transfer_layer_v21", "transfer_triad_v23",
                       "transfer_guard_v24", "transfer_digit_v27", "transfer_teacher_v29",
                       "transfer_margin_v30", "build_panel_v12", "build_triangle_v11",
                       "build_release_data", "build_difference_v3", "build_palette_v28",
                       "build_shift_v31", "build_half_v32", "transfer_half_v32", "pixel_half_v32",
                       "build_borrow_v33", "train_borrow_v33", "transfer_borrow_v33",
                       "build_paired_v34", "train_paired_v34", "transfer_paired_v34", "audit_triad_v23",
                       "build_ruler_v35", "train_ruler_v35", "range_ruler_v35", "pixels_margin_v30",
                       "score_prompt_v10", "score_transfer_v6", "format_chart_output")})
    prior, protected = pools(paths,parents,current)
    return prior,protected,sources


def allocate(refs, seen, blocked, avoid):
    """Keep v24 search order and v27 failure handling, adding two common lengths."""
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
        q[field] = ref[field].replace("triangle-v34-", "triangle-v35-")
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
                                      "reserved arms, v30 train and transfer, v31, v32 train, probe, "
                                      "annotated probe and transfer, v33 train, probe and transfer, "
                                      "v34 train, probe, transfer and extent, v35 training and axis diagnostic.",
                      blocked_pairs=len(blocked),
                      previous_chart_cooccurrences=sorted(map(list,targets & avoid)),
                      visible_pairs=len(visible), known_target_overlap=len(targets & historical_pairs(prior)),
                      overlap_scope="Distinct numeric pairs from explicit chart values. Target pairs exclude distractors.",
                      overlap_by_source=exposure(prior, targets, visible))


def tick_audit(intervals,face=None,saved=None):
    """Check label clearance with the renderer's font geometry, no image dependency on replay."""
    result = {}
    for step in (10,20):
        top = intervals*step
        if face is None:
            boxes = saved[str(step)]["boxes"]
        else:
            boxes = []
            for value in range(0,top+1,step):
                a,b,c,d = face.getbbox(str(value),anchor="rm")
                x,y = PLOT[0]-12,y_at(value,top)
                boxes.append([x+a,y+b,x+c,y+d])
        result[str(step)] = ticks(step,top,boxes)
        check(result[str(step)]["clearance"]>0, "zero tick clearance")
    return result


def panel(root, font=None):
    prior, train, sources = inputs(root)
    rows, extra = design(prior, train)
    folder = root / "transfer/data"
    expected = load(TEMPLATES.parent / "audit.json")["environment"]
    if font is not None:
        check(not folder.parent.exists(), "transfer already opened")
        import PIL
        check(expected == {"font":sha(font), "pillow":PIL.__version__}, "render settings drift")
        from build_release_data import get_font
        from build_difference_v3 import GEOMETRY
        check(GEOMETRY["train"][:2]==(SIZE,PLOT), "plot geometry drift")
        extra["ticks"] = tick_audit(extra["intervals"],face=get_font(font,17))
        rebuild = root / "transfer/rebuild"
        for dest in (folder, rebuild):
            check(render_panel(dest, rows, font) == expected, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k,v in images.items()), "rebuild mismatch")
    else:
        extra["ticks"] = tick_audit(extra["intervals"],saved=load(folder/"audit.json")["ticks"])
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
