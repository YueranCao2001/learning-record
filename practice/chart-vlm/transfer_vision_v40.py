"""v40 conditional transfer. Require the frozen development and diagnostic decisions first.

Keep all v37 question strata. Guard visible historical pairs and require every
one of the five points to have a unique integer inverse at its pixel height.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import re

import transfer_splice_v37 as previous
from transfer_splice_v37 import (
    MANIFEST, P, SIZE, SCENES, SEED, V35, V36, XS, TIGHT, FONT_METRICS, archive, authorize,
    check, cooccurrences, encode, exclude_seen, exposure, gap, historical_pairs, lines, load,
    options, place_unit, rank_order, read, regression, relation, reload_check, run_panel, sha, translated,
)

ARM = "vision"
PLAN = P/"vision-plan-v40.json"
V37 = V36.parent/"splice-v37"
V38 = V36.parent/"ticks-v38"
V39 = V36.parent/"sequence-v39"
PLAN39 = "91f36bfb1f22ef623cf86dd624f18f08c185ebd94f51ba87f2e14c6f1db59c10"
SCORE39 = "3fd777c6d858281d907dc03a2a05d65c3262c150aa0c6a83ad3af389cacc19c3"
TEMPLATES = V37/"transfer/data"/MANIFEST
AUDIT_PIN = "88ec9d490b8bc72ced046058f5ad9166160274042977d80083c6a5274c1371d9"
SCRIPT_PIN = "f0834f4839d241fd836a2893866963a306e752827c94d93d2fc25506a06f2bde"
VETO37 = "586dd855e5aef386d8f88b212131da8eb9f49eff53d2a2a967269098d7037844"
VETO38 = "5e822de3444b9909c9e9fbbb9af11de765494def8a1351e69f107da741ea836f"
RECENT = {
    TEMPLATES: "7d9ae0c0cf761569796047bd72f152a4050cfb0448093a140103718fe6531dce",
    V37/"pixel-pair/data/combined.jsonl": "f671c3e5eca3720b0b91af6710728abe3264830412738a51afc23b651fb02dc5",
    V38/"data/repeat.jsonl": "1a1e71835730a23b98f0620470f5b5437aeebe3953dde5098050e1bfc97bc635",
    V38/"data/ticks.jsonl": "b4e82804f6424fec642091600b063ab10fe901ad992e5065003657f3f8748e2a",
    V38/"diagnostic/data/combined.jsonl": "926209546fdd94d805db8d2cb293c8dfe1fdff8fa38cbfce89df72b350bc4628",
    V38/"movement/data/manifest.jsonl": "1e4647c947d823d433831eec2813e282291842342eecf8d73f67057e574b4503",
    V39/"data/manifest.jsonl": "9aa8427d44cd8d995c1d6fa2b738ae29913ee4c03cccd38e27f19d145b17d3cc",
    V39/"diagnostic/data/manifest.jsonl": "c5f0c646100c2b0aa81284311681d1ee2c3845b53531ec36e8372955c6c1d56a",
}
INTERVALS = (21,22,23)


def provenance(parent):
    """Both preceding vetoes must be observable from the recorded responses."""
    import score_ticks_v38 as ticks
    audit = TEMPLATES.parent/"audit.json"
    check(sha(audit)==AUDIT_PIN and sha(P/"transfer_splice_v37.py")==SCRIPT_PIN
          and all(sha(path)==pin for path,pin in RECENT.items()),"prior source drift")
    prior, protected, sources = previous.inputs(V37)
    chart = load(audit)
    check(sources==chart["sources"] and chart["manifest"]==sha(TEMPLATES)
          and load(previous.PLAN)["parent"]==parent, "v37 source mismatch")
    tr = previous.score(V37,chart,True)
    check(sha(V37/"scores/transfer.json")==VETO37 and tr["may_check_reload"] is False
          and tr["transfer_checks"]["axis"] is False, "v37 transfer veto missing")
    dev = ticks.development(V38,True)
    study = ticks.score(V38,True)
    check(sha(V38/"scores/study.json")==VETO38 and dev["adapters"]["parent"]==parent
          and study["may_design_transfer"] is False and study["passes_diagnostic"] is False,
          "v38 diagnostic veto missing")
    return prior,protected


def previous_veto(parent):
    """No v40 transfer if v39 passed, was not evaluated, or advanced beyond its diagnostic."""
    downstream = ("transfer", "repeat", "regression", "independent", "scores/transfer.json",
                  "scores/transfer.jsonl", "scores/reload.json", "scores/regression.json")
    check(not any((V39/name).exists() for name in downstream), "v39 proceeded beyond diagnostic")
    check(sha(P/"sequence-plan-v39.json")==PLAN39 and
          sha(P/"score_sequence_v39.py")==SCORE39, "v39 plan drift")
    import score_sequence_v39 as trial
    dev_path, study_path = V39/"scores/dev.json",V39/"scores/study.json"
    dev = trial.development(V39,True)
    study = trial.score(V39,True)
    check(encode(dev)==dev_path.read_bytes() and encode(study)==study_path.read_bytes() and
          study["dev"]==sha(dev_path) and study["plan"]==dev["plan"]==PLAN39 and
          dev["candidate"]=="sequence" and dev["adapters"]["parent"]==parent,
          "v39 record drift")
    passed = dev["passed"]["sequence"]
    check(type(passed) is bool and dev["may_check_transfer"] is study["dev_pass"] is passed
          and type(study["passes_diagnostic"]) is bool and study["may_design_transfer"] is False
          and (passed is False or study["passes_diagnostic"] is False), "v39 veto missing")
    return dict(plan=PLAN39,development=sha(dev_path),study=sha(study_path),
                stop="diagnostic" if passed else "development")


def require_candidate(root):
    """An edited pass flag, a dev winner other than vision or a veto never opens transfer."""
    path = root/"scores/dev.json"
    evidence = root/"scores/study.json"
    adapter = authorize(load(path),ARM)
    check(load(evidence)["may_design_transfer"] is True, "diagnostic locked")
    import score_vision_v40 as trial
    dev = trial.development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          dev["plan"]==sha(PLAN), "development drift")
    study = trial.score(root,True)
    check(encode(study)==evidence.read_bytes() and study["dev"]==sha(path)
          and study["plan"]==sha(PLAN) and study["dev_pass"] is True
          and study["passes_diagnostic"] is True and study["tick_protection"] is True
          and len(study["leave_one_out"])==16 and min(study["leave_one_out"])>0
          and study["may_design_transfer"] is True, "diagnostic drift")
    plan = load(PLAN)
    check(plan["candidate"]==ARM and dev["adapters"]["parent"]==plan["parent"] and
          adapter["adapter_model.safetensors"]!=plan["parent"]["adapter_model.safetensors"],
          "candidate or parent mismatch")
    check(study["manifest"]==sha(root/"diagnostic/data/manifest.jsonl"), "diagnostic manifest drift")
    return adapter,plan["parent"]


def inputs(root):
    adapter, parent = require_candidate(root)
    veto = previous_veto(parent)
    prior, protected = provenance(parent)
    pool = {p.relative_to(P).as_posix():digest for p,digest in RECENT.items()}
    for p in RECENT:
        rows = [dict(q,origin=p.relative_to(P).as_posix()) for q in read(p)]
        prior.extend(rows)
        protected.extend(rows)
    rel = "diagnostic/data/manifest.jsonl"
    items = read(root/rel)
    check(len(items)==144 and len({q["image_sha256"] for q in items})==48
          and all(len(q["values"])==5 for q in items), "v40 diagnostic coverage")
    check(not {q["image_sha256"] for q in items} & {q.get("image_sha256") for q in prior},
          "reused diagnostic PNG")
    rows = [dict(q,origin="vision-v40/"+rel) for q in items]
    prior.extend(rows)
    protected.extend(rows)
    now = {rel:sha(root/rel)}
    check(not (root/"data/manifest.jsonl").exists() or
          sha(root/"data/manifest.jsonl")==RECENT[V39/"data/manifest.jsonl"], "unexpected v40 train data")
    sources = dict(candidate=ARM, adapter=adapter, plan=sha(PLAN), development=sha(root/"scores/dev.json"),
                   study=sha(root/"scores/study.json"), previous_audit=AUDIT_PIN, v37_veto=VETO37, v38_veto=VETO38,
                   recent=pool, v39_veto=veto, current=now, script=sha(Path(__file__)),
                   dependencies={k:sha(P/(k+".py")) for k in ("score_vision_v40","score_sequence_v39","score_ticks_v38",
                     "transfer_splice_v37","transfer_guard_v24","transfer_layout_v19","audit_triad_v23")})
    return prior,protected,sources


def plot(intervals):
    check(intervals in INTERVALS, "unsupported scale")
    return 96,120,704,120+14*intervals


def y_at(value,top,intervals):
    _,first,_,bottom = plot(intervals)
    return bottom-round(value*((bottom-first)/top))


@lru_cache(maxsize=6)
def unique(step,intervals):
    check(step in (10,20), "unknown step")
    top = step*intervals
    ys = {v:y_at(v,top,intervals) for v in range(1,top)}
    counts = Counter(ys.values())
    return frozenset(v for v,y in ys.items() if counts[y]==1)


def complete(ref, intervals, triple, seen):
    """Same v24 distractor ordering, excluding positions with nonunique inverse heights."""
    indices = SCENES[ref["scene"]-1][1]
    outside = [i for i in rank_order(ref) if i not in indices]
    check([ref["values"][i] for i in indices] == list(ref["triplet"]), "target positions")
    top = intervals*ref["tick_step"]
    eligible = unique(ref["tick_step"],intervals)
    rng = Random(SEED+ref["scene"])
    domains = []
    for i in outside:
        old = ref["values"][i]
        domain = range(2,triple[2]-2) if old<ref["triplet"][2] else range(triple[0]+3,top-1)
        pool = [v for v in domain if v!=old]
        rng.shuffle(pool)
        domains.append([v for v in pool if v in eligible])
    for a,b in product(*domains):
        if b-a<3:
            continue
        values = [0]*5
        for i,v in zip([*indices,*outside],(*triple,a,b),strict=True):
            values[i] = v
        if tuple(values) not in seen:
            return values
    return None


def choose(refs, intervals, pools, seen, taken=frozenset()):
    if not refs:
        return {}
    first,*rest = refs
    k = first["scene"]
    for _,triple,pairs in pools[k]:
        if taken & pairs:
            continue
        values = complete(first,intervals,triple,seen)
        if values is None:
            continue
        solution = choose(rest,intervals,pools,seen|{tuple(values)},taken|pairs)
        if solution is not None:
            return {k:values,**solution}
    return None


def capacity(refs,blocked):
    """Even before filtering ambiguous points the original 20-interval design cannot fit."""
    tight = [r for r in refs if r["scene"] in TIGHT]
    check(tuple(r["scene"] for r in tight)==TIGHT and all(r["tick_step"]==10 for r in tight), "tight strata")
    attempts = []
    for n in previous.INTERVALS:
        candidates = [options(r,n,blocked,set()) for r in tight]
        available = {edge for pool in candidates for _,_,edges in pool for edge in edges}
        check(len(available)<3*len(TIGHT), "prior length not ruled out")
        attempts.append(dict(intervals=n,scenes=list(TIGHT),counts=list(map(len,candidates)),
                             distinct_pairs=len(available),required=3*len(TIGHT),assigned=False))
    return attempts


def allocate(refs, seen, blocked, avoid):
    attempts = capacity(refs,blocked)
    for n in INTERVALS:
        pools = {}
        for r in refs:
            domain = unique(r["tick_step"],n)
            pools[r["scene"]] = [choice for choice in options(r,n,blocked|avoid,avoid)
                                 if all(x in domain for x in choice[1])]
        order = sorted(refs,key=lambda r:len(pools[r["scene"]]))
        result = choose(order,n,pools,seen)
        attempts.append(dict(intervals=n,legal_triples=[len(v) for v in pools.values()],assigned=result is not None))
        if result is not None:
            return n,result,attempts
    raise ValueError("no unique, disjoint transfer panel fits the registered canvas")


def substitute(ref, values, intervals):
    step = ref["tick_step"]
    hml = [values[k] for k in SCENES[ref["scene"]-1][1]]
    q = dict(ref, values=values, triplet=hml, top_tick=intervals*step)
    q.pop("image_sha256")
    check(rank_order(q) == rank_order(ref) and len(set(values)) == 5 and
          all(a != b for a,b in zip(values, ref["values"], strict=True)) and
          intervals in INTERVALS and set(values)<=unique(step,intervals) and 0 < min(values) < max(values) < q["top_tick"] and
          all(x % step for x in hml), "rank, scale or tick drift")
    for field in ("case_id", "image_id", "pair_id", "image_path"):
        q[field] = ref[field].replace("triangle-v37-", "triangle-v40-")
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
    check(len(targets)==48 and not targets & (blocked|avoid), "target contamination")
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
                                      "v34 train, probe, transfer and extent, v35 train, axis diagnostic and transfer. "
                                      "v36 and v37 transfer and v37 pixel pairs, both v38 training arms, v38 diagnostics and "
                                      "movement, v39 train and diagnostic, v40 reused train and its new diagnostic. "
                                      "Also reject all older visible target pairs.",
                      unique_inverse_points=80,strict_blocked_pairs=len(blocked|avoid),
                      blocked_pairs=len(blocked),
                      previous_chart_cooccurrences=sorted(map(list,targets & avoid)),
                      visible_pairs=len(visible), known_target_overlap=len(targets & historical_pairs(prior)),
                      overlap_scope="Distinct numeric pairs from explicit chart values. Target pairs exclude distractors.",
                      overlap_by_source=exposure(prior, targets, visible))


def font_geometry(font):
    from build_release_data import get_font
    groups = previous.font_geometry(font)
    face = get_font(font,17)
    for value in range(401,20*max(INTERVALS)+1):
        check(tuple(face.getbbox(str(value),anchor="rm"))==(-30,-6,0,7) and
              tuple(face.getbbox(str(value),anchor="mm",stroke_width=2))==(-17,-8,17,9),
              "numeric glyph metrics changed")
    return groups


def tick_audit(step,intervals):
    check(step in (10,20),"unknown tick step")
    ys = [y_at(i*step,step*intervals,intervals) for i in range(intervals+1)]
    boxes = [[84-10*len(str(i*step)),y-6,84,y+7] for i,y in enumerate(ys)]
    spacing = min(a-b for a,b in zip(ys,ys[1:]))
    clearance = min(a[1]-b[3] for a,b in zip(boxes,boxes[1:]))
    check(spacing==14 and clearance>0,"tick clearance")
    return dict(boxes=boxes,clearance=clearance,min_spacing=spacing)


def geometry(rows,groups):
    check(sha256(encode(groups)).hexdigest()==FONT_METRICS,"source or glyph drift")
    intervals = rows[0]["top_tick"]//rows[0]["tick_step"]
    bounds = plot(intervals)
    bottom = bounds[3]
    check(SIZE==(752,480) and previous.PLOT==(96,120,704,400),"plot drift")
    ticks = {str(s):tick_audit(s,intervals) for s in (10,20)}
    charts,shifted = {},[]
    # The two annotation conditions share exactly the same chart geometry, including the unit.
    for a,b in zip(rows[::12],rows[6::12],strict=True):
        fixed = ("scene","color","tick_step","top_tick","chart_type","source_group","unit","values")
        check(a["value_labels"] is False and b["value_labels"] is True and all(a[k]==b[k] for k in fixed),
              "inconsistent paired views")
        s,top = a["tick_step"],a["top_tick"]
        src = groups[a["source_group"]]
        check(top==intervals*s and src["kind"]==a["chart_type"] and src["unit"]==a["unit"] and
              [src["labels"][i] for i in a["indices"]]==a["operand_labels"],"source mismatch")
        check(set(a["values"])<=unique(s,intervals), "nonunique integer position")
        points = [[x,y_at(v,top,intervals)] for x,v in zip(XS,a["values"],strict=True)]
        annotations = []
        for (x,y),v in zip(points,a["values"],strict=True):
            half = 5*len(str(v))+2
            annotations.append([x-half,y-23,x+half,y-6])
        unit = place_unit(translated(src["unit_box"],96,88),annotations)
        if unit["dy"]:
            shifted.append(a["scene"])
        title = translated(src["title_boxes"]["lm" if s==20 else "mm"],96 if s==20 else 376,45)
        labels = [translated(box,x,min(bottom+27,465)) for box,x in zip(src["label_boxes"],XS,strict=True)]
        axes = [title,unit["final"],*labels,*ticks[str(s)]["boxes"]]
        text = axes+annotations
        check(all(0<=x<r<=SIZE[0] and 0<=y<d<=SIZE[1] for x,y,r,d in text),"text outside canvas")
        # Cover the entire data area, including the grid, line endcaps and seven-pixel point markers.
        margin = min(gap(box,[95,113,706,bottom+8]) for box in axes)
        clear = min(gap(x,y) for x,y in combinations(text,2))
        check(margin>0 and clear>0,"axis, title or data overlap")
        charts[str(a["scene"])] = dict(points=points,unit=unit,title=title,labels=labels,annotations=annotations,
                                     min_text_gap=clear,min_axis_data_gap=margin)
    return dict(canvas=list(SIZE),before=list(previous.PLOT),plot=list(bounds),metrics=groups,
                shifted_scenes=shifted,charts=charts),ticks


def render_panel(folder,rows,font,geometry):
    """Same source, colours, grid and fonts as v35, with the measured v40 coordinates."""
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import get_font,TEXT
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette = GEOMETRY["train"]
    left,top,right,bottom = geometry["plot"]
    intervals = (bottom-top)//14
    face = {s:get_font(font,s) for s in (17,20,21,32)}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows[::6]:
        record = geometry["charts"][str(q["scene"])]
        src = geometry["metrics"][q["source_group"]]
        color,s = q["color"],q["tick_step"]
        check(color in palette and size==SIZE,"image drift")
        image = Image.new("RGB",size,bg)
        draw = ImageDraw.Draw(image)
        draw.text((left if s==20 else size[0]//2,45),src["title"],font=face[32],fill=TEXT,anchor="lm" if s==20 else "mm")
        draw.text((left,88+record["unit"]["dy"]),"单位："+src["unit"],font=face[20],fill=TEXT,anchor="lm")
        for tick in range(0,q["top_tick"]+1,s):
            y = y_at(tick,q["top_tick"],intervals)
            draw.line((left,y,right,y),fill="#C3CCD1",width=1)
            draw.text((left-12,y),str(tick),font=face[17],fill=TEXT,anchor="rm")
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2)
        for x,label in zip(XS,src["labels"],strict=True):
            draw.text((x,min(bottom+27,465)),label,font=face[21],fill=TEXT,anchor="mm")
        points = list(map(tuple,record["points"]))
        if q["chart_type"]=="bar":
            for x,y in points:
                draw.rectangle((x-32,y,x+32,bottom-1),fill=color)
        else:
            draw.line(points,fill=color,width=5)
            for x,y in points:
                draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=bg,width=1)
        if q["value_labels"]:
            for (x,y),v in zip(points,q["values"],strict=True):
                draw.text((x,y-15),str(v),font=face[17],fill=TEXT,stroke_width=2,stroke_fill=bg,anchor="mm")
        image.save(folder/q["image_path"],format="PNG")
    return {"font":sha(font),"pillow":PIL.__version__}


def panel(root, font=None):
    prior, train, sources = inputs(root)
    rows, extra = design(prior, train)
    folder = root / "transfer/data"
    expected = load(TEMPLATES.parent / "audit.json")["environment"]
    if font is not None:
        check(not folder.parent.exists(), "transfer already opened")
        import PIL
        check(expected == {"font":sha(font), "pillow":PIL.__version__}, "render settings drift")
        extra["geometry"],extra["ticks"] = geometry(rows,font_geometry(font))
        rebuild = root / "transfer/rebuild"
        for dest in (folder, rebuild):
            check(render_panel(dest, rows, font, extra["geometry"]) == expected, "render settings changed")
        images = {r["image_path"]: sha(folder/r["image_path"]) for r in rows[::6]}
        check(all(sha(rebuild/k) == v for k,v in images.items()), "rebuild mismatch")
    else:
        extra["geometry"],extra["ticks"] = geometry(rows,load(folder/"audit.json")["geometry"]["metrics"])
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
