"""v37 splice veto. Preserve question strata, source ranks and same-image comparisons.

The tight step-10 scenes need 15 disjoint operand pairs. Prove every old
length, including 19, insufficient before extending the plot bottom by 8 px.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

import transfer_balance_v36 as previous
from transfer_balance_v36 import (
    MANIFEST, P, SIZE, SCENES, SEED, V35, archive, authorize, check, choose, cooccurrences,
    encode, exclude_seen, exposure, historical_pairs, inventory, lines, load, options,
    rank_order, read, regression, relation, reload_check, run_panel, sha, teacher,
)

ARM = "splice"
PLAN = P/"splice-plan-v37.json"
V36 = P/"results/2026-12-18/balance-v36"
TEMPLATES = V36/"transfer/data"/MANIFEST
DONOR = P/"results/2026-12-17/layer-v21/variants/late/receipt.json"
DONOR_PIN = "889fd7c63008e734ad08b21f2fb89c85789ac6cf533338c2c0b5ede3f91b7af8"
AUDIT_PIN = "2da48422c1f39f68eb6595eb514630c150559b59a4d88b9f855f0828da3702da"
SCRIPT_PIN = "1af954a82d364670f08bac62808e11170f55076869c903dcfda47ba5e4a1f27d"
INTERVALS = (*previous.INTERVALS,20)
TIGHT = (2,3,4,7,8)
PLOT = (96,120,704,400)
XS = (157,278,400,522,643)
FONT_METRICS = "bcbf75a9d3cfa97cca7729b0b1d085950da6c889ba45b7ba4a84428d3cd23afe"


def provenance(parent):
    """v36 is an excluded panel and a mandatory prior veto. The donor and the parent are separate."""
    from balance_v36 import development
    audit = TEMPLATES.parent/"audit.json"
    chart = load(audit)
    links = chart["sources"]
    check(sha(audit)==AUDIT_PIN and sha(TEMPLATES)==chart["manifest"]
          and sha(P/"transfer_balance_v36.py")==links["script"]==SCRIPT_PIN
          and all(sha(P/(k+".py"))==v for k,v in links["dependencies"].items()), "v36 source drift")
    dev = development(V36,True)
    check(sha(V36/"scores/dev.json")==links["development"] and sha(previous.PLAN)==links["plan"]==dev["plan"]
          and links["candidate"]=="balance" and authorize(dev,"balance")==links["adapter"]
          and dev["adapters"]["parent"]==parent, "v36 identity drift")
    earlier = previous.provenance(parent)
    check(all(links[k]==v for k,v in earlier.items()), "inherited source drift")
    result = dict(earlier,previous_audit=sha(audit),templates=sha(TEMPLATES),
                  previous_regression=None,v36_sources={TEMPLATES.relative_to(V36).as_posix():sha(TEMPLATES)})
    return dict(result,**previous_veto(chart))


def previous_veto(chart):
    """Recompute the first negative decision from the archived predictions. Missing results never count as vetoes."""
    folder = V36/"scores"
    transfer = previous.score(V36,chart,True)
    proof = dict(previous_transfer=sha(folder/"transfer.json"))
    if transfer["may_check_reload"] is False:
        check(any(ok is False for ok in transfer["transfer_checks"].values()), "no transfer veto")
        return dict(proof,v36_veto="transfer")
    repeat = previous.reload_check(V36,transfer,True)
    proof["v36_reload"] = sha(folder/"reload.json")
    if repeat["may_check_regression"] is False:
        check(repeat["repeat"]["changed"], "no reload veto")
        return dict(proof,v36_veto="reload")
    decision = previous.regression(V36,repeat,True)
    checks = decision["regression"]
    check(decision["may_open_fresh"] is False and any(ok is False for ok in checks.values()),
          "v36 not vetoed")
    return dict(proof,previous_regression=sha(folder/"regression.json"),
                v36_veto=next(k for k,v in checks.items() if v is False))


def pools(paths, parents):
    prior,protected = previous.pools(paths,parents)
    rows = [dict(q,origin=TEMPLATES.relative_to(P).as_posix()) for q in read(TEMPLATES)]
    check(len(rows)==192 and len({q["image_sha256"] for q in rows})==32, "v36 coverage drift")
    return prior+rows,protected+rows


def inputs(root):
    path = root/"scores/dev.json"
    adapter = authorize(load(path),ARM)
    from splice_v37 import development
    from build_palette_v28 import history, parent_pools

    dev = development(root,True)
    check(authorize(dev,ARM)==adapter and encode(dev)==path.read_bytes() and
          set(dev["adapters"])=={"parent",ARM} and dev.get("plan",sha(PLAN))==sha(PLAN),"development drift")
    plan = load(PLAN)
    check(dev["adapters"]["parent"]==plan["parent"] and plan["candidate"]==ARM
          and sha(DONOR)==DONOR_PIN and plan["donor"]==load(DONOR)["artifact_sha256"]
          and len({a["adapter_model.safetensors"] for a in (adapter,plan["parent"],plan["donor"])})==3,
          "unregistered candidate or donor")
    paths, parents = list(history()),list(parent_pools())
    proof = provenance(plan["parent"])
    sources = dict(candidate=ARM,adapter=adapter,development=sha(path),plan=sha(PLAN),**proof,
                   prior=inventory(paths,teacher.HISTORY_PIN),ancestors=inventory(parents,teacher.ANCESTOR_PIN),
                   donor_receipt=DONOR_PIN,script=sha(Path(__file__)),dependencies={"transfer_balance_v36":SCRIPT_PIN,
                                                                                  "splice_v37":sha(P/"splice_v37.py")})
    prior,protected = pools(paths,parents)
    return prior,protected,sources


def capacity(refs, blocked):
    """A necessary condition even before selecting distractors. Never use inference outputs."""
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
    pools = {r["scene"]:options(r,20,blocked,avoid) for r in refs}
    order = sorted(refs,key=lambda r:len(pools[r["scene"]]))
    result = choose(order,20,pools,seen)
    check(result is not None,"no disjoint assignment at 20 intervals")
    attempts.append(dict(intervals=20,legal_triples=[len(v) for v in pools.values()],assigned=True))
    return 20,result,attempts


def substitute(ref, values, intervals):
    step = ref["tick_step"]
    hml = [values[k] for k in SCENES[ref["scene"]-1][1]]
    q = dict(ref, values=values, triplet=hml, top_tick=intervals*step)
    q.pop("image_sha256")
    check(rank_order(q) == rank_order(ref) and len(set(values)) == 5 and
          all(a != b for a,b in zip(values, ref["values"], strict=True)) and
          intervals==20 and 0 < min(values) < max(values) < q["top_tick"] and
          all(x % step for x in hml), "rank, scale or tick drift")
    for field in ("case_id", "image_id", "pair_id", "image_path"):
        q[field] = ref[field].replace("triangle-v36-", "triangle-v37-")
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
                                      "v34 train, probe, transfer and extent, v35 train, axis diagnostic and transfer. "
                                      "v36 transfer. No new v37 training data.",
                      blocked_pairs=len(blocked),
                      previous_chart_cooccurrences=sorted(map(list,targets & avoid)),
                      visible_pairs=len(visible), known_target_overlap=len(targets & historical_pairs(prior)),
                      overlap_scope="Distinct numeric pairs from explicit chart values. Target pairs exclude distractors.",
                      overlap_by_source=exposure(prior, targets, visible))


def font_geometry(font):
    """Measure the pinned font only. The archived metrics also support stdlib-only replay."""
    from build_release_data import get_font
    from build_difference_v3 import SOURCES,GEOMETRY
    check(GEOMETRY["train"][:2]==(SIZE,previous.PLOT), "old geometry drift")
    faces = {s:get_font(font,s) for s in (17,20,21,32)}
    for value in range(401):
        w = 10*len(str(value))
        check(tuple(faces[17].getbbox(str(value),anchor="rm"))==(-w,-6,0,7) and
              tuple(faces[17].getbbox(str(value),anchor="mm",stroke_width=2))==(-w//2-2,-8,w//2+2,9),
              "numeric glyph metrics changed")
    groups = {}
    for kind,pool in SOURCES["train"].items():
        for src in pool:
            groups[src.group] = dict(kind=kind,title=src.title,unit=src.unit,labels=list(src.labels),
                title_boxes={a:list(faces[32].getbbox(src.title,anchor=a)) for a in ("mm","lm")},
                unit_box=list(faces[20].getbbox("单位："+src.unit,anchor="lm")),
                label_boxes=[list(faces[21].getbbox(x,anchor="mm")) for x in src.labels])
    return groups


def translated(box,x,y):
    a,b,c,d = box
    return [x+a,y+b,x+c,y+d]


def gap(a,b):
    """Positive on either axis means the two ink envelopes have positive clearance."""
    return max(a[0]-b[2],b[0]-a[2],a[1]-b[3],b[1]-a[3])


def place_unit(unit,annotations):
    before = min(gap(unit,b) for b in annotations)
    dy = -2 if before<=0 else 0
    moved = translated(unit,0,dy)
    after = min(gap(moved,b) for b in annotations)
    check(after>0,"unit/annotation conflict after fixed adjustment")
    return dict(original=unit,final=moved,dy=dy,before=before,after=after)


def y_at(value,top):
    return PLOT[3]-round(value*((PLOT[3]-PLOT[1])/top))


def tick_audit(step):
    check(step in (10,20),"unknown tick step")
    ys = [y_at(i*step,step*20) for i in range(21)]
    boxes = [[84-10*len(str(i*step)),y-6,84,y+7] for i,y in enumerate(ys)]
    spacing = min(a-b for a,b in zip(ys,ys[1:]))
    clearance = min(a[1]-b[3] for a,b in zip(boxes,boxes[1:]))
    check(spacing==14 and clearance>0,"tick clearance")
    return dict(boxes=boxes,clearance=clearance,min_spacing=spacing)


def geometry(rows,groups):
    check(sha256(encode(groups)).hexdigest()==FONT_METRICS,"source or glyph drift")
    check(SIZE==(752,480) and previous.PLOT==(96,120,704,392) and PLOT==(96,120,704,400),"plot drift")
    ticks = {str(s):tick_audit(s) for s in (10,20)}
    charts,shifted = {},[]
    # The two annotation conditions share exactly the same chart geometry, including the unit.
    for a,b in zip(rows[::12],rows[6::12],strict=True):
        fixed = ("scene","color","tick_step","top_tick","chart_type","source_group","unit","values")
        check(a["value_labels"] is False and b["value_labels"] is True and all(a[k]==b[k] for k in fixed),
              "inconsistent paired views")
        s,top = a["tick_step"],a["top_tick"]
        src = groups[a["source_group"]]
        check(top==20*s and src["kind"]==a["chart_type"] and src["unit"]==a["unit"] and
              [src["labels"][i] for i in a["indices"]]==a["operand_labels"],"source mismatch")
        points = [[x,y_at(v,top)] for x,v in zip(XS,a["values"],strict=True)]
        annotations = []
        for (x,y),v in zip(points,a["values"],strict=True):
            half = 5*len(str(v))+2
            annotations.append([x-half,y-23,x+half,y-6])
        unit = place_unit(translated(src["unit_box"],96,88),annotations)
        if unit["dy"]:
            shifted.append(a["scene"])
        title = translated(src["title_boxes"]["lm" if s==20 else "mm"],96 if s==20 else 376,45)
        labels = [translated(box,x,427) for box,x in zip(src["label_boxes"],XS,strict=True)]
        axes = [title,unit["final"],*labels,*ticks[str(s)]["boxes"]]
        text = axes+annotations
        check(all(0<=x<r<=SIZE[0] and 0<=y<d<=SIZE[1] for x,y,r,d in text),"text outside canvas")
        # Cover the entire data area, including the grid, line endcaps and seven-pixel point markers.
        margin = min(gap(box,[95,113,706,408]) for box in axes)
        clear = min(gap(x,y) for x,y in combinations(text,2))
        check(margin>0 and clear>0,"axis, title or data overlap")
        charts[str(a["scene"])] = dict(points=points,unit=unit,title=title,labels=labels,annotations=annotations,
                                     min_text_gap=clear,min_axis_data_gap=margin)
    return dict(canvas=list(SIZE),before=list(previous.PLOT),plot=list(PLOT),metrics=groups,
                shifted_scenes=shifted,charts=charts),ticks


def render_panel(folder,rows,font,geometry):
    """Same source, colours, grid and fonts as v35, with the measured v37 coordinates."""
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import get_font,TEXT
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette = GEOMETRY["train"]
    left,top,right,bottom = PLOT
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
            y = y_at(tick,q["top_tick"])
            draw.line((left,y,right,y),fill="#C3CCD1",width=1)
            draw.text((left-12,y),str(tick),font=face[17],fill=TEXT,anchor="rm")
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2)
        for x,label in zip(XS,src["labels"],strict=True):
            draw.text((x,bottom+27),label,font=face[21],fill=TEXT,anchor="mm")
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
