"""Paired 240/320 axis limits on fresh step-20 charts. No candidate selection."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import re

import build_paired_v34 as paired
from build_paired_v34 import (P, PLOT, SIZE, V33, XS, archive, check, cooccurrences, encode,
                              historical_pairs, lines, original, questions, read, sha, scan, ticks, y_at)
from transfer_layout_v19 import REFERENCE, REF_SHA, changes, load, read_cases, read_run
from transfer_margin_v30 import pools

V34 = P/"results/2026-12-18/paired-v34"
FILES = {
    "data/manifest.jsonl":"a8a8ababbfe3ad241978e9076bab90208ccb07a9b62f7603bd1392986d0ce588",
    "data/probe.jsonl":"f37dde2b2e1042f6511353498e7cbeb70fec211fc99e51878c03c417b08c5efb",
    "extent/data/probe.jsonl":"e3532ad2c291b453fcfe2a1ddc43fa2d9ddc217c63bc63f256db93a2854f0f02",
    "transfer/data/combined.jsonl":"0013d5bc0ba7d000bb7277612aaaba604eda0106dc840d700d370e2e772ce077",
}
ARMS = ("parent","ruler")
ROLES = ("diff","high","low")
TOPS = (240,320)
STEP,SEED = 20,351218
# Group, high/low positions, on-tick values, common within-cell offset, palette.
# Lock the eight gaps before inference. Match both chart types on mean gap and
# offsets, using all six training sources. Backgrounds differ across positions.
SPECS = (
    ("v3-shift",3,1,180,140,5,0),
    ("v3-cloth",1,2,200,140,5,0),
    ("v3-shift",1,4,200,120,-5,1),
    ("v3-cloth",4,1,200,100,10,1),
    ("v3-prints",0,1,220,100,-10,1),
    ("v3-tasting",3,0,200,60,10,1),
    ("v3-bags",1,3,200,40,-5,0),
    ("v3-journey",2,3,200,20,-10,0),
)


def history():
    visible,old_images,base = paired.inventory()
    check(all(sha(V34/f)==sig for f,sig in FILES.items()),"v34 drift")
    prior,_ = pools(original.history(),original.parent_pools(),read(paired.V30/"data/manifest.jsonl"))
    files = [paired.V30/"transfer/data/combined.jsonl",paired.V31/"data/manifest.jsonl",
             *[paired.V32/k for k in paired.PREVIOUS],*[V33/k for k in paired.RECENT]]
    prior.extend(q for f in files for q in read(f))
    check(cooccurrences(prior)|historical_pairs(prior)==visible,"historical coverage")
    partial = P/"results/2026-12-16/views-v16/partial/data/manifest.jsonl"
    check(sha(partial)=="c7470226c891b5f78b84d46f611d844d6cc53d2fc8bf0c54da206a91d0956fa3","partial drift")
    recent = [q for f in FILES for q in read(V34/f)]+read(partial)
    visible.update(cooccurrences(recent)|historical_pairs(recent))
    old_images.update(q["image_sha256"] for q in recent)
    prior.extend(recent)
    points = {(q.get("source_group"),j,v) for q in prior for j,v in enumerate(q.get("values",[]))}
    reads = {(q.get("read_label"),q["expected"]) for q in prior if q.get("task")=="read"}
    v5 = {q["question"] for f in original.history() if any(t.endswith("-v5") for t in f.parts)
          for q in read(f)}
    check(len(visible)==12571 and len(v5)==116,"history drift")
    meta = dict(prior=base,v34=FILES,v16_partial=sha(partial),font=base["font"],visible=len(visible),
                available_tick_pairs=len(original.all_pairs(range(20,240,20))-visible),
                visible_sha256=sha256(encode(sorted(visible))).hexdigest())
    return visible,old_images,points,reads,v5,meta


def make_rows(scene,g,i,j,values,color):
    rows = []
    for top in TOPS:
        key = f"range-v35-{scene:02d}-{top}"
        q = original.chart(key,g,values.copy(),STEP,color,False,"diagnostic")
        q.update(scene=scene,family=(scene+1)//2,position="tick" if scene%2 else "inside",
                 top_tick=top,bins=top//STEP,image_id=key,pair_id=f"range-v35-{scene:02d}",
                 pair_kind="axis_extent")
        diff,hi,lo = questions(q,i,j)
        rows.extend((diff,dict(hi,point=i),dict(lo,point=j)))
    return rows


def validate(rows,visible,points,reads,v5):
    check(len(rows)==len({r["case_id"] for r in rows})==96 and
          len({r["image_path"] for r in rows})==32,"panel size or duplicate id")
    seen,labels = set(),set()
    old = []
    for n,q in enumerate(rows[::6]):
        g,i,j,h,l,z,c = SPECS[n//2]
        if n%2:
            h,l = h+z,l+z
        v = q["values"]
        check(len(v)==len(set(v))==5 and all(type(x) is int and 10<=x<=230 for x in v)
              and [v[i],v[j]]==[h,l] and h>l and h%STEP==l%STEP and bool(h%STEP)==bool(n%2),
              "changed positions or operands")
        wanted = make_rows(n+1,g,i,j,v,original.COLORS[c])
        for actual,expected in zip(rows[6*n:6*n+6],wanted,strict=True):
            check({k:a for k,a in actual.items() if k!="image_sha256"}==expected
                  and actual["question"] not in v5,"different scene, view or question")
        pairs = original.all_pairs(v)
        current = {(g,k,x) for k,x in enumerate(v)}
        check(not (pairs&seen or pairs&visible or labels&current),"chart overlap")
        seen.update(pairs)
        labels.update(current)
        for pos,result in zip((i,j),wanted[1:3],strict=True):
            check((result["read_label"],result["expected"]) not in reads,"old read target")
            if (g,pos,v[pos]) in points:
                old.append(result["case_id"])
    cells = Counter((q["position"],q["chart_type"],q["color"]) for q in rows[::6])
    check(cells=={k:2 for k in product(("tick","inside"),("line","bar"),original.COLORS)},
          "strata drift")
    check(len(seen)==160 and len(labels)==80,"reuse")
    return old


def design():
    visible,old_images,points,reads,v5,meta = history()
    rng = Random(SEED)
    targets = {(h+d,l+d) for _,_,_,h,l,z,_ in SPECS for d in (0,z)}
    check(len(targets)==16 and not targets&visible,"prior pair reuse")
    reserved = {(g,k,v+d) for g,i,j,h,l,z,_ in SPECS for d in (0,z) for k,v in ((i,h),(j,l))}
    blocked = visible|targets
    rows = []
    ranks = Counter()
    for g,i,j,h,l,z,c in SPECS:
        edges = {(g,k,x) for k in range(5) for x in (*range(4,10),*range(231,237))}
        for d in (0,z):
            v = original.context(rng,g,240,h+d,l+d,i,j,blocked,reserved|edges,ranks)
            reserved.update((g,k,x) for k,x in enumerate(v))
            blocked.update(original.all_pairs(v))
            rows.extend(make_rows(1+len(rows)//6,g,i,j,v,original.COLORS[c]))
    old = validate(rows,visible,points,reads,v5)
    meta.update(seed=SEED,script=sha(Path(__file__)),history_script=sha(P/"build_paired_v34.py"),
                scenes=16,images=32,rows=96,unique_pairs=160,target_pairs=16,prior_overlap=0,
                old_read_targets=0,previously_visible_points=old,pillow="13.0.0")
    return rows,meta,old_images


def render(root,font=None,images=False):
    rows,meta,old = design()
    folder = root/"range/data"
    manifest = folder/"manifest.jsonl"
    if font:
        import PIL
        from PIL import Image,ImageColor
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,get_font,render as draw
        check(not folder.exists() and sha(font)==meta["font"] and PIL.__version__==meta["pillow"],
              "environment or output folder")
        sources = {s.group:s for group in SOURCES["train"].values() for s in group}
        size,plot,bg,colours = GEOMETRY["train"]
        check((size,plot)==(SIZE,PLOT) and tuple(colours)==original.COLORS,"renderer drift")
        face = get_font(font,17)
    else:
        prior = read(manifest)
        saved = load(folder/"audit.json")
    meta["ticks"] = {}
    for top in TOPS:
        if font:
            boxes = []
            for value in range(0,top+1,STEP):
                a,b,c,d = face.getbbox(str(value),anchor="rm")
                x,y = PLOT[0]-12,y_at(value,top)
                boxes.append([x+a,y+b,x+c,y+d])
        else:
            boxes = saved["ticks"][str(top)]["boxes"]
        scale = ticks(STEP,top,boxes)
        check(scale["clearance"]>0,"tick overlap")
        meta["ticks"][str(top)] = scale
    if font:
        (folder/"images").mkdir(parents=True)
    hashes,centers = set(),{}
    for n in range(0,len(rows),3):
        q = rows[n]
        path = folder/q["image_path"]
        top,key = q["top_tick"],q["image_id"]
        if font:
            src = sources[q["source_group"]]
            check([src.labels[i] for i in q["indices"]]==q["operand_labels"] and src.unit==q["unit"],
                  "source drift")
            layout = Layout(q["template_family"],size,plot,STEP,top,False,False,bg)
            draw(path,q["chart_type"],src,layout,q["values"],q["color"],font)
            with Image.open(path) as img:
                check(img.size==SIZE and img.mode=="RGB" and img.format=="PNG","image format")
                centers[key] = [scan([img.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],
                                     ImageColor.getrgb(q["color"]),ImageColor.getrgb(bg)) for x in XS]
        else:
            centers[key] = saved["centers"][key]
        check(centers[key]==[y_at(x,top) for x in q["values"]],"pixel centers")
        digest = sha(path) if font or images else prior[n]["image_sha256"]
        check(re.fullmatch("[a-f0-9]{64}",digest),"bad image sha")
        hashes.add(digest)
        for r in rows[n:n+3]:
            r["image_sha256"] = digest
    check(len(hashes)==32 and not hashes&old,"prior or duplicate image")
    content = lines(rows)
    meta.update(centers=centers,manifest=sha256(content).hexdigest())
    verify_training(read(root/"data/manifest.jsonl"),rows)
    archive(folder,{"manifest.jsonl":content,"audit.json":encode(meta)},not font)
    return rows,meta


def difference(items,left,right):
    """Hold out each whole scene or each two-scene family. Preserve ties."""
    ids = {r["id"] for r in items}
    check(len(ids)==len(items)>0,"missing or duplicate pairing")
    flags = [{r["id"]:r["answers"][arm][str(top)]["correct"] for r in items}
             for arm,top in (left,right)]
    raw = changes(*flags)
    net = raw["gained"]-raw["lost"]
    def leave_one_out(field):
        by = Counter()
        for r in items:
            uid = r["id"]
            by[r[field]] += int(flags[1][uid])-int(flags[0][uid])
        remaining = {str(k):net-v for k,v in sorted(by.items())}
        return dict(net=remaining,minimum=min(remaining.values()),maximum=max(remaining.values()),
                    flips=[k for k,v in remaining.items() if v*net<0],
                    ties=[k for k,v in remaining.items() if v==0],
                    stable_nonzero=all(v*net>0 for v in remaining.values()))
    return dict(**raw,before=sum(flags[0].values()),after=sum(flags[1].values()),net=net,
                omit_scene=leave_one_out("scene"),omit_family=leave_one_out("family"))


def summarize(paired_rows):
    check(len(paired_rows)==48,"expected 16 scenes")
    result = {}
    for position in ("all","tick","inside"):
        subset = [r for r in paired_rows if position=="all" or r["position"]==position]
        panel = result[position] = {}
        for role in ("diff","read","high","low"):
            part = [r for r in subset if r["role"]==role or role=="read" and r["role"]!="diff"]
            record = {m:difference(part,(m,240),(m,320)) for m in ARMS}
            for top in TOPS:
                record[f"parent_to_ruler_{top}"] = difference(part,("parent",top),("ruler",top))
            panel[role] = record
    return result


def verify_training(train,rows):
    check(train and not (cooccurrences(train)|historical_pairs(train))&cooccurrences(rows),
          "training pair exposure")
    check(not {q["image_sha256"] for q in train}&{q["image_sha256"] for q in rows},"training image")
    asked = {(q.get("read_label"),q["expected"]) for q in train if q.get("task")=="read"}
    check(not any(q["task"]=="read" and (q["read_label"],q["expected"]) in asked for q in rows),
          "training read overlap")


def score(root,replay=False):
    rows,meta = render(root)
    panel = root/"range"
    from train_ruler_v35 import development
    dev = development(root,True)
    adapters = dev["adapters"]
    train = root/"data/manifest.jsonl"
    parent = V33/"scores/regression.json"
    check(sha(REFERENCE)==REF_SHA and sha(parent)=="b2ac0dcb33eac673708222e94d6fe9a424c48af2c504765cb0ef28b181438d5a"
          and adapters["parent"]==load(parent)["adapter"] and adapters["ruler"]!=adapters["parent"],
          "parent or reference drift")
    check(encode(dev)==(root/"scores/dev.json").read_bytes(),"dev drift")
    path = panel/"data/manifest.jsonl"
    cases = read_cases(path)
    check(sha(path)==meta["manifest"] and list(cases.values())==rows,"range manifest drift")
    runs,outputs = {},{}
    for arm in ARMS:
        outputs[arm],layout,runs[arm] = read_run(panel/arm,cases,load(REFERENCE),adapters[arm],path)
        if arm=="parent":
            first = layout
        check(list(layout)==list(cases) and first==layout and
              all(layout[q["case_id"]]==layout[rows[i+3]["case_id"]] for i,q in enumerate(rows)
                  if i%6<3),"prompt or inference order drift")
    records = []
    for n in range(0,96,6):
        for j in range(3):
            a,b = rows[n+j],rows[n+j+3]
            item = {k:a[k] for k in ("scene","family","position","chart_type","color","role",
                                     "unit","question","expected","values")}
            item["id"] = a["pair_id"]+"-"+a["role"]
            item["cases"] = {str(q["top_tick"]):q["case_id"] for q in (a,b)}
            answers = item["answers"] = {}
            for m in ARMS:
                answers[m] = {}
                for t,k in item["cases"].items():
                    out = outputs[m][k]["formatted"]
                    valid = type(out["observed"]) is int and out["observed_unit"]==a["unit"] and out["unit_correct"] is True
                    correct = valid and out["observed"]==a["expected"]
                    check(correct==(out["status"]=="correct"),"answer drift")
                    answers[m][t] = dict(value=out["observed"],unit=out["observed_unit"],correct=correct,
                                         status=out["status"])
            records.append(item)
    result = dict(scope="Diagnostic only. Top 240 to 320 with fixed values, labels, prompts and colour. "
                  "Positions matched on gap and prompt, with different distractors. Zero counts as a tie.",
                  runs=runs,adapters={m:adapters[m] for m in ARMS},training=sha(train),
                  audit=sha(panel/"data/audit.json"),manifest=sha(path),script=sha(Path(__file__)),
                  dev=sha(root/"scores/dev.json"),reference=REF_SHA,groups=summarize(records))
    archive(root/"scores",{"range.json":encode(result),"range.jsonl":lines(records)},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    mode.add_argument("--verify-data",action="store_true")
    args = parser.parse_args()
    if args.font or args.verify_data:
        _,audit = render(args.root,args.font)
        print(audit["manifest"],audit["rows"])
    else:
        report = score(args.root,args.replay)
        for position,group in report["groups"].items():
            for role in ("read","diff"):
                print(position,role,{m:(group[role][m]["before"],group[role][m]["after"]) for m in ARMS})
