"""Paired v39 curriculum and diagnostic charts on unused train-source series."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re

import build_ticks_v38 as v38
import range_ruler_v35 as r
from build_ticks_v38 import (PLOT, SIZE, STEP, TOP, XS, archive, check, cooccurrences, encode,
                             historical_pairs, inverse, lines, load, original, read, scan,
                             sha, ticks)

SEED = 391223
RECENT = (
    "ticks-v38/data/repeat.jsonl", "ticks-v38/data/ticks.jsonl",
    "ticks-v38/diagnostic/data/combined.jsonl", "ticks-v38/movement/data/manifest.jsonl",
)
VISIBLE = "f7ffd5449e092892b11c5258ebb6faf8d7d7b053f30ee8641a484a7792f03b2b"
TARGETS = "b87bb92802e41f22d00baff5faa6e723e526ab6692242b0260e3f76175c64964"
PROTECTED = "fe522aa25acc204ac9ed723120b67a716b1ff6893bd91ed88d8afe6cf424dd15"
FONT = "d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f"
# Opposite signs in a line/bar pair. Target tick, interval floor, symmetric offset.
# Same absolute gaps, same number of higher targets, equal sums of signed gaps.
MATCHED = (
    ((160,200,3), (180,120,3)),
    ((160,100,7), (140,180,7)),
    ((140,200,4), (180,100,4)),
    ((180,80,2), (60,140,2)),
    ((160,60,6), (100,180,6)),
    ((20,140,3), (220,80,3)),
    ((80,200,4), (200,60,4)),
    ((220,60,8), (60,200,8)),
)


def inventory():
    paths = original.history()
    prior,_ = r.pools(paths,original.parent_pools(),read(r.paired.V30/"data/manifest.jsonl"))
    extras = [r.paired.V30/"transfer/data/combined.jsonl", r.paired.V31/"data/manifest.jsonl",
              *[r.paired.V32/k for k in r.paired.PREVIOUS], *[r.V33/k for k in r.paired.RECENT],
              *[r.V34/k for k in r.FILES], r.P/"results/2026-12-16/views-v16/partial/data/manifest.jsonl",
              *[r.V34.parent/k for k in v38.RECENT], *[r.V34.parent/k for k in RECENT]]
    prior.extend(q for f in extras for q in read(f))
    holdout = [q for f in paths if any(s in f.as_posix() for s in ("holdout","/dev/","/confirmation"))
               for q in read(f)]
    targets = historical_pairs(prior)
    protected = cooccurrences(holdout) | historical_pairs(holdout)
    visible = cooccurrences(prior) | targets
    for values,digest in ((visible,VISIBLE),(targets,TARGETS),(protected,PROTECTED)):
        check(sha256(encode(sorted(values))).hexdigest()==digest, "historical pair drift")
    images = {q["image_sha256"] for q in prior if "image_sha256" in q}
    series = {tuple(q["values"]) for q in prior if "values" in q}
    reads = {(q.get("read_label"),q["expected"]) for q in prior if q.get("task")=="read"}
    prompts = {q["question"] for f in paths if "fresh-v5" in f.parts for q in read(f)}
    check(prompts and all("values" in q for f in paths if "holdout" in f.parts or "dev" in f.parts
                          if any(k in f.parts for k in ("v3","fresh-v4","fresh-v5"))
                          if f.name=="manifest.jsonl" for q in read(f)), "held-out coverage")
    return visible,targets,protected,images,series,reads,prompts


def pair(x,y):
    return (x,y) if x>y else (y,x)


def moving(floor,d):
    return (floor+d, floor+10, floor+20-d)


def target_pairs(spec):
    t,f,d = spec
    return {pair(t,a) for a in moving(f,d)}


def select_train(rng, blocked):
    # Three target points must all be new. Prefer short distances where possible.
    available = []
    for t in range(20,221,20):
        for floor in range(20,201,20):
            offsets = [d for d in (2,3,4,6,7,8) if not target_pairs((t,floor,d)) & blocked]
            if offsets:
                available.append((t,floor,offsets))
    results = []
    for sign in (-1,1):
        pool = [a for a in available if (a[1]+10-a[0])*sign>0]
        rng.shuffle(pool)
        pool.sort(key=lambda a:abs(a[1]+10-a[0]))
        check(len(pool)>=20, "insufficient training triples")
        for n,(t,f,offsets) in enumerate(pool[:20]):
            results.append(("bar" if (n+(sign==1))%2 else "line", (t,f,rng.choice(offsets))))
    rng.shuffle(results)
    return results


def allocate(rng, kind, spec, blocked, taken_points, reads, names):
    t,f,d = spec
    targets = moving(f,d)
    check(not target_pairs(spec) & blocked, "exposed target")
    choices = [a for a in range(12,229) if a!=t and (a<targets[0] or a>targets[-1])
               and all(pair(a,v) not in blocked for v in (t,*targets))]
    rng.shuffle(choices)
    distractors = next((g for g in combinations(choices,3) if not original.all_pairs(g) & blocked),None)
    check(distractors is not None, "insufficient distractors "+str(spec))
    slots = [(src,i,j) for src,(k,unit,labels) in names.items() if k==kind for i in range(5)
             if (labels[i],t) not in reads for j in range(5)
             if i!=j and all((labels[j],a) not in reads for a in targets)]
    rng.shuffle(slots)
    for src,i,j in slots:
        values = list(distractors)
        rng.shuffle(values)
        for x in sorted([i,j]):
            values.insert(x,t if x==i else targets[0])
        positions = {(src,k,v) for k,v in enumerate(values)} | {(src,j,v) for v in targets}
        if not taken_points & positions:
            taken_points.update(positions)
            return src,i,j,values
    raise ValueError("no unused target slot "+str((kind,spec)))


def make_block(split,n,spec,slots):
    t,f,d = spec
    src,i,j,values = slots
    rows = []
    for level,val in enumerate(moving(f,d)):
        vs = list(values)
        vs[j] = val
        key = f"sequence-v39-{split}-{n:02d}-{level}"
        chart = original.chart(key,src,vs,STEP,original.COLORS[(n-1)%2],False,split)
        chart.update(scene=n,level=level,floor=f,offset=val-f,top_tick=TOP,bins=12,image_id=key,
                     pair_id=key,pair_kind="sequence")
        a,b = sorted((i,j),key=vs.__getitem__,reverse=True)
        diff,hi,lo = r.questions(chart,a,b)
        for role,idx in (("inside",j),("tick",i)):
            q = hi if a==idx else lo
            q.update(role=role,position=role,point=idx,case_id=key+"-"+role,
                     question=f"读图回答，{q['read_label']}有多少{q['unit']}？")
            rows.append(q)
        x,y = diff["operand_labels"]
        diff.update(position="mixed",question=f"读图计算，{x}比{y}多多少{diff['unit']}？")
        rows.append(diff)
    return rows


def generate(seed,visible,targets,protected,reads):
    rng = Random(seed)
    names = original.catalog()
    diag = [(kind,spec) for kind,pairs in zip(("bar","line"),zip(*MATCHED)) for spec in pairs]
    held_targets = set().union(*(target_pairs(s) for _,s in diag))
    train = select_train(rng,targets|protected|held_targets)
    reserved = set().union(*(target_pairs(s) for _,s in train+diag))
    check(len(reserved)==168,"target overlap")
    known,used = set(),set()
    data = {}
    for split,specs in (("diagnostic",diag),("train",train)):
        rows = []
        block = visible if split=="diagnostic" else protected|targets
        for n,(kind,spec) in enumerate(specs,1):
            forbidden = block | used | (reserved-target_pairs(spec))
            slots = allocate(rng,kind,spec,forbidden,known,reads,names)
            group = make_block(split,n,spec,slots)
            used.update(cooccurrences(group))
            rows.extend(group)
        data[split] = rows
    return data

def validate(rows, split, old):
    visible,targets,protected,_,series,reads,prompts = old
    n = 40 if split=="train" else 16
    check(len(rows)==len({q["case_id"] for q in rows})==9*n, "sequence coverage")
    check({q["source_group"] for q in rows}==set(original.catalog()), "wrong sources")
    check(not any(q["question"] in prompts or tuple(q["values"]) in series for q in rows), "exposed chart or prompt")
    check(not any((q["read_label"],q["expected"]) in reads for q in rows if q["task"]=="read"),"exposed target")
    for j in range(n):
        block = rows[j*9:j*9+9]
        a,b = block[:2]
        i = a["point"]
        spec = (b["expected"],a["floor"],a["offset"])
        check(a["offset"] in (2,3,4,6,7,8) and a["floor"]%20==b["expected"]%20==0,
              "invalid target spacing")
        slots = (a["source_group"],b["point"],i,a["values"])
        check(block==make_block(split,j+1,spec,slots), "changed sequence")
        check(len({sorted(q["values"]).index(q["values"][i]) for q in block})==1, "rank changed")
    for kind in ("bar","line"):
        gaps = [q for q in rows if q["chart_type"]==kind and q["task"]=="difference"]
        check(len(gaps)==3*n//2 and sum(q["operands"][0]%20==0 for q in gaps)==3*n//4,"direction imbalance")
    pairs,queried = cooccurrences(rows),historical_pairs(rows)
    check(len(queried)==3*n and len(pairs)==18*n and not pairs & (protected|targets), "pair collision")
    if split=="diagnostic":
        check(not pairs & visible, "previously exposed diagnostic pair")
        gaps = [Counter(q["expected"] for q in rows if q["task"]=="difference" and q["chart_type"]==k)
                for k in ("bar","line")]
        check(gaps[0]==gaps[1],"unmatched chart-type gaps")
    return dict(script=sha(Path(__file__)),seed=SEED,split=split,rows=len(rows),images=n*3,scenes=n,
                offsets=dict(sorted(Counter(str(q["offset"]) for q in rows[::3]).items())),
                groups=dict(sorted(Counter(q["source_group"] for q in rows[::9]).items())),
                prior_visible=len(visible),prior_targets=len(targets),prior_protected=len(protected),
                history_digests=dict(visible=VISIBLE,targets=TARGETS,protected=PROTECTED),
                distinct_pairs=len(pairs),distinct_targets=len(queried),visible_history=len(pairs&visible),
                target_history_as_visible=len(queried&visible),target_history_as_target=len(queried&targets),
                visible_history_as_target=len(pairs&targets),protected_overlap=len(pairs&protected),
                scope="Historical numeric pairs from explicit inputs. Training may reuse incidental pairs "
                      "outside protected splits only. Diagnostic excludes every prior visible pair.",
                font=FONT,pillow="13.0.0",canvas=SIZE,plot=PLOT,step=STEP,top_tick=TOP)


def render_split(rows,meta,folder,font,old):
    manifest = folder/"manifest.jsonl"
    if font:
        import PIL
        from PIL import Image, ImageColor
        from build_difference_v3 import GEOMETRY, SOURCES
        from build_release_data import Layout, get_font, render
        check(not folder.exists() and sha(font)==FONT and PIL.__version__==meta["pillow"],
              "environment or destination")
        sources = {s.group:s for group in SOURCES["train"].values() for s in group}
        size,plot,bg,palette = GEOMETRY["train"]
        check((size,plot,tuple(palette))==(SIZE,PLOT,original.COLORS), "render drift")
        face = get_font(font,17)
        boxes = []
        for value in range(0,TOP+1,STEP):
            a,b,c,d = face.getbbox(str(value),anchor="rm")
            x,y = PLOT[0]-12,v38.y_at(value,TOP)
            boxes.append([x+a,y+b,x+c,y+d])
        (folder/"images").mkdir(parents=True)
    else:
        saved = load(folder/"audit.json")
        prior = read(manifest)
        boxes = saved["ticks"]["boxes"]
    mapping = inverse()
    centers,hashes = {},set()
    meta["ticks"] = ticks(STEP,TOP,boxes)
    check(meta["ticks"]["clearance"]>0,"overlapping tick labels")
    for n in range(0,len(rows),3):
        q = rows[n]
        key,path = q["image_id"],folder/q["image_path"]
        if font:
            src = sources[q["source_group"]]
            check([src.labels[i] for i in rows[n+2]["indices"]]==rows[n+2]["operand_labels"]
                  and src.unit==q["unit"],"source labels")
            layout = Layout(q["template_family"],size,plot,STEP,TOP,False,False,bg)
            render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
            with Image.open(path) as img:
                check(img.size==SIZE and img.mode=="RGB" and img.format=="PNG","image format")
                centers[key] = [scan([img.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],
                                     ImageColor.getrgb(q["color"]),ImageColor.getrgb(bg)) for x in XS]
        else:
            centers[key] = saved["centers"][key]
        check([mapping.get(y) for y in centers[key]]==q["values"] and
              all(PLOT[1]+7 < y < PLOT[3]-7 for y in centers[key]),"ambiguous or clipped point")
        digest = sha(path) if font or path.exists() else prior[n]["image_sha256"]
        check(re.fullmatch("[0-9a-f]{64}",digest),"invalid image hash")
        hashes.add(digest)
        for item in rows[n:n+3]:
            item["image_sha256"] = digest
    check(len(hashes)==meta["images"] and not hashes & old,"image reuse")
    content = lines(rows)
    meta.update(centers=centers,manifest=sha256(content).hexdigest(),distinct_heights=len(mapping))
    archive(folder,{"manifest.jsonl":content,"audit.json":encode(meta)},not font)
    return hashes


def design():
    old = inventory()
    data = generate(SEED,*old[:3],old[5])
    meta = {split:validate(rows,split,old) for split,rows in data.items()}
    check(not cooccurrences(data["train"]) & cooccurrences(data["diagnostic"]), "cross-split pair")
    return data,meta,old[3]


def build(root,font=None):
    data,meta,old = design()
    for split,folder in (("train",root/"data"),("diagnostic",root/"diagnostic/data")):
        old.update(render_split(data[split],meta[split],folder,font,old))
    return data["train"],data["diagnostic"]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--font",type=Path)
    action.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    print([len(rows) for rows in build(args.root,args.font)])
