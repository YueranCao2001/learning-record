"""Labelled differences with counterbalanced answer length and decimal borrowing."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random

from build_half_v32 import (P, SPLITS, V31, archive, check, cooccurrences, encode, historical_pairs,
                            inventory as inventory32, lines, original, questions, read, sha)
from pixels_margin_v30 import PLOT, SIZE, XS, ticks, y_at

V32 = V31.parent/"half-v32"
PREVIOUS = {
    "data/manifest.jsonl":"5294e02bea1f53c2d1bc139f898dbb2ed019f3b2430fab4563ccb96956c4620f",
    "data/probe.jsonl":"29faff714a6445096a104b7f798ed13d5237c91ae4e84414cedd0ff38be938d6",
    "pixel/data/manifest.jsonl":"97e57da4f5e708a71b2f70ec6e07df99b8c1c0f5e2b96ae2b33bed88c0d2b205",
    "transfer/data/combined.jsonl":"9bdd44c036a1aa53be8107407bdaf9497d456939bd568ff007c642f603e7239c",
}
SEED = 331217
BINS = {10:18,20:12}
CELLS = tuple(product((1,2),(False,True)))


def inventory():
    visible,hashes,base = inventory32()
    check(all(sha(V32/path)==pin for path,pin in PREVIOUS.items()),"v32 manifest drift")
    prior = [row for path in PREVIOUS for row in read(V32/path)]
    visible.update(cooccurrences(prior)|historical_pairs(prior))
    hashes.update(q["image_sha256"] for q in prior)
    check(len(visible)==10450,"history drift")
    return visible,hashes,dict(prior=base,half=PREVIOUS,font=base["font"],visible=len(visible),
                               visible_sha256=sha256(encode(sorted(visible))).hexdigest())


def borrow_columns(high,low):
    """Columns borrowing from the next higher place, including chains through zero."""
    check(type(high) is type(low) is int and high>low>=0,"expected high > low >= 0")
    columns = []
    place,carry = 1,0
    while place<=high:
        carry = int((high//place)%10-carry<(low//place)%10)
        if carry:
            columns.append(place)
        place *= 10
    return columns


def pair(a,b):
    return max(a,b),min(a,b)


def schedule(visible,rng):
    # Each distinct question receives four distinct answers. Within each chart type,
    # split and scale, cyclically reassign gaps so borrowing cannot predict the answer.
    catalog = original.catalog()
    prompts = {g:rng.sample(list(permutations(range(5),2)),6) for g in catalog}
    points,targets = set(),set()
    specs,capacities = {},{}
    counts = Counter()
    for step,bins in BINS.items():
        pool = defaultdict(list)
        for h in range(9,step*bins-7):
            for low in range(max(8,h-99),h):
                if (h,low) not in visible:
                    pool[h-low,bool(borrow_columns(h,low))].append((h,low))
        for digits,b in CELLS:
            capacities[f"{step}/{digits}/{int(b)}"] = sum(len(v) for (d,x),v in pool.items()
                                                          if x==b and len(str(d))==digits)
        for kind,split in product(("bar","line"),SPLITS):
            groups = [g for g in catalog if catalog[g][0]==kind]*(2 if split=="train" else 1)
            prompts_here = []
            for n,g in enumerate(groups):
                color = original.COLORS[(n+int(step==20)+int(kind=="line"))%2]
                i,k = prompts[g].pop()
                prompts_here.append((g,i,k,color))
            for digits in (1,2):
                used = set()
                for n in range(len(groups)):
                    rows = [prompts_here[(n+b)%len(groups)] for b in (0,1)]
                    def eligible(gap,b):
                        g,i,k,_ = rows[b]
                        return [(h,l) for h,l in pool[gap,b] if (h,l) not in targets
                                and (g,i,h) not in points and (g,k,l) not in points]
                    candidates = [d for d in (range(1,10) if digits==1 else range(10,100))
                                  if d not in used and eligible(d,0) and eligible(d,1)]
                    check(candidates,"no paired gap")
                    gap = min(candidates,key=lambda d:(counts[d],counts[digits,d//10],rng.random()))
                    used.add(gap)
                    counts[gap]+=1
                    counts[digits,gap//10]+=1
                    for b,(g,i,k,color) in enumerate(rows):
                        options = eligible(gap,b)
                        # Keep some propagation across the hundreds boundary in both splits.
                        crossing = [p for p in options if len(borrow_columns(*p))==2]
                        h,l = rng.choice(crossing if crossing and n==0 else options)
                        points.update(((g,i,h),(g,k,l)))
                        targets.add((h,l))
                        specs[split,g,i,k,color,step,digits,bool(b)] = (h,l)
    check(len(targets)==len(specs)==144 and not targets&visible,"target overlap")
    return specs,targets,points,capacities


def background(rng,spec,endpoints,blocked,points):
    _,group,i,k,_,step,_,_ = spec
    pool = [v for v in range(8,BINS[step]*step-7)
            if all(abs(v-x)>=4 and pair(v,x) not in blocked for x in endpoints)]
    check(len(pool)>=3,"too few backgrounds")
    for _ in range(3000):
        values = rng.sample(pool,3)
        if any(a-b<4 or (a,b) in blocked for a,b in original.all_pairs(values)):
            continue
        for j,v in sorted(zip((i,k),endpoints)):
            values.insert(j,v)
        if not any((group,j,v) in points for j,v in enumerate(values) if j not in (i,k)):
            return values
    raise ValueError("no clean background")


def question(split,scene,g,i,k,color,step,values):
    h,l = values[i],values[k]
    columns = borrow_columns(h,l)
    digits = len(str(h-l))
    key = f"borrow-v33-{split}-{scene:02d}-{digits}d-{int(bool(columns))}b"
    row = original.chart(key,g,values,step,color,True,split)
    row.update(scene=scene,image_id=key,bins=BINS[step],top_tick=BINS[step]*step,
               borrow=bool(columns),borrow_columns=columns,digits=digits)
    return questions(row,i,k)[0]


def validate(panels,visible):
    used,points,prompts = set(),set(),set()
    stats = {}
    for split,n in zip(SPLITS,(24,12),strict=True):
        rows = panels[split]
        check(len(rows)==n*4 and len({r["case_id"] for r in rows})==n*4,"size or id")
        balance = Counter((q["tick_step"],q["chart_type"],q["digits"],q["borrow"]) for q in rows)
        check(balance=={(s,t,d,b):n//4 for s,t in product(BINS,("bar","line")) for d,b in CELLS},
              "unbalanced cells")
        for scene in range(1,n+1):
            quartet = rows[(scene-1)*4:scene*4]
            ref = quartet[0]
            g,step = ref["source_group"],ref["tick_step"]
            i,k = ref["indices"]
            check(ref["question"] not in prompts and len({q["expected"] for q in quartet})==4,
                  "repeated prompt or answer")
            prompts.add(ref["question"])
            for q,(d,b) in zip(quartet,CELLS,strict=True):
                v = q["values"]
                check(len(set(v))==len(v)==5 and 8<=min(v)<max(v)<=step*BINS[step]-8,"chart bounds")
                check(q["borrow"] is b and type(q["digits"]) is int and q["digits"]==d
                      and {a:x for a,x in q.items() if a!="image_sha256"}
                      ==question(split,scene,g,i,k,ref["color"],step,v),"metadata drift")
                pairs = original.all_pairs(v)
                labels = {(g,j,x) for j,x in enumerate(v)}
                check(not (pairs&visible or pairs&used or labels&points),"visible pair or point reused")
                used.update(pairs)
                points.update(labels)
        answers = [Counter((q["chart_type"],q["tick_step"],q["expected"]) for q in rows
                           if q["borrow"] is b) for b in (False,True)]
        check(answers[0]==answers[1],"answer mismatch")
        stats[split] = dict(questions=n,rows=len(rows),per_cell=n//4,
                            answers=sorted({q["expected"] for q in rows}),
                            columns=dict(Counter(str(q["borrow_columns"]) for q in rows)))
    return stats,len(used)


def design():
    visible,hashes,meta = inventory()
    rng = Random(SEED)
    specs,targets,points,capacities = schedule(visible,rng)
    blocked = visible|targets
    charts = {}
    for spec,p in specs.items():
        v = background(rng,spec,p,blocked,points)
        blocked.update(original.all_pairs(v))
        points.update((spec[1],j,x) for j,x in enumerate(v))
        charts[spec] = v
    panels = {s:[] for s in SPLITS}
    keys = list(dict.fromkeys(key[:6] for key in specs))
    rng.shuffle(keys)
    for split,g,i,k,color,step in keys:
        rows = panels[split]
        scene = 1+len(rows)//4
        for d,b in CELLS:
            v = charts[split,g,i,k,color,step,d,b]
            rows.append(question(split,scene,g,i,k,color,step,v))
    stats,count = validate(panels,visible)
    meta.update(seed=SEED,script=sha(Path(__file__)),history_script=sha(P/"build_half_v32.py"),
                unique_pairs=count,target_pairs=len(targets),prior_overlap=0,panels=stats,
                capacities=capacities)
    return panels,meta,hashes


def measure(path,q,face):
    """Check digit ink inside the PNG and the clearance of tick and value labels."""
    from PIL import Image, ImageColor, ImageDraw
    from build_release_data import TEXT
    step,limit = q["tick_step"],q["top_tick"]
    with Image.open(path) as image:
        check(image.size==SIZE and image.mode=="RGB" and image.format=="PNG","image geometry")
        mask = Image.new("L",SIZE)
        draw = ImageDraw.Draw(mask)
        ink = ImageColor.getrgb(TEXT)
        def label(x,y,v,anchor,stroke=0):
            opts = dict(font=face,anchor=anchor)
            box = draw.textbbox((x,y),str(v),stroke_width=stroke,**opts)
            draw.text((x,y),str(v),fill=255,**opts)
            core = mask.crop(box).point(lambda p:255 if p==255 else 0)
            check(core.getbbox() is not None,"missing label")
            check(all(image.getpixel((box[0]+a,box[1]+b))==ink
                      for a in range(core.width) for b in range(core.height) if core.getpixel((a,b))),
                  "invisible label")
            return list(box)
        boxes = [label(PLOT[0]-12,y_at(t,limit),t,"rm") for t in range(0,limit+1,step)]
        edge = PLOT[0]
        for x,v in zip(XS,q["values"],strict=True):
            y = y_at(v,limit)
            a,b,c,d = label(x,y-15,v,"mm",2)
            check(edge<a<x<c<=PLOT[2] and 100<b<d<y,"clipped or overlapping label")
            edge = c
    return ticks(step,limit,boxes)


def build(root,font=None,images=False):
    panels,meta,old_images = design()
    folder = root/"data"
    if font:
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,get_font,render
        check(not folder.exists() and sha(font)==meta["font"],"folder or font mismatch")
        (folder/"images").mkdir(parents=True,exist_ok=False)
        sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        size,plot,bg,colours = GEOMETRY["train"]
        check((size,plot)==(SIZE,PLOT),"geometry drift")
        face = get_font(font,17)
    else:
        saved_ticks = original.load(folder/"audit.json")["ticks"]
    files,hashes,metrics = {},set(),{}
    for split,name in zip(SPLITS,("manifest","probe"),strict=True):
        rows = panels[split]
        file = name+".jsonl"
        saved = rows if font else read(folder/file)
        for q,prior in zip(rows,saved,strict=True):
            path = folder/q["image_path"]
            step = q["tick_step"]
            key = str(step)
            if font:
                src = sources[q["source_group"]]
                check(q["color"] in colours and [src.labels[j] for j in q["indices"]]==q["operand_labels"]
                      and q["unit"]==src.unit,"source drift")
                layout = Layout(q["template_family"],size,plot,step,q["top_tick"],True,False,bg)
                render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
                metric = measure(path,q,face)
            else:
                metric = ticks(step,q["top_tick"],saved_ticks[key]["boxes"])
            check(metric["clearance"]>0 and metrics.setdefault(key,metric)==metric,"tick drift")
            digest = q["image_sha256"] = sha(path) if font or images else prior["image_sha256"]
            hashes.add(digest)
        files[file] = lines(rows)
        meta[name] = sha256(files[file]).hexdigest()
    check(len(hashes)==144 and not hashes&old_images and all(len(h)==64 for h in hashes),"image reuse")
    meta.update(ticks=metrics,checked_value_labels=720)
    files["audit.json"] = encode(meta)
    archive(folder,files,not font)
    return panels["train"],panels["diagnostic"],meta


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    _,_,result = build(args.root,args.font)
    print(result["manifest"],result["probe"],result["panels"])
