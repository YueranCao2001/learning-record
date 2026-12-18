"""Unlabelled chart pairs with identical geometry and three questions per view."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random
import re

from build_borrow_v33 import (P, SPLITS, V31, V32, PREVIOUS, archive, check, cooccurrences, encode,
                              historical_pairs, inventory as inventory33, lines, original, questions, read, sha)
from build_shift_v31 import V30
from pixels_margin_v30 import PLOT, SIZE, XS, scan, ticks, y_at
from transfer_margin_v30 import pools

V33 = V32.parent/"borrow-v33"
RECENT = {
    "data/manifest.jsonl":"08c85117da28fd1a70621b024b0fbec591f58ab2aa5d0bbacdfbae7f6a3c149c",
    "data/probe.jsonl":"aa32c1c985beffc2dcac617069ca289e3a42c1bd75bff9b7967e77d742bd5f25",
    "transfer/data/combined.jsonl":"c65845b60df5c565ecb6c2024c5cde6bf8084fc1a846158576033ca0b37aae23",
    "transfer/data/requests.jsonl":"4cfe5b0ddd1ef125b4b722d2571f43e78dc15269f41f7a7d1a0a78b8128e8967",
    "legacy/data/requests.jsonl":"cc01eb94087827be53db80416cb7b1e502e4d36325ef5996cd955e0f7b4deb31",
}
SEED = 341221
BINS = {10:18,20:12}
KINDS = ("bar","line")
REGIMES = ("half","tick","short","multi")
VIEWS = ("a","b")


def inventory():
    visible,hashes,base = inventory33()
    check(all(sha(V33/f)==h for f,h in RECENT.items()),"v33 drift")
    records = [q for f in RECENT for q in read(V33/f)]
    visible.update(cooccurrences(records)|historical_pairs(records))
    hashes.update(q["image_sha256"] for q in records)
    check(len(visible)==11987,"historical pair drift")
    return visible,hashes,dict(prior=base,borrow=RECENT,font=base["font"],visible=len(visible),
                               visible_sha256=sha256(encode(sorted(visible))).hexdigest())


def exposure(visible):
    paths = original.history()
    prior,_ = pools(paths,original.parent_pools(),read(V30/"data/manifest.jsonl"))
    extra = [V30/"transfer/data/combined.jsonl",V31/"data/manifest.jsonl",
             *[V32/k for k in PREVIOUS],*[V33/k for k in RECENT]]
    prior.extend(q for f in extra for q in read(f))
    check((cooccurrences(prior)|historical_pairs(prior))==visible,"historical coverage")
    points = {(q.get("source_group"),j,v) for q in prior for j,v in enumerate(q.get("values",[]))}
    names = original.catalog()
    for q in prior:
        g = q.get("source_group")
        if q.get("task")=="read" and g in names and q.get("read_label") in names[g][2]:
            points.add((g,names[g][2].index(q["read_label"]),q["expected"]))
    v5 = [q for f in paths if any(part.endswith("-v5") for part in f.parts) for q in read(f)]
    check(len(v5)==320 and cooccurrences(v5)<=visible,"missing v5 exclusion")
    return points,{q["question"] for q in v5}


def regime(h,l,s):
    gap = h-l
    if gap<=0:
        return None
    if gap==s//2:
        return "half"
    if gap<s//2:
        return "short"
    if h%s==l%s==0:
        return "tick"
    if s<gap<5*s and h%s and l%s:
        return "multi"
    return None


def allocate(visible,prior,rng):
    names = original.catalog()
    used,prompts,points = set(),set(),set()
    capacities,plans = {},[]
    gaps,slots = Counter(),Counter()
    for s,bins in BINS.items():
        eligible = range(8,s*bins-7)
        neighbours = {v:{w for w in eligible if abs(v-w)>=3 and (max(v,w),min(v,w)) not in visible}
                      for v in eligible}
        pool = sorted(original.all_pairs(eligible)-visible)
        for index,band in enumerate(REGIMES):
            candidates = [(h,l) for h,l in pool if regime(h,l,s)==band]
            capacities[f"{s}/{band}"] = len(candidates)
            for n,kind in enumerate(KINDS):
                groups = [g for g in names if names[g][0]==kind]
                for j in range(3):
                    split = SPLITS[int(j==2)]
                    group = groups[(index+n+j+int(s==20))%3]
                    keys = [(i,k) for i,k in permutations(range(5),2) if (group,i,k) not in prompts]
                    options = []
                    for h,l in candidates:
                        if (h,l) in used or len(neighbours[h]&neighbours[l])<12:
                            continue
                        for i,k in keys:
                            a,b = (group,i,h),(group,k,l)
                            if a in prior or b in prior or a in points or b in points:
                                continue
                            # Spread short and wide cases over the plot as far as history allows.
                            offset = (n+j+index+int(s==20))%3
                            zone = int(h>8*s)+int(l>8*s)
                            score = (abs(zone-offset),gaps[s,band,h-l],slots[group,i]+slots[group,k],rng.random())
                            options.append((score,h,l,i,k))
                    check(options,f"insufficient {s} {band} {group}")
                    _,h,l,i,k = min(options)
                    used.add((h,l))
                    points.update(((group,i,h),(group,k,l)))
                    prompts.add((group,i,k))
                    gaps[s,band,h-l]+=1
                    slots[group,i]+=1
                    slots[group,k]+=1
                    plans.append((split,group,s,band,h,l,i,k))
    check(len(used)==48 and len(points)==96 and not used&visible,"target leak")
    return plans,used,points,capacities


def make_charts(visible,prior,rng):
    plans,targets,endpoints,capacity = allocate(visible,prior,rng)
    reserved = set(endpoints)
    used,ranks,charts = set(),Counter(),[]
    for split,g,s,band,h,l,i,k in plans:
        top = s*BINS[s]
        edges = {(g,j,v) for j in range(5) for v in (*range(4,8),*range(top-7,top-3))}
        values = original.context(rng,g,top,h,l,i,k,visible|used|targets,reserved|edges,ranks)
        reserved.update((g,j,v) for j,v in enumerate(values))
        used.update(original.all_pairs(values))
        charts.append((split,g,s,band,values,i,k))
    rng.shuffle(charts)
    return charts,capacity


def panel(split,scene,g,s,band,values,i,k):
    base = f"paired-v34-{split}-{scene:02d}"
    rows = []
    for view,color in zip(VIEWS,original.COLORS,strict=True):
        key = f"{base}-{view}"
        chart = original.chart(key,g,values.copy(),s,color,False,split)
        chart.update(scene=scene,image_id=key,pair_id=base,pair_kind="palette_change",
                     view=view,regime=band,bins=BINS[s],top_tick=s*BINS[s])
        diff,high,low = questions(chart,i,k)
        rows.extend((diff,dict(high,point=i),dict(low,point=k)))
    return rows


def validate(panels,visible,prior,v5):
    used,points,prompts = set(),set(),set()
    stats = {}
    for split,n in zip(SPLITS,(32,16),strict=True):
        rows = panels[split]
        check(len(rows)==len({q["case_id"] for q in rows})==6*n and
              len({q["image_id"] for q in rows})==2*n and
              all(q["question"] not in v5 for q in rows),"count or v5 prompt overlap")
        scenes = rows[::6]
        balance = Counter((q["tick_step"],q["chart_type"],q["regime"]) for q in scenes)
        check(balance=={k:n//16 for k in product(BINS,KINDS,REGIMES)},"cell imbalance")
        old,upper,diagonal = 0,Counter(),Counter()
        for scene,q in enumerate(scenes,1):
            s,vs,g = q["tick_step"],q["values"],q["source_group"]
            i,k = q["indices"]
            h,l = vs[i],vs[k]
            check(len(vs)==len(set(vs))==5 and 8<=min(vs)<max(vs)<=s*BINS[s]-8
                  and regime(h,l,s)==q["regime"] and q["question"] not in prompts,"chart drift")
            pairs = original.all_pairs(vs)
            labels = {(g,j,v) for j,v in enumerate(vs)}
            check(not (pairs&visible or pairs&used or labels&points or {(g,i,h),(g,k,l)}&prior),
                  "pair, endpoint or split overlap")
            expected = panel(split,scene,g,s,q["regime"],vs,i,k)
            for row,ref in zip(rows[6*scene-6:6*scene],expected,strict=True):
                check({a:b for a,b in row.items() if a!="image_sha256"}==ref,"question or palette drift")
            used.update(pairs)
            points.update(labels)
            prompts.add(q["question"])
            old+=len(labels&prior)
            upper[str(int(h>8*s)+int(l>8*s))]+=1
            diagonal[str((s,h-l))]+=1
        stats[split] = dict(scenes=n,rows=len(rows),images=2*n,per_cell=n//16,
                            old_distractor_points=old,above_eight=dict(upper),step_and_gap=dict(diagonal))
    check(len(used)==480 and len(points)==240,"pair accounting")
    return stats


def design():
    visible,old_images,meta = inventory()
    prior,v5 = exposure(visible)
    charts,capacity = make_charts(visible,prior,Random(SEED))
    panels = {s:[] for s in SPLITS}
    for split,*args in charts:
        rows = panels[split]
        rows.extend(panel(split,1+len(rows)//6,*args))
    stats = validate(panels,visible,prior,v5)
    meta.update(script=sha(Path(__file__)),history_script=sha(P/"build_borrow_v33.py"),
                seed=SEED,panels=stats,capacities=capacity,unique_pairs=480,target_pairs=48,
                prior_overlap=0,prior_points=len(prior),old_target_points=0,v5_questions=len(v5),
                point_sha256=sha256(encode(sorted(prior,key=str))).hexdigest())
    return panels,meta,old_images


def measure(paths,q,bg):
    """Verify all five centres and exact RGB substitution inside the original plot."""
    from PIL import Image,ImageChops,ImageColor
    first,second = original.COLORS
    with Image.open(paths[0]) as a, Image.open(paths[1]) as b:
        check(all(im.size==SIZE and im.mode=="RGB" and im.format=="PNG" for im in (a,b)),"bad image")
        colour = ImageColor.getrgb(first)
        channels = ImageChops.difference(a,Image.new("RGB",SIZE,first)).split()
        mask = ImageChops.lighter(ImageChops.lighter(*channels[:2]),channels[2]).point(lambda x:0 if x else 255)
        check(mask.getbbox() is not None,"missing marks")
        x1,y1,x2,y2 = mask.getbbox()
        check(PLOT[0]<=x1<x2<=PLOT[2] and PLOT[1]<=y1<y2<=PLOT[3],"colour outside plot")
        changed = Image.composite(Image.new("RGB",SIZE,second),a,mask)
        check(ImageChops.difference(changed,b).getbbox() is None,"non-colour change")
        centers = [scan([a.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],colour,
                        ImageColor.getrgb(bg)) for x in XS]
        check(centers==[y_at(v,q["top_tick"]) for v in q["values"]],"pixel centres")
        return mask.histogram()[255]


def scale(s,face,saved):
    top = s*BINS[s]
    if face is None:
        return ticks(s,top,saved["ticks"][str(s)]["boxes"])
    boxes = []
    for t in range(0,top+1,s):
        a,b,c,d = face.getbbox(str(t),anchor="rm")
        x,y = PLOT[0]-12,y_at(t,top)
        boxes.append([x+a,y+b,x+c,y+d])
    return ticks(s,top,boxes)


def build(root,font=None,images=False):
    panels,meta,old_images = design()
    folder = root/"data"
    files,hashes,counts = {},set(),{}
    face,saved = None,None
    if font:
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,get_font,render
        check(not folder.exists() and sha(font)==meta["font"],"folder or font mismatch")
        sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        size,plot,bg,colours = GEOMETRY["train"]
        check((size,plot)==(SIZE,PLOT) and tuple(colours)==original.COLORS,"geometry drift")
        face = get_font(font,17)
    else:
        saved = original.load(folder/"audit.json")
    meta["ticks"] = {str(s):scale(s,face,saved) for s in BINS}
    check(all(r["clearance"]>0 for r in meta["ticks"].values()),"tick overlap")
    if font:
        (folder/"images").mkdir(parents=True,exist_ok=False)
    for split,name in zip(SPLITS,("manifest","probe"),strict=True):
        rows = panels[split]
        file = name+".jsonl"
        prior = rows if font else read(folder/file)
        for n in range(0,len(rows),6):
            paths = []
            for j in (n,n+3):
                q = rows[j]
                path = folder/q["image_path"]
                paths.append(path)
                if font:
                    src = sources[q["source_group"]]
                    check([src.labels[t] for t in q["indices"]]==q["operand_labels"]
                          and q["unit"]==src.unit,"source drift")
                    layout = Layout(q["template_family"],size,plot,q["tick_step"],q["top_tick"],False,False,bg)
                    render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
                digest = sha(path) if font or images else prior[j]["image_sha256"]
                check(re.fullmatch("[0-9a-f]{64}",digest),"image hash")
                hashes.add(digest)
                for r in rows[j:j+3]:
                    r["image_sha256"] = digest
            key = rows[n]["pair_id"]
            counts[key] = measure(paths,rows[n],bg) if font else saved["recoloured_pixels"][key]
            check(type(counts[key]) is int and 0<counts[key]<SIZE[0]*SIZE[1],"bad colour count")
        files[file] = lines(rows)
        meta[name] = sha256(files[file]).hexdigest()
    check(len(hashes)==96 and not hashes&old_images,"image reuse")
    meta["recoloured_pixels"] = counts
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
