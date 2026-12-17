"""Matched half-tick contrasts on fresh comparisons. A single high value changes by one."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from random import Random

from build_shift_v31 import (P, archive, check, cooccurrences, encode, historical_pairs,
                             inventory as inventory31, lines, original, questions, read, sha)

V31 = P/"results/2026-12-17/shift-v31"
SEED = 321217
BINS = {10:20,20:12}
REGIMES = ("below","half","above")
SPLITS = ("train","diagnostic")


def inventory():
    _,base,blocked,visible,hashes = inventory31()
    path = V31/"data/manifest.jsonl"
    prior = read(path)
    audit = V31/"data/audit.json"
    check(sha(path)==original.load(audit)["manifest"] and len(prior)==288,"v31 changed")
    targets = historical_pairs(prior)
    blocked.update(targets)
    visible.update(cooccurrences(prior))
    hashes.update(q["image_sha256"] for q in prior)
    check(len(targets)==48 and len(blocked)==4782 and len(visible)==9769 and blocked<=visible,
          "history drift")
    meta = dict(prior=base,shift_manifest=sha(path),shift_audit=sha(audit),font=base["font"],
                history_targets=base["history"]["targets"]+len(targets),blocked=len(blocked),
                visible=len(visible),visible_sha256=sha256(encode(sorted(visible))).hexdigest())
    return visible,hashes,meta


def highs(step,low):
    return [low+step//2+n for n in (-1,0,1)]


def choices(step,bins,visible):
    top = step*bins
    # Keep at least seven pixels above a point. Reserve the tightest boundary for a bar.
    edge = next(n for n in range(1,top) if round(n*(272/top))>=7)
    return [low for low in range(edge,top-edge-step//2)
            if all((h,low) not in visible for h in highs(step,low)) and
            len({round(h*(272/top)) for h in highs(step,low)})==3]


def schedule(visible,rng):
    names = original.catalog()
    specs = []
    lows = set()
    for step,bins in BINS.items():
        pool = [v for v in choices(step,bins,visible) if v not in lows]
        check(len(pool)>=16,"insufficient unseen contrasts")
        # Spread the available low values evenly. Alternating splits pair neighbouring ranges.
        chosen = [pool[round(i*(len(pool)-1)/15)] for i in range(16)]
        lows.update(chosen)
        for k,split in enumerate(SPLITS):
            items = chosen[k::2]
            for n,low in enumerate(items):
                kind = ("line","bar")[n%2]
                groups = [g for g,v in names.items() if v[0]==kind]
                group = groups[(n//2+k+int(step==20))%3]
                colour = original.COLORS[(n//2+k)%2]
                specs.append((split,step,group,low,colour))
    rng.shuffle(specs)
    return specs


def background(rng,step,group,low,forbidden,prompts,points,ranks):
    anchors = [low]+highs(step,low)
    top = BINS[step]*step
    pool = [v for v in range(8,top-7) if (v<=low-3 or v>=max(anchors)+3)
            and all((max(v,x),min(v,x)) not in forbidden for x in anchors)]
    positions = [(i,k) for i,k in permutations(range(5),2) if (group,i,k) not in prompts
                 and (group,k,low) not in points and all((group,i,h) not in points for h in anchors[1:])]
    check(len(pool)>=3 and positions,"no background or fresh label pair")
    options = []
    for _ in range(10000):
        other = rng.sample(pool,3)
        if any(x-y<4 for x,y in original.all_pairs(other)) or original.all_pairs(other)&forbidden:
            continue
        i,k = rng.choice(positions)
        vals = other.copy()
        for pos,v in sorted(((i,anchors[1]),(k,low))):
            vals.insert(pos,v)
        if any((group,j,v) in points for j,v in enumerate(vals)):
            continue
        rank = 1+sum(x>low for x in other)
        options.append((rank,i,k,vals))
        if len(options)==24:
            break
    check(options,"no isolated chart")
    rank,i,k,values = min(options,key=lambda row:(ranks[row[0]],rng.random()))
    ranks[rank]+=1
    prompts.add((group,i,k))
    return i,k,values


def design():
    visible,old_images,meta = inventory()
    rng = Random(SEED)
    specs = schedule(visible,rng)
    targets = {(h,l) for _,s,_,l,_ in specs for h in highs(s,l)}
    check(len(targets)==96 and not targets&visible,"target contamination")
    used,prompts,points = set(),set(),set()
    panels = {name:[] for name in SPLITS}
    ranks = Counter()
    for split,step,group,low,colour in specs:
        rows = panels[split]
        scene = 1+len(rows)//3
        i,k,values = background(rng,step,group,low,visible|targets|used,prompts,points,ranks)
        local = set()
        for regime,high in zip(REGIMES,highs(step,low),strict=True):
            vals = values.copy()
            vals[i] = high
            pairs = original.all_pairs(vals)
            check(not pairs&(visible|used) and pairs&targets=={(high,low)},"pair drift")
            local.update(pairs)
            points.update((group,j,v) for j,v in enumerate(vals))
            key = f"half-v32-{split}-{scene:02d}-{regime}"
            row = original.chart(key,group,vals,step,colour,False,split)
            row.update(scene=scene,regime=regime,bins=BINS[step],top_tick=step*BINS[step],image_id=key,
                       high_tick=high%step==0,low_tick=low%step==0)
            rows.append(questions(row,i,k)[0])
        check(len(local)==18,"unexpected within-group overlap")
        used.update(local)
    validate(panels)
    meta.update(seed=SEED,script=sha(Path(__file__)),history_script=sha(P/"build_shift_v31.py"),
                unique_pairs=len(used),target_pairs=len(targets),prior_overlap=len(used&visible),
                capacities={f"{s}/{b}":len(choices(s,b,visible)) for s in (10,20)
                            for b in ((16,17,18,19,20) if s==10 else (10,11,12))})
    return panels,meta,old_images


def validate(panels):
    names = original.catalog()
    prompts,shown,points = set(),set(),set()
    for split in SPLITS:
        rows = panels[split]
        check(len(rows)==len({q["image_path"] for q in rows})==48,"panel size")
        cells = Counter((q["tick_step"],q["chart_type"],q["color"]) for q in rows[::3])
        check(cells=={(s,t,c):2 for s in BINS for t in ("bar","line") for c in original.COLORS},"balance")
        for n in range(16):
            trio = rows[3*n:3*n+3]
            ref = trio[0]
            step,group = ref["tick_step"],ref["source_group"]
            i,k = ref["indices"]
            low = ref["values"][k]
            check(ref["question"] not in prompts,"prompt reuse")
            prompts.add(ref["question"])
            local,labels,rank,pixels = set(),set(),set(),set()
            for q,regime,h in zip(trio,REGIMES,highs(step,low),strict=True):
                key = f"half-v32-{split}-{n+1:02d}-{regime}"
                vals = ref["values"].copy()
                vals[i] = h
                common = original.chart(key,group,vals,step,ref["color"],False,split)
                common.update(scene=n+1,regime=regime,bins=BINS[step],top_tick=step*BINS[step],
                              image_id=key,high_tick=h%step==0,low_tick=low%step==0)
                check({a:b for a,b in q.items() if a!="image_sha256"}==questions(common,i,k)[0],"triplet drift")
                check(q["operands"]==[h,low] and q["expected"]==h-low and q["chart_type"]==names[group][0]
                      and 0<min(vals)<max(vals)<q["top_tick"] and len(set(vals))==5,"bad operands")
                local.update(original.all_pairs(vals))
                labels.update((group,j,v) for j,v in enumerate(vals))
                rank.add(tuple(sorted(range(5),key=vals.__getitem__)))
                pixels.add(round(h*(272/q["top_tick"])))
            check(len(rank)==1 and len(pixels)==3 and len(local)==18 and not local&shown and not labels&points,
                  "rank, resolution or split isolation")
            shown.update(local)
            points.update(labels)


def build(root,font=None,images=False):
    panels,meta,old_images = design()
    folder = root/"data"
    if font:
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,render
        check(not folder.exists() and sha(font)==meta["font"],"folder or font mismatch")
        (folder/"images").mkdir(parents=True,exist_ok=False)
        sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        size,plot,bg,colours = GEOMETRY["train"]
    files,hashes = {},set()
    for split,name in zip(SPLITS,("manifest","probe"),strict=True):
        rows = panels[split]
        file = name+".jsonl"
        saved = rows if font else read(folder/file)
        for q,prior in zip(rows,saved,strict=True):
            path = folder/q["image_path"]
            if font:
                src = sources[q["source_group"]]
                check(q["color"] in colours and [src.labels[j] for j in q["indices"]]==q["operand_labels"]
                      and q["unit"]==src.unit,"source drift")
                layout = Layout(q["template_family"],size,plot,q["tick_step"],q["top_tick"],False,False,bg)
                render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
            digest = q["image_sha256"] = sha(path) if font or images else prior["image_sha256"]
            hashes.add(digest)
        files[file] = lines(rows)
        meta[name] = sha256(files[file]).hexdigest()
    check(len(hashes)==96 and not hashes&old_images and all(len(h)==64 for h in hashes),"image reuse")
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
    print(result["manifest"],result["probe"],result["capacities"])
