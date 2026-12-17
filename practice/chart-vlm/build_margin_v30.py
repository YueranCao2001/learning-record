"""Build matched contrasts varying the higher operand only, after historical exclusion."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
from random import Random

import build_palette_v28 as old
from build_point_v18 import ask
from transfer_teacher_v29 import (P, V28, PILOT, RESERVED, ALTERNATE, check, cooccurrences,
                                  encode, historical_pairs, lines, load, pools, read, sha)
from transfer_layout_v19 import archive

V29 = P/"results/2026-12-17/teacher-v29"
DESIGN = P/"margin-design-v30.json"
PIN = "6c2d95b1c05e7e61755bd526cad62005b57c2260fe9a77013b7505de770b9681"
REGIMES = ("sub","one","multi")
SEED = 301217


def inventory():
    check(sha(DESIGN)==PIN,"design drift")
    plan = load(DESIGN)
    for file,signature in plan["prior"].items():
        check(sha(V29/file)==signature,"changed prior: "+file)
    check(load(V29/"scores/regression.json")["may_open_fresh"] is False,"wrong phase")
    paths,parents = old.history(),old.parent_pools()
    prior,protected = pools(paths,parents)
    extra = [V29/"data/manifest.jsonl",V29/"transfer/data/combined.jsonl"]
    prior.extend(q for path in extra for q in read(path))
    target = historical_pairs(prior)
    blocked = target|cooccurrences(protected)
    visible = target|cooccurrences(prior)
    check((len(target),len(blocked),len(visible))==(1899,4398,9123),"exclusion drift")
    all_files = paths+[V28/f for f in (PILOT,*RESERVED,ALTERNATE)]+extra
    meta = dict(historical_targets=len(target),blocked=len(blocked),visible=len(visible),
                history={f.relative_to(P).as_posix():sha(f) for f in all_files},
                ancestors={f.relative_to(P).as_posix():sha(f) for f in parents})
    return prior,blocked,visible,meta


def choices(step,bins,excluded):
    edge = max(5,(step*bins*8+271)//272)
    cap = step*bins-edge
    out = {}
    for low in range(edge,cap-step+1):
        def allowed(a,b):
            return [n for n in range(a,b) if low+n<=cap and (low+n,low) not in excluded]
        if (low+step,low) in excluded:
            continue
        small,large = allowed(2,step),allowed(step+2,3*step+1)
        if small and large:
            out[low] = (small,large)
    return out


def capacity(blocked,visible):
    result = {}
    for step in (10,20):
        for bins in (10,12,15,18,19):
            stats = {}
            for label,pool in (("allowed",blocked),("never_together",visible)):
                valid = choices(step,bins,pool)
                stats[label] = dict(total=len(valid),on_tick=[l for l in valid if l%step==0])
            result[f"{step}/{bins}"] = stats
    return result


def allocate(blocked,visible,rng):
    specs,used,gaps = [],set(),Counter()
    for step in (10,20):
        for bins in (12,19):
            candidates = choices(step,bins,blocked)
            used_low = set()
            for j in range(4):
                tick = bins==19 and j<2
                options = []
                for low,(small,large) in candidates.items():
                    if (low%step==0)!=tick or low in used_low or (low+step,low) in used:
                        continue
                    def key(g):
                        return (gaps[step,g],int((low+g,low) in visible),rng.random())
                    parts = [[g for g in values if (low+g,low) not in used] for values in (small,large)]
                    if not all(parts):
                        continue
                    short,long = [min(values,key=key) for values in parts]
                    deltas = (short,step,long)
                    cost = (sum((low+g,low) in visible for g in deltas),
                            gaps[step,short],gaps[step,long],rng.random())
                    options.append((cost,low,deltas))
                check(options,"no triplet in stratum")
                _,low,deltas = min(options)
                used_low.add(low)
                used.update((low+g,low) for g in deltas)
                gaps.update((step,g) for g in deltas)
                specs.append((step,bins,low,deltas))
    check(len(used)==48 and not used&blocked,"duplicate or excluded target")
    return specs,used


def background(step,bins,low,deltas,exclude,rng):
    top = step*bins
    edge = max(5,(top*8+271)//272)
    anchors = [low]+[low+g for g in deltas]
    choices = [z for z in range(edge,top-edge+1) if (z<=low-3 or z>=max(anchors)+3)
               and all((max(z,x),min(z,x)) not in exclude for x in anchors)]
    check(len(choices)>=3,"no room for background")
    for _ in range(4000):
        picked = rng.sample(choices,3)
        pairs = old.all_pairs(picked)
        if not pairs&exclude and min(a-b for a,b in pairs)>=3:
            return picked
    raise ValueError("no disjoint background")


def design():
    prior,blocked,visible,meta = inventory()
    rng = Random(SEED)
    meta["capacity"] = capacity(blocked,visible)
    specs,targets = allocate(blocked,visible,rng)
    sources = old.catalog()
    bars,curves = [[g for g,v in sources.items() if v[0]==style] for style in ("bar","line")]
    prompts,seen,used,rows = set(),{tuple(sorted(q["values"])) for q in prior if "values" in q},set(),[]
    for index,(step,bins,low,deltas) in enumerate(specs):
        scene = index+1
        group = (bars if index%2==0 else curves)[index//2%3]
        color = old.COLORS[(index//2+index%2)%2]
        i,k = rng.choice([(i,k) for i,k in permutations(range(5),2) if (group,i,k) not in prompts])
        prompts.add((group,i,k))
        others = background(step,bins,low,deltas,blocked|used|targets,rng)
        local,ranks = set(),set()
        for regime,gap in zip(REGIMES,deltas,strict=True):
            high = low+gap
            values = others.copy()
            for pos,val in sorted(((i,high),(k,low))):
                values.insert(pos,val)
            pairs = old.all_pairs(values)
            rank = sorted(values,reverse=True)
            ranks.add((rank.index(high),rank.index(low)))
            check(len(pairs)==10 and tuple(sorted(values)) not in seen and
                  not pairs&(used|blocked) and pairs&targets=={(high,low)},"chart overlap")
            local.update(pairs)
            key = f"margin-v30-{scene:02d}-{regime}"
            row = old.chart(key,group,values,step,color,False)
            row.update(scene=scene,regime=regime,top_tick=step*bins,role="diff",bins=bins,
                       high_tick=high%step==0,low_tick=low%step==0,
                       prior_incidental=(high,low) in visible)
            rows.append(ask(row,key,i,k))
        check(len(local)==18 and len(ranks)==1,"rank or triplet drift")
        used.update(local)
    check(len(rows)==len({(q["question"],q["expected"]) for q in rows})==48,"duplicate task")
    check(len({q["question"] for q in rows})==16 and len(used)==288,"coverage drift")
    meta.update(design=PIN,script=sha(Path(__file__)),font=load(old.PANEL/"audit.json")["font"],seed=SEED,
                unique_visible=len(used),old_incidental_targets=sum(q["prior_incidental"] for q in rows),
                old_incidental_all=len(visible&used),target_overlap=len(targets&blocked))
    return rows,meta,{q.get("image_sha256") for q in prior}


def build(root,font=None,images=False):
    rows,meta,old_hashes = design()
    folder = root/"data"
    if font:
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,render
        check(not folder.exists() and sha(font)==meta["font"],"folder or font mismatch")
        (folder/"images").mkdir(parents=True)
        sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        size,plot,bg,colors = GEOMETRY["train"]
        for q in rows:
            step = q["tick_step"]
            src = sources[q["source_group"]]
            check(q["color"] in colors and [src.labels[i] for i in q["indices"]]==q["operand_labels"]
                  and src.unit==q["unit"],"wrong labels")
            layout = Layout(q["template_family"],size,plot,step,q["top_tick"],False,step==20,bg)
            render(folder/q["image_path"],q["chart_type"],src,layout,q["values"],q["color"],font)
            q["image_sha256"] = sha(folder/q["image_path"])
    else:
        for q,item in zip(rows,read(folder/"manifest.jsonl"),strict=True):
            q["image_sha256"] = item["image_sha256"]
            if images:
                check(sha(folder/q["image_path"])==q["image_sha256"],"changed png")
    hashes = {q["image_sha256"] for q in rows}
    check(len(hashes)==48 and not hashes&old_hashes,"image reused")
    archive(folder,{"manifest.jsonl":lines(rows),"audit.json":encode(meta)},font is None)
    return rows,meta


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    _,meta = build(args.root,args.font)
    print("Manifest",sha(args.root/"data/manifest.jsonl"),"Incidental",meta["old_incidental_targets"])
