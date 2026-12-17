"""Eight geometries crossed with two scales, three common shifts and two views."""
import argparse
from itertools import permutations
from hashlib import sha256
from pathlib import Path
from random import Random

import build_palette_v28 as original
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha
from transfer_margin_v30 import pools, cooccurrences, historical_pairs

V30 = P/"results/2026-12-17/margin-v30"
PLAN = P/"shift-plan-v31.json"
PIN = "beb8648c06cfc10abe71b15f8f5ca820e23bb25658fcdc25e0b6cf413ac02e1c"
MOVES = (("down",-5),("center",0),("up",5))


def inventory():
    check(sha(PLAN)==PIN,"plan drift")
    plan = load(PLAN)
    for f,sig in plan["prior"].items():
        check(sha(V30/f)==sig,"v30 changed: "+f)
    check(load(V30/"scores/transfer.json")["may_check_reload"] is False,"diagnostic only")
    paths,parents = original.history(),original.parent_pools()
    prior,protected = pools(paths,parents,read(V30/"data/manifest.jsonl"))
    prior += read(V30/"transfer/data/combined.jsonl")
    targets = historical_pairs(prior)
    blocked = targets|cooccurrences(protected)
    seen = targets|cooccurrences(prior)
    check((len(targets),len(blocked),len(seen))==(1995,4734,9465),"historical counts")
    check(plan["bins"]==17 and len(plan["center_low_gap"])==8,"coverage")
    meta = dict(plan=PIN,script=sha(Path(__file__)),font=load(V30/"transfer/data/audit.json")["environment"]["font"],
                history=dict(targets=len(targets),excluded=len(blocked),visible=len(seen)),
                pool_sha={name:sha256(encode(sorted(items))).hexdigest()
                          for name,items in (("blocked",blocked),("seen",seen))},
                sources={file:sha(P/file) for file in ("build_release_data.py","build_difference_v3.py",
                         "build_palette_v28.py","transfer_margin_v30.py","run_baseline.py")})
    return plan,meta,blocked,seen,{q.get("image_sha256") for q in prior}


def scale_pairs(values):
    return {tuple(sorted((a*m,b*m),reverse=True)) for a,b in permutations(values,2) for m in (1,2)}


def backgrounds(low,gap,forbidden,rng):
    endpoints = {low+s+g for _,s in MOVES for g in (0,gap)}
    pool = [z for z in range(6,165) if (z<low-8 or z>low+gap+8) and
            all(not scale_pairs([x,z])&forbidden for x in endpoints)]
    check(len(pool)>=3,"insufficient background")
    for _ in range(5000):
        others = rng.sample(pool,3)
        if min(abs(a-b) for a,b in permutations(others,2))>=4 and not scale_pairs(others)&forbidden:
            return others
    raise ValueError("no background")


def questions(common,i,j):
    names = original.catalog()[common["source_group"]][2]
    a,b = names[i],names[j]
    high,low = (common["values"][k] for k in (i,j))
    unit,key = common["unit"],common["image_id"]
    gap = dict(common,task="difference",role="diff",case_id=key+"-diff",indices=[i,j],
               operand_labels=[a,b],operands=[high,low],expected=high-low,
               question=f"请算出「{a}」比「{b}」多出的数量，单位为{unit}。")
    singles = [dict(common,task="read",role=role,case_id=key+"-"+role,expected=value,read_label=label,
                    question=f"请读取图中「{label}」这一项的数值，单位为{unit}。")
               for label,value,role in ((a,high,"high"),(b,low,"low"))]
    return [gap,*singles]


def design():
    plan,meta,blocked,seen,old_images = inventory()
    rng = Random(plan["seed"])
    targets = {(n*(a+g+d),n*(a+d)) for a,g in plan["center_low_gap"] for _,d in MOVES for n in (1,2)}
    check(len(targets)==48 and not targets&seen,"target co-occurrence")
    sources = original.catalog()
    catalog = [[k for k,v in sources.items() if v[0]==typ] for typ in ("bar","line")]
    panels,used,questions_seen = [],set(),set()
    for index,(a,g) in enumerate(plan["center_low_gap"]):
        group = catalog[index%2][index//2%3]
        i,j = rng.choice([(i,j) for i,j in permutations(range(5),2) if (group,i,j) not in questions_seen])
        questions_seen.add((group,i,j))
        color = original.COLORS[(index//2+index%2)%2]
        others = backgrounds(a,g,targets|blocked|used,rng)
        ranks,local,sets = set(),set(),[]
        for pos,d in MOVES:
            series = others.copy()
            for k,v in sorted(((i,a+d+g),(j,a+d))):
                series.insert(k,v)
            pairs = scale_pairs(series)
            check(len(set(series))==5 and not pairs&(blocked|used) and
                  pairs&targets==scale_pairs([series[i],series[j]]),"cross-contamination")
            ranks.add(tuple(sorted(range(5),key=series.__getitem__)))
            local.update(pairs)
            sets.append((pos,d,series))
        check(len(ranks)==1,"rank drift")
        panels.append((group,i,j,color,sets))
        used.update(local)
    rows = []
    for n in (1,2):
        for index,(group,i,j,color,sets) in enumerate(panels):
            scene = index+1+8*(n-1)
            for pos,d,series in sets:
                pair = f"shift-v31-{scene:02d}-{pos}"
                for labels in (False,True):
                    key = pair+("-b" if labels else "-a")
                    q = original.chart(key,group,[v*n for v in series],10*n,color,labels,"diagnostic")
                    q.update(scene=scene,geometry=index+1,position=pos,shift=n*d,bins=17,
                             top_tick=n*170,image_id=key,pair_id=pair,pair_kind="annotation_change")
                    rows.extend(questions(q,i,j))
    check(len(rows)==len({q["case_id"] for q in rows})==288,"invalid coverage")
    meta.update(geometries=8,scenes=16,images=96,cases=len(rows),new_targets=len(targets),
                target_overlap=len(targets&seen),visible_pairs=len(used),blocked_overlap=len(used&blocked),
                incidental=len(used&seen),unique_series=len({tuple(sorted(q["values"])) for q in rows}))
    check(meta["unique_series"]==48,"series collision")
    return rows,meta,old_images


def build(root,font=None,images=False):
    rows,meta,old_images = design()
    data = root/"data"
    if font:
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,render
        check(not data.exists() and sha(font)==meta["font"],"data exists or wrong font")
        (data/"images").mkdir(parents=True)
        sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        size,plot,bg,colors = GEOMETRY["train"]
    else:
        saved = read(data/"manifest.jsonl")
        check(len(saved)==len(rows),"row count")
    fingerprints = {}
    for idx,q in enumerate(rows):
        name = q["image_id"]
        path = data/q["image_path"]
        if name not in fingerprints:
            if font:
                src = sources[q["source_group"]]
                check([src.labels[i] for i in q["indices"]]==q["operand_labels"] and
                      src.unit==q["unit"] and q["color"] in colors,"source mismatch")
                layout = Layout(q["template_family"],size,plot,q["tick_step"],q["top_tick"],
                                q["value_labels"],False,bg)
                render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
            fingerprints[name] = sha(path) if font or images else saved[idx]["image_sha256"]
        q["image_sha256"] = fingerprints[name]
    hashes = set(fingerprints.values())
    check(len(hashes)==96 and not hashes&old_images and all(len(h)==64 for h in hashes),"PNG overlap")
    meta["manifest"] = sha256(lines(rows)).hexdigest()
    archive(data,{"manifest.jsonl":lines(rows),"audit.json":encode(meta)},not font)
    return rows,meta


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    _,info = build(args.root,args.font)
    print(info["manifest"],info["cases"],info["incidental"])
