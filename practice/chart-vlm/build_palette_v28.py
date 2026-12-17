"""Preallocate disjoint palette probes and matched direct-difference training views."""
import argparse
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from random import Random

from build_digit_v27 import (ARC, COLORS, P, PANEL, all_pairs, catalog, chart, check, encode,
                             history as history27, lines, load, panel, parent_pools as parents27,
                             read, sha)
from build_point_v18 import ask

SEED, DESIGN_SEED, BINS = 608, 281217, 15
ARMS = ("plain","palette")
CELLS = tuple(product((10,20),("tick","midpoint")))
FILES = {"pilot":"pilot/combined.jsonl","plain":"data/plain.jsonl","palette":"data/palette.jsonl"}


def history():
    return history27()+[ARC/"digit-v27"/path for path in ("data/manifest.jsonl",
                                                           "transfer/data/combined.jsonl")]


def parent_pools():
    return parents27()+[ARC/"digit-v27/data/manifest.jsonl"]


def inventory():
    files,parents = history(),parent_pools()
    prior = [q for f in files for q in read(f)]
    seen = {tuple(sorted(q["values"])) for q in prior if "values" in q}
    asked = panel.historical_pairs(prior)
    blocked = asked.union(*(all_pairs(q["values"]) for f in parents for q in read(f)))
    visible = asked.union(*(all_pairs(v) for v in seen))
    check(len(files)==len(set(files))==100 and len(parents)==3 and
          (len(seen),len(asked),len(blocked),len(visible))==(2244,1779,3630,8522),"history drift")
    points = {(q.get("source_group"),i,v) for q in prior for i,v in enumerate(q.get("values",[]))}
    names = catalog()
    for q in prior:
        g = q.get("source_group")
        if q.get("task")=="read" and g in names and q.get("read_label") in names[g][2]:
            points.add((g,names[g][2].index(q["read_label"]),q["expected"]))
    meta = dict(histories={f.relative_to(P).as_posix():sha(f) for f in files},
                parent_pools={f.relative_to(P).as_posix():sha(f) for f in parents},
                prior_series=len(seen),prior_targets=len(asked),blocked_pairs=len(blocked),
                prior_cooccurrences=len(visible))
    return seen,{q.get("image_sha256") for q in prior},points,visible,blocked,meta


def candidates(step,position,bins,visible):
    start = step if position=="tick" else step//2
    return sorted(all_pairs(range(start,step*bins,step))-visible)


def select(rng,visible,points):
    # The step-10 tick cell has just 18 unseen pairs. Reserve these before step 20.
    names = catalog()
    taken,reserved,prompts = set(),set(),set()
    plans = {"pilot":[],"train":[]}
    gaps = Counter()
    for step,position in CELLS:
        pool = candidates(step,position,BINS,visible|taken)
        groups = list(names)
        rng.shuffle(groups)
        for rep in range(3):
            for j,group in enumerate(groups):
                keys = [(i,k) for i,k in permutations(range(5),2) if (group,i,k) not in prompts]
                options = [(h,l,i,k) for h,l in pool for i,k in keys
                           if (group,i,h) not in reserved and (group,k,l) not in reserved]
                check(options,"insufficient fresh comparisons")
                def score(option):
                    h,l,i,k = option
                    return (int((group,i,h) in points)+int((group,k,l) in points),
                            gaps[step,position,h-l],rng.random())
                h,l,i,k = min(options,key=score)
                pool.remove((h,l))
                taken.add((h,l))
                reserved.update(((group,i,h),(group,k,l)))
                prompts.add((group,i,k))
                gaps[step,position,h-l] += 1
                split = "pilot" if rep==0 else "train"
                first = 0 if rep==0 else (j+rep)%2
                plans[split].append((group,step,position,h,l,i,k,first))
    check(len(taken)==72 and not taken&visible,"target overlap")
    for specs in plans.values():
        rng.shuffle(specs)
    return plans,taken,reserved


def context(rng,group,top,h,l,i,k,blocked,reserved,ranks):
    pool = [v for v in range(4,top-3) if min(abs(h-v),abs(l-v))>=3 and
            all((max(v,x),min(v,x)) not in blocked for x in (h,l))]
    choices = []
    for _ in range(5000):
        vals = rng.sample(pool,3)
        pairs = all_pairs(vals)
        if pairs & blocked or min(x-y for x,y in pairs)<3:
            continue
        for index,value in sorted(((i,h),(k,l))):
            vals.insert(index,value)
        if any((group,index,v) in reserved for index,v in enumerate(vals) if index not in (i,k)):
            continue
        order = sorted(vals,reverse=True)
        choices.append(((order.index(h)+1,order.index(l)+1),vals))
        if len(choices)==24:
            break
    check(choices,"no isolated background")
    rank,values = min(choices,key=lambda x:(ranks[x[0]],rng.random()))
    ranks[rank] += 1
    return values


def questions(split,scene,group,step,position,values,i,k):
    base = f"palette-v28-{split}-{scene:02d}"
    views = []
    for view,colour in zip("ab",COLORS,strict=True):
        key = base+"-"+view
        data = chart(key,group,values.copy(),step,colour,False,"diagnostic" if split=="pilot" else "train")
        data.update(scene=scene,view=view,position=position,top_tick=BINS*step,role="diff")
        q = ask(data,key+"-diff",i,k)
        views.append(q)
        if split=="pilot":
            for role,index,label in zip(("high","low"),(i,k),q["operand_labels"],strict=True):
                views.append(dict(q,case_id=key+"-"+role,task="read",role=role,point=index,
                                  read_label=label,expected=values[index],
                                  question=f"读图回答，{label}有多少{q['unit']}？"))
    return base,views


def design():
    seen,old_hashes,points,visible,blocked,meta = inventory()
    rng = Random(DESIGN_SEED)
    plans,targets,reserved = select(rng,visible,points)
    arms = {a:[] for a in FILES}
    used = set()
    exposures = {}
    for split,specs in plans.items():
        ranks,upper,old = Counter(),Counter(),0
        for scene,(group,step,position,h,l,i,k,first) in enumerate(specs,1):
            values = context(rng,group,BINS*step,h,l,i,k,blocked|used|targets,reserved,ranks)
            pairs = all_pairs(values)
            check(tuple(sorted(values)) not in seen and not pairs&(used|blocked)
                  and pairs&targets=={(h,l)},"series or pair reuse")
            used.update(pairs)
            old += int((group,i,h) in points)+int((group,k,l) in points)
            upper[str(int(h>8*step)+int(l>8*step))] += 1
            base,views = questions(split,scene,group,step,position,values,i,k)
            if split=="pilot":
                arms["pilot"].extend(views)
            else:
                for copy in (1,2):
                    for arm in ARMS:
                        index = first if copy==1 or arm=="plain" else 1-first
                        arms[arm].append(dict(views[index],copy=copy,case_id=f"{base}-{copy}"))
        exposures[split] = dict(above_eight=dict(upper),old_points=old)
    validate(arms)
    meta.update(seed=SEED,design_seed=DESIGN_SEED,bins=BINS,exposure=exposures,
                target_overlap=len(targets&visible),blocked_overlap=len(used&blocked),
                old_distractor_pairs=len(used&visible),unique_pairs=len(used),targets=len(targets),
                tick10_capacity={str(n):len(candidates(10,"tick",n,visible)) for n in range(8,BINS+1)})
    return arms,meta,old_hashes


def validate(arms):
    check(set(arms)==set(FILES) and len(arms["pilot"])==144 and
          len(arms["plain"])==len(arms["palette"])==96,"panel size")
    names = catalog()
    used = set()
    for split,rows in (("pilot",arms["pilot"][::6]),("train",arms["palette"][::2])):
        cells = Counter((q["source_group"],q["tick_step"],q["position"]) for q in rows)
        check(cells=={(g,s,p):1 if split=="pilot" else 2 for g in names for s,p in CELLS},"cell imbalance")
        for n,q in enumerate(rows):
            step,pos,vals = q["tick_step"],q["position"],q["values"]
            i,k = q["indices"]
            check(len(vals)==len(set(vals))==5 and 0<min(vals)<max(vals)<BINS*step
                  and vals[i]>vals[k] and vals[i]%step==vals[k]%step==(0 if pos=="tick" else step//2),
                  "endpoint drift")
            pairs = all_pairs(vals)
            check(not used & pairs,"chart overlap")
            used.update(pairs)
            base,views = questions(split,n+1,q["source_group"],step,pos,vals,i,k)
            if split=="pilot":
                for actual,expected in zip(arms["pilot"][6*n:6*n+6],views,strict=True):
                    check(actual==expected,"pilot drift")
            else:
                first = "ab".index(q["view"])
                for arm in ARMS:
                    for copy in (1,2):
                        index = first if copy==1 or arm=="plain" else 1-first
                        expected = dict(views[index],copy=copy,case_id=f"{base}-{copy}")
                        check(arms[arm][2*n+copy-1]==expected,"training drift")
    styles = Counter((q["source_group"],q["tick_step"],q["position"],q["color"])
                     for q in arms["plain"][::2])
    check(len(styles)==48,"unbalanced first views")


def audit(meta,manifests):
    return dict(**meta,design=sha(Path(__file__)),font=load(PANEL/"audit.json")["font"],manifests=manifests)


def verify_rows(path,rows,images,by_path):
    for q,saved in zip(rows,read(path),strict=True):
        digest = q["image_sha256"] = saved["image_sha256"]
        key = path.parent/q["image_path"]
        check(by_path.setdefault(key,digest)==digest,"inconsistent image")
        if images:
            check(sha(key)==digest,"image drift")
    check(path.read_bytes()==lines(rows),"manifest drift")


def verify_pilot(root,images=False):
    arms,meta,old_hashes = design()
    path = root/FILES["pilot"]
    by_path = {}
    verify_rows(path,arms["pilot"],images,by_path)
    hashes = set(by_path.values())
    check(len(hashes)==len(by_path)==48 and not hashes&old_hashes,"pilot image reuse")
    saved = load(root/"data/audit.json")
    check(saved==audit(meta,saved["manifests"]) and sha(path)==saved["manifests"]["pilot"],"audit drift")
    return arms["pilot"],saved


def verify(root,images=False):
    arms,meta,old_hashes = design()
    by_path = {}
    for arm,rows in arms.items():
        verify_rows(root/FILES[arm],rows,images,by_path)
    hashes = set(by_path.values())
    check(len(hashes)==len(by_path)==144 and not hashes&old_hashes,"image reuse")
    result = audit(meta,{arm:sha(root/file) for arm,file in FILES.items()})
    check((root/"data/audit.json").read_bytes()==encode(result),"audit drift")
    return arms,result


def build(root,font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    check(not (root/"data").exists() and not (root/"pilot").exists()
          and sha(font)==load(PANEL/"audit.json")["font"],"folder or font")
    arms,meta,_ = design()
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    for split,items in (("pilot",arms["pilot"][::3]),("data",arms["palette"])):
        folder = root/split
        (folder/"images").mkdir(parents=True,exist_ok=False)
        for q in items:
            src,step = sources[q["source_group"]],q["tick_step"]
            check(q["color"] in palette and q["unit"]==src.unit and
                  [src.labels[i] for i in q["indices"]]==q["operand_labels"],"style or label")
            layout = Layout(q["template_family"],size,plot,step,q["top_tick"],False,step==20,bg)
            render(folder/q["image_path"],q["chart_type"],src,layout,q["values"],q["color"],font)
    for arm,rows in arms.items():
        file = root/FILES[arm]
        for q in rows:
            q["image_sha256"] = sha(file.parent/q["image_path"])
        file.write_bytes(lines(rows))
    result = audit(meta,{arm:sha(root/file) for arm,file in FILES.items()})
    (root/"data/audit.json").write_bytes(encode(result))
    return verify(root,images=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    _,meta = verify(args.root) if args.replay else build(args.root,args.font)
    print("v28",meta["manifests"],meta["exposure"])
