"""One read twice: 8+8 versus 8+10 intervals, with the same values and prompt."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from build_guard_v24 import ARC, history as history24, parent_pools
from build_point_v18 import (COLORS, P, PANEL, all_pairs, catalog, chart, check, encode,
                             lines, load, panel, read, sha)

ARMS = ("repeat","axis")
DESIGN_SEED = 261217
SEED = 608
BANDS = ("tick","below","above","other")


def history():
    return history24()+[ARC/f for f in ("guard-v24/data/manifest.jsonl",
                                       "residual-v25/transfer/data/combined.jsonl",
                                       "residual-v25/scale/data/combined.jsonl")]


def inventory():
    paths = history()
    prior = [q for f in paths for q in read(f)]
    series = {tuple(sorted(q["values"])) for q in prior if "values" in q}
    targets = panel.historical_pairs(prior)
    protected = parent_pools()+[ARC/"triad-v23/transfer/data/combined.jsonl"]+paths[-2:]
    blocked = targets.union(*(all_pairs(q["values"]) for p in protected for q in read(p)))
    visible = targets.union(*(all_pairs(v) for v in series))
    names = catalog()
    # Include incidental appearances, not just explicitly supervised reads.
    points = {(q.get("source_group"),q.get("read_label"),q.get("expected"))
              for q in prior if q.get("task")=="read"}
    for q in prior:
        group = q.get("source_group")
        if group in names and "values" in q:
            points.update((group,k,v) for k,v in zip(names[group][2],q["values"],strict=True))
    check(len(paths)==len(set(paths))==95 and (len(targets),len(blocked),len(visible))==(1683,2831,7657),
          "changed history")
    meta = dict(histories={f.relative_to(P).as_posix():sha(f) for f in paths},
                protected={f.relative_to(P).as_posix():sha(f) for f in protected},
                prior_targets=len(targets),blocked_pairs=len(blocked),prior_cooccurrences=len(visible),
                prior_unordered_series=len(series))
    return series,{q.get("image_sha256") for q in prior},points,visible,blocked,meta


def select(rng,points):
    names = catalog()
    planned = []
    positions,heights = Counter(),Counter()
    for step in (10,20):
        offsets = ((0,),(-1,),(1,),(-step//2+1,-3,-2,2,3,step//2-1))
        for band,deltas in zip(BANDS,offsets,strict=True):
            # One read per source and six distinct anchor heights per stratum.
            choices = {}
            for group,(_,_,labels) in names.items():
                choices[group] = [(i,t,d) for t in range(1,8) for i,label in enumerate(labels)
                                  for d in deltas if (group,label,t*step+d) not in points]

            def assign(remaining,used):
                if not remaining:
                    return []
                group = min(remaining,key=lambda g:sum(t not in used for _,t,_ in choices[g]))
                options = [x for x in choices[group] if x[1] not in used]
                options.sort(key=lambda x:(heights[step,x[1]],positions[group,x[0]],rng.random()))
                for i,t,d in options:
                    rest = assign([g for g in remaining if g!=group],used|{t})
                    if rest is not None:
                        return [(group,i,t,d)]+rest
                return None

            batch = assign(list(names),set())
            check(batch is not None,"no unseen label/value assignment")
            for group,i,t,d in batch:
                positions[group,i] += 1
                heights[step,t] += 1
                points.add((group,names[group][2][i],t*step+d))
                planned.append((group,step,band,i,t,d))
    rng.shuffle(planned)
    return planned


def background(rng,step,target,point,blocked,ranks):
    pool = [n for n in range(4,8*step-3) if abs(n-target)>=3
            and (max(n,target),min(n,target)) not in blocked]
    choices = []
    for _ in range(4000):
        values = rng.sample(pool,4)
        shown = all_pairs(values)
        if shown & blocked or min(a-b for a,b in shown)<3:
            continue
        values.insert(point,target)
        rank = sorted(values,reverse=True).index(target)+1
        choices.append((rank,values))
        if len(choices)==20:
            break
    check(choices,"no clean background")
    rank,values = min(choices,key=lambda x:(ranks[x[0]],rng.random()))
    ranks[rank] += 1
    return values,rank


def design():
    series,old_hashes,points,visible,blocked,meta = inventory()
    rng = Random(DESIGN_SEED)
    names = catalog()
    plans = select(rng,points.copy())
    arms = {a:[] for a in ARMS}
    ranks,styles = Counter(),Counter()
    shown = set()
    for scene,(group,step,band,i,t,d) in enumerate(plans,1):
        _,unit,labels = names[group]
        target = t*step+d
        check((group,labels[i],target) not in points,"historical point")
        values,rank = background(rng,step,target,i,blocked,ranks)
        check(tuple(sorted(values)) not in series and not all_pairs(values)&blocked,
              "repeated chart or blocked co-occurrence")
        series.add(tuple(sorted(values)))
        shown.update(all_pairs(values))
        colour = COLORS[styles[group,step]%2]
        styles[group,step] += 1
        base = f"axis-v26-{scene:02d}"
        for copy in (1,2):
            for arm in ARMS:
                bins = 10 if copy==2 and arm=="axis" else 8
                q = chart(f"{base}-{bins}",group,values.copy(),step,colour,False)
                q.update(scene=scene,copy=copy,bins=bins,top_tick=bins*step,point=i,rank=rank,
                         anchor=t,offset=d,band=band,case_id=f"{base}-{copy}",task="read",role="read",
                         read_label=labels[i],expected=target,question=f"读图回答，{labels[i]}有多少{unit}？")
                arms[arm].append(q)
    validate(arms)
    meta.update(design_seed=DESIGN_SEED,seed=SEED,scenes=len(plans),ranks={str(k):v for k,v in ranks.items()},
                blocked_overlap=len(shown&blocked),old_point_overlap=0,
                visible_pairs=len(shown),other_old_cooccurrences=len(shown&visible))
    return arms,meta,old_hashes


def validate(arms):
    check(set(arms)==set(ARMS),"arms")
    names = catalog()
    shared = {"bins","top_tick","image_path","image_sha256"}
    refs = arms["repeat"][::2]
    check(len(refs)==len({tuple(sorted(q["values"])) for q in refs})==48
          and len({(q["question"],q["expected"]) for q in refs})==48,"unique scenes")
    cells = Counter((q["source_group"],q["tick_step"],q["band"]) for q in refs)
    check(cells=={(k,s,b):1 for k in names for s in (10,20) for b in BANDS},"unbalanced reads")
    check(set(q["rank"] for q in refs)==set(range(1,6)), "missing ranks")
    for arm,rows in arms.items():
        check(len(rows)==len({q["case_id"] for q in rows})==96,"coverage")
        for j,q in enumerate(rows):
            ref = refs[j//2]
            scene,copy = j//2+1,j%2+1
            bins = 10 if arm=="axis" and copy==2 else 8
            step,point,values = q["tick_step"],q["point"],q["values"]
            group = q["source_group"]
            _,unit,labels = names[group]
            base = f"axis-v26-{scene:02d}"
            fixed = chart(f"{base}-{bins}",group,values,step,q["color"],False)
            check(q.keys()==ref.keys() and all(q[k]==ref[k] for k in q.keys()-shared-{"case_id","copy"})
                  and all(q[k]==v for k,v in fixed.items()),"changed content or style")
            check((q["scene"],q["copy"],q["case_id"])==(scene,copy,f"{base}-{copy}")
                  and (q["bins"],q["top_tick"])==(bins,bins*step),"order or scale")
            check(len(set(values))==len(values)==5 and 0<min(values)<max(values)<8*step
                  and 0<=point<5 and q["read_label"]==labels[point]
                  and q["question"]==f"读图回答，{labels[point]}有多少{unit}？"
                  and q["expected"]==values[point]==step*q["anchor"]+q["offset"]
                  and q["role"]==q["task"]=="read" and 1<=q["anchor"]<=7
                  and q["rank"]==1+sum(v>values[point] for v in values),"point mismatch")
            check(q["band"]=={0:"tick",-1:"below",1:"above"}.get(q["offset"],"other")
                  and abs(q["offset"])<step/2,"offset mismatch")


def audit(folder,meta):
    return dict(**meta,design=sha(Path(__file__)),font=load(PANEL/"audit.json")["font"],
                manifests={a:sha(folder/(a+".jsonl")) for a in ARMS})


def verify(root,images=False):
    folder = root/"data"
    arms,meta,old_hashes = design()
    by_path = {}
    for arm,rows in arms.items():
        path = folder/(arm+".jsonl")
        for q,saved in zip(rows,read(path),strict=True):
            digest = q["image_sha256"] = saved["image_sha256"]
            check(by_path.setdefault(q["image_path"],digest)==digest,"shared image drift")
        check(path.read_bytes()==lines(rows),"manifest drift")
    hashes = set(by_path.values())
    check(len(hashes)==len(by_path)==96 and not hashes & old_hashes,"image reuse")
    if images:
        for path,digest in by_path.items():
            check(sha(folder/path)==digest,"image drift")
    meta = audit(folder,meta)
    check((folder/"audit.json").read_bytes()==encode(meta),"audit drift")
    return arms,meta


def build(root,font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    folder = root/"data"
    check(not folder.exists() and sha(font)==load(PANEL/"audit.json")["font"],"folder or font")
    arms,meta,_ = design()
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in arms["axis"]:
        src = sources[q["source_group"]]
        check(q["color"] in palette and q["unit"]==src.unit
              and src.labels[q["point"]]==q["read_label"],"style or label")
        step = q["tick_step"]
        layout = Layout(q["template_family"],size,plot,step,q["top_tick"],False,step==20,bg)
        render(folder/q["image_path"],q["chart_type"],src,layout,q["values"],q["color"],font)
    for arm,rows in arms.items():
        for q in rows:
            q["image_sha256"] = sha(folder/q["image_path"])
        (folder/(arm+".jsonl")).write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(audit(folder,meta)))
    return verify(root,images=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    _,meta = build(args.root,args.font) if args.font else verify(args.root)
    print("v26",meta["manifests"],"ranks",meta["ranks"])
