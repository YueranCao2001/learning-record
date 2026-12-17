"""Single-read practice with fixed ten-interval axes and balanced last digits."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from build_axis_v26 import (ARC, COLORS, P, PANEL, all_pairs, catalog, chart, check, encode,
                            history as history26, inventory as inventory26, lines, load,
                            panel, parent_pools, read, sha)

DESIGN_SEED = 271217
SEED = 608


def history():
    return history26()+[ARC/"axis-v26"/name for name in (
        "data/repeat.jsonl","data/axis.jsonl","transfer/data/combined.jsonl")]


def inventory():
    series,hashes,points,visible,blocked,meta = inventory26()
    paths = history()
    current = [q for f in paths[-3:] for q in read(f)]
    names = catalog()
    for q in current:
        group = q["source_group"]
        series.add(tuple(sorted(q["values"])))
        hashes.add(q["image_sha256"])
        points.update((group,k,v) for k,v in zip(names[group][2],q["values"],strict=True))
        blocked.update(all_pairs(q["values"]))
        visible.update(all_pairs(q["values"]))
    for f in paths[-3:]:
        name = f.relative_to(P).as_posix()
        meta["histories"][name] = meta["protected"][name] = sha(f)
    targets = panel.historical_pairs([q for f in paths for q in read(f)])
    check(len(paths)==len(set(paths))==98 and len(targets)==1731 and targets<=blocked
          and len(blocked)==3392 and len(series)==2132,"history drift")
    meta.update(prior_targets=len(targets),blocked_pairs=len(blocked),prior_cooccurrences=len(visible),
                prior_unordered_series=len(series))
    return series,hashes,points,visible,blocked,meta


def select(rng,points):
    names = catalog()
    digits = rng.sample(range(10),10)
    plans = []
    used,heights,positions = Counter(),Counter(),Counter()
    # Rotating four consecutive slots gives all ten endings 9 or 10 times in 96 reads.
    for block,(step,upper) in enumerate(((10,True),(10,False),(20,True),(20,False))):
        for g,(group,(_,_,labels)) in enumerate(names.items()):
            for j in range(4):
                digit = digits[(4*g+4*block+j)%10]
                pool = [(i,v) for v in range(4,10*step) if (v>8*step)==upper and v%10==digit
                        for i,k in enumerate(labels) if (group,k,v) not in points]
                check(pool,"no fresh read")
                i,v = min(pool,key=lambda x:(used[x[1]],heights[step,(x[1]-1)//step],
                                              positions[group,x[0]],rng.random()))
                points.add((group,labels[i],v))
                used[v] += 1
                heights[step,(v-1)//step] += 1
                positions[group,i] += 1
                # A repeated ending is ten slots away, i.e. two slots modulo four.
                # Split each four-slot block in halves so its next occurrence switches colour.
                plans.append((group,step,upper,i,v,COLORS[j//2]))
    rng.shuffle(plans)
    return plans


def context(rng,step,target,point,group,blocked,reserved,ranks):
    pool = [n for n in range(4,10*step-3) if abs(n-target)>=3
            and (max(n,target),min(n,target)) not in blocked]
    choices = []
    for _ in range(10000):
        values = rng.sample(pool,4)
        shown = all_pairs(values)
        if shown & blocked or min(a-b for a,b in shown)<3:
            continue
        values.insert(point,target)
        if any((group,i,v) in reserved for i,v in enumerate(values) if i!=point):
            continue
        choices.append((1+sum(n>target for n in values),values))
        if len(choices)==16:
            break
    check(choices,"no background")
    rank,values = min(choices,key=lambda x:(ranks[x[0]],rng.random()))
    ranks[rank] += 1
    return values,rank


def design():
    series,old_hashes,points,visible,blocked,meta = inventory()
    rng = Random(DESIGN_SEED)
    names = catalog()
    plans = select(rng,points.copy())
    reserved = {(g,i,v) for g,_,_,i,v,_ in plans}
    rows,shown,ranks = [],set(),Counter()
    for scene,(group,step,upper,i,v,colour) in enumerate(plans,1):
        _,unit,labels = names[group]
        values,rank = context(rng,step,v,i,group,blocked,reserved,ranks)
        check((group,labels[i],v) not in points and tuple(sorted(values)) not in series
              and not all_pairs(values)&blocked,"reused point, series or comparison")
        series.add(tuple(sorted(values)))
        shown.update(all_pairs(values))
        key = f"digit-v27-{scene:02d}"
        q = chart(key,group,values,step,colour,False)
        q.update(scene=scene,case_id=key,bins=10,top_tick=10*step,point=i,rank=rank,upper=upper,
                 digit=v%10,task="read",role="read",read_label=labels[i],expected=v,
                 question=f"读图回答，{labels[i]}有多少{unit}？")
        rows.append(q)
    validate(rows)
    meta.update(seed=SEED,design_seed=DESIGN_SEED,blocked_overlap=len(shown&blocked),old_point_overlap=0,
                visible_pairs=len(shown),other_old_cooccurrences=len(shown&visible),
                distinct_answers=len({q["expected"] for q in rows}),
                digits={str(i):sum(q["digit"]==i for q in rows) for i in range(10)})
    return rows,meta,old_hashes


def validate(rows):
    names = catalog()
    check(len(rows)==len({tuple(sorted(q["values"])) for q in rows})==
          len({(q["question"],q["expected"]) for q in rows})==96,"coverage")
    cells = Counter((q["source_group"],q["tick_step"],q["upper"]) for q in rows)
    check(cells=={(g,s,u):4 for g in names for s in (10,20) for u in (True,False)},"strata")
    check(sorted(Counter(q["digit"] for q in rows).values())==[9]*4+[10]*6
          and len({(q["source_group"],q["tick_step"],q["digit"]) for q in rows})==96,"digit balance")
    for j,q in enumerate(rows,1):
        key = f"digit-v27-{j:02d}"
        step,group,i,values = q["tick_step"],q["source_group"],q["point"],q["values"]
        _,unit,labels = names[group]
        fixed = chart(key,group,values,step,q["color"],False)
        check(q["case_id"]==key and q["scene"]==j and all(q[k]==v for k,v in fixed.items())
              and q["bins"]==10 and q["top_tick"]==step*10 and len(values)==len(set(values))==5
              and 0<min(values)<max(values)<step*10,"layout or order")
        check(0<=i<5 and q["role"]==q["task"]=="read" and q["read_label"]==labels[i]
              and q["question"]==f"读图回答，{labels[i]}有多少{unit}？"
              and q["expected"]==values[i] and q["upper"]==(values[i]>8*step)
              and q["digit"]==values[i]%10 and q["rank"]==1+sum(v>values[i] for v in values),
              "read mismatch")


def audit(folder,meta):
    return dict(**meta,design=sha(Path(__file__)),font=load(PANEL/"audit.json")["font"],
                manifest=sha(folder/"manifest.jsonl"))


def verify(root,images=False):
    folder = root/"data"
    rows,meta,old_hashes = design()
    path = folder/"manifest.jsonl"
    for q,saved in zip(rows,read(path),strict=True):
        q["image_sha256"] = saved["image_sha256"]
        if images:
            check(sha(folder/q["image_path"])==q["image_sha256"],"image drift")
    hashes = {q["image_sha256"] for q in rows}
    check(len(hashes)==96 and not hashes & old_hashes,"image reuse")
    check(path.read_bytes()==lines(rows),"manifest drift")
    meta = audit(folder,meta)
    check((folder/"audit.json").read_bytes()==encode(meta),"audit drift")
    return rows,meta


def build(root,font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    folder = root/"data"
    check(not folder.exists() and sha(font)==load(PANEL/"audit.json")["font"],"folder or font")
    rows,meta,_ = design()
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows:
        src,step = sources[q["source_group"]],q["tick_step"]
        check(q["color"] in palette and q["unit"]==src.unit and
              src.labels[q["point"]]==q["read_label"],"style or label")
        layout = Layout(q["template_family"],size,plot,step,q["top_tick"],False,step==20,bg)
        path = folder/q["image_path"]
        render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
        q["image_sha256"] = sha(path)
    (folder/"manifest.jsonl").write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(audit(folder,meta)))
    return verify(root,images=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--font",type=Path)
    actions.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    _,meta = verify(args.root) if args.replay else build(args.root,args.font)
    print("v27",meta["manifest"],meta["digits"])
