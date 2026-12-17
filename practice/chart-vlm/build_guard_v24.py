"""Generate a labelled, single-question pool before any base-model filtering."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
from random import Random

from build_point_v18 import (COLORS, P, PANEL, all_pairs, ask, catalog, chart, check,
                             encode, lines, load, panel, read, sha)
from build_triad_v23 import ARC, history as history23, parent_pools

DESIGN_SEED = 241217
# In the original 0..80 frame, only two eligible comparisons remain for 5 and 9.
QUOTAS = {10: (8, 8, 8, 3, 2, 3, 8, 6, 2), 20: (4,)*8 + (2,) + (1,)*14}


def history():
    return history23() + [ARC/"triad-v23"/name for name in (
        "data/cross.jsonl", "data/triad.jsonl", "transfer/data/combined.jsonl")]


def inventory():
    paths = history()
    prior = [q for path in paths for q in read(path)]
    series = {tuple(q["values"]) for q in prior if "values" in q}
    targets = panel.historical_pairs(prior)
    visible = targets.union(*(all_pairs(v) for v in series))
    protected = parent_pools() + [p for p in paths if p.name=="combined.jsonl"
                                 and p.parents[2].name in ("pair-v20","layer-v21","triad-v23")]
    blocked = targets.union(*(all_pairs(q["values"]) for p in protected for q in read(p)))
    check(len(paths)==len(set(paths))==92 and len(protected)==5 and
          (len(series), len(targets), len(visible), len(blocked))==(2104,1539,7159,2767),
          "history inventory changed")
    meta = dict(histories={p.relative_to(P).as_posix(): sha(p) for p in paths},
                protected={p.relative_to(P).as_posix(): sha(p) for p in protected},
                prior_series=len(series), prior_targets=len(targets), prior_cooccurrences=len(visible),
                blocked_pairs=len(blocked))
    return series, {q.get("image_sha256") for q in prior}, visible, blocked, meta


def select(rng, visible, blocked):
    # Reserve scarce step-10 pairs first. Minimise incidental historical exposure.
    taken = set()
    specs = []
    for step, quotas in QUOTAS.items():
        offset = 0
        forbidden = blocked|taken
        for gap,n in enumerate(quotas,1):
            pool = [(low+gap,low) for low in range(1 if step==10 else 4, 8*step-2-gap)
                    if low%step and (low+gap)%step and (low+gap,low) not in forbidden]
            pool.sort(key=lambda pair:(pair in visible, pair[1]<3, rng.random()))
            check(len(pool)>=n, "insufficient pairs for "+str((step,gap)))
            chosen = sorted(pool[:n],key=lambda pair:pair[1]!=1)
            kinds = ["bar" if (offset+j)%2==0 else "line" for j in range(n)]
            if chosen[0][1]==1 and kinds[0]!="bar":
                kinds.reverse()
            for kind,pair in zip(kinds,chosen,strict=True):
                specs.append((step,kind,pair))
                taken.add(pair)
            offset += n
    rng.shuffle(specs)
    return specs,taken


def background(rng, step, pair, excluded):
    # Do not let distractors leak a second comparison from the new pool or the protected inputs.
    spare = [n for n in range(4,8*step-3) if all(abs(x-n)>=3 for x in pair)
             and not all_pairs((*pair,n)) & excluded]
    for _ in range(10000):
        other = rng.sample(spare,3)
        pairs = all_pairs(other)
        if not pairs & excluded and min(x-y for x,y in pairs)>=3:
            return other
    raise ValueError("no background for "+str(pair))


def design():
    seen,old_hashes,visible,blocked,meta = inventory()
    rng = Random(DESIGN_SEED)
    specs,targets = select(rng,visible,blocked)
    check(len(targets)==96 and not targets & blocked, "repeated comparison")
    names = catalog()
    positions = {k:rng.sample(list(permutations(range(5),2)),16) for k in names}
    styles = {}
    for step in QUOTAS:
        for kind in ("bar","line"):
            pool = [(k,c) for k,v in names.items() if v[0]==kind for c in COLORS for _ in range(4)]
            rng.shuffle(pool)
            styles[step,kind] = pool
    rows = []
    for scene,(step,kind,pair) in enumerate(specs,1):
        group,colour = styles[step,kind].pop()
        hi,lo = positions[group].pop()
        values = background(rng,step,pair,blocked|(targets-{pair}))
        for index,value in sorted(zip((hi,lo),pair,strict=True)):
            values.insert(index,value)
        check(tuple(values) not in seen and not all_pairs(values)&blocked
              and all_pairs(values)&targets=={pair}, "unintended pair or series")
        seen.add(tuple(values))
        key = f"guard-v24-{scene:02d}"
        item = chart(key,group,values,step,colour,True)
        item.update(scene=scene,top_tick=8*step)
        q = ask(item,key,hi,lo)
        rows.append(dict(q,role="hl",gap=q["expected"]))
    validate(rows)
    meta.update(design_seed=DESIGN_SEED,new_targets=len(targets),blocked_overlap=0,
                other_old_cooccurrences=sorted(map(list,targets&visible)),
                gaps={str(step):{str(i):n for i,n in enumerate(counts,1)}
                      for step,counts in QUOTAS.items()},
                single_digit=sum(q["gap"]<10 for q in rows))
    return rows,meta,old_hashes


def validate(rows):
    check(len(rows)==len({tuple(q["operands"]) for q in rows})==96, "duplicate targets")
    for key in ("case_id","image_path","question"):
        check(len({q[key] for q in rows})==96, "duplicate "+key)
    check(len({tuple(q["values"]) for q in rows})==96, "repeated series")
    names = catalog()
    cells = Counter((q["source_group"],q["color"],q["tick_step"]) for q in rows)
    check(cells=={(k,c,s):4 for k in names for c in COLORS for s in QUOTAS},"style imbalance")
    for step,counts in QUOTAS.items():
        gaps = Counter(q["expected"] for q in rows if q["tick_step"]==step)
        check(gaps==dict(enumerate(counts,1)), "gap distribution")
    for i,q in enumerate(rows,1):
        step = q["tick_step"]
        values = q["values"]
        hi,lo = q["indices"]
        check(q["scene"]==i and q["top_tick"]==8*step and len(set(values))==len(values)==5
              and 0<min(values)<max(values)<8*step and values[hi]%step and values[lo]%step,
              "range, order or tick")
        key = f"guard-v24-{i:02d}"
        ref = chart(key,q["source_group"],values,step,q["color"],True)
        ref.update(scene=i,top_tick=8*step)
        expected = ask(ref,key,hi,lo)
        check(q["role"]=="hl" and q["gap"]==q["expected"]>0
              and all(q[k]==v for k,v in expected.items()),"label or prompt drift")


def audit(folder,meta):
    return dict(**meta,design=sha(Path(__file__)),font=load(PANEL/"audit.json")["font"],
                manifest=sha(folder/"manifest.jsonl"))


def verify(root,images=False):
    folder = root/"data"
    rows,meta,old_hashes = design()
    manifest = folder/"manifest.jsonl"
    for q,saved in zip(rows,read(manifest),strict=True):
        q["image_sha256"] = saved["image_sha256"]
        if images:
            check(sha(folder/q["image_path"])==q["image_sha256"],"image drift")
    hashes = {q["image_sha256"] for q in rows}
    check(len(hashes)==96 and not hashes & old_hashes,"image reuse")
    check(manifest.read_bytes()==lines(rows),"manifest drift")
    meta = audit(folder,meta)
    check((folder/"audit.json").read_bytes()==encode(meta),"audit drift")
    return rows,meta


def build(root,font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    folder = root/"data"
    check(not folder.exists() and sha(font)==load(PANEL/"audit.json")["font"],"folder or font")
    rows,meta,old_hashes = design()
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows:
        src = sources[q["source_group"]]
        check(q["color"] in palette and q["unit"]==src.unit,"style")
        step = q["tick_step"]
        layout = Layout(q["template_family"],size,plot,step,q["top_tick"],True,step==20,bg)
        path = folder/q["image_path"]
        render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
        q["image_sha256"] = sha(path)
    hashes = {q["image_sha256"] for q in rows}
    check(len(hashes)==96 and not hashes & old_hashes,"image reuse")
    (folder/"manifest.jsonl").write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(audit(folder,meta)))
    return verify(root,images=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    _,info = build(args.root,args.font) if args.font else verify(args.root)
    print("v24",info["manifest"],"one-digit",info["single_digit"])
