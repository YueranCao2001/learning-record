"""Paired direct questions. Reuse a single chart or vary its two distractors."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from random import Random

from build_point_v18 import COLORS, DAY, P, PANEL, all_pairs, ask, catalog, chart, check, encode, lines, load, panel, read, sha
from build_triangle_v11 import EDGES
from probe_layout_v19 import prior_files

ARC = P/"results/2026-12-17"
ARMS = ("cross", "triad")
SEED = 608
DESIGN_SEED = 231217
CELLS = tuple(product(("bar", "line"), (False, True)))


def history():
    return prior_files() + [ARC/name for name in (
        "layout-v19/data/repeat.jsonl", "layout-v19/data/shift.jsonl",
        "layout-v19/probe/data/manifest.jsonl",
        "pair-v20/data/repeat.jsonl", "pair-v20/data/pair.jsonl",
        "pair-v20/transfer/data/combined.jsonl", "layer-v21/transfer/data/combined.jsonl")]


def parent_pools():
    # The v4 read lineage uses subsets of the response pool. v21 scales the v20 pair weights.
    return [DAY/"response-v4/data/manifest.jsonl", ARC/"pair-v20/data/pair.jsonl"]


def inventory():
    paths = history()
    prior = [q for f in paths for q in read(f)]
    series = {tuple(q["values"]) for q in prior if "values" in q}
    targets = panel.historical_pairs(prior)
    visible = targets.union(*(all_pairs(v) for v in series))
    parents = parent_pools()
    block = targets.union(*(all_pairs(q["values"]) for f in parents+paths[-2:] for q in read(f)))
    check(len(paths) == len(set(paths)) == 89 and len(targets)==1395 and len(visible)==6665,
          "history inventory changed")
    audit = dict(histories={f.relative_to(P).as_posix():sha(f) for f in paths},
                 parent_pools={f.relative_to(P).as_posix():sha(f) for f in parents},
                 prior_targets=len(targets), prior_cooccurrences=len(visible), prior_series=len(series))
    return series, {q.get("image_sha256") for q in prior}, visible, block, audit


def options(visible, blocked, step):
    by_count = {1: [], 2: [], 3: []}
    for low in range(3, 8*step-6):
        for mid in range(low+2, min(low+2*step, 8*step-4)):
            for high in range(mid+2, min(low+3*step+3, 8*step-2)):
                t = high, mid, low
                if not all(x%step for x in t) or high-mid == mid-low:
                    continue
                pairs = all_pairs(t)
                short = sum(a-b<step for a,b in pairs)
                if not short or (step==20 and (short==1 or pairs & visible)):
                    continue
                if pairs & blocked:
                    continue
                by_count[short].append((len(pairs & visible),t,pairs))
    return by_count


def choose(rng, visible, blocked):
    # Each chart-type/label cell gets 7 + 12 short questions out of 24.
    # Prefer unused co-occurrences, then reduce concentration of the gap histogram.
    taken = set()
    counts = Counter()
    specs = []
    for step, sizes in ((10,(3,2,1,1)),(20,(3,3,3,3))):
        pool = options(visible, blocked, step)
        for i, short in enumerate(sizes):
            for kind, labelled in CELLS:
                candidates = [row for row in pool[short] if not row[2] & taken]
                def score(row):
                    return (row[0],sum(counts[a-b]**2 for a,b in row[2]),rng.random())
                check(candidates, "no eligible triple")
                _, t, pairs = min(candidates,key=score)
                counts.update(a-b for a,b in pairs)
                taken.update(pairs)
                specs.append((step,kind,labelled,t,COLORS[i%2]))
    rng.shuffle(specs)
    return specs, taken, counts


def contexts(rng, step, t, forbidden, ranks):
    high, _, low = t
    spare = [v for v in range(4,8*step-3) if (v<=low-3 or v>=high+3)
             and all((max(x,v),min(x,v)) not in forbidden for x in t)]
    # Partition by number of distractors higher than the targets. Preserve all five ranks.
    choices = defaultdict(list)
    for x,y in combinations(spare,2):
        if y-x>=3 and (y,x) not in forbidden:
            choices[int(x>high)+int(y>high)].append((x,y))
    for rank in sorted(choices, key=lambda k:(ranks[k],rng.random())):
        pool = choices[rank]
        rng.shuffle(pool)
        for first in pool:
            others = [(x,y) for x,y in pool if x!=first[0] and y!=first[1]]
            for second in others:
                third = next(((x,y) for x,y in others if x!=second[0] and y!=second[1]), None)
                if third is not None:
                    ranks[rank]+=1
                    return first, second, third
    raise ValueError("no three rank-preserving layouts for "+str(t))


def design():
    seen, old_hashes, visible, blocked, audit = inventory()
    rng = Random(DESIGN_SEED)
    specs, targets, gaps = choose(rng, visible, blocked)
    check(len(targets)==96 and not targets & blocked, "reused comparison")
    arms = {k:[] for k in ARMS}
    names = catalog()
    groups, ranks = Counter(), Counter()
    # Balance which of the three edges gets the exact same image in the two arms.
    shared = [i%3 for i in range(32)]
    rng.shuffle(shared)
    for scene,(step,kind,labelled,t,colour) in enumerate(specs,1):
        valid = [k for k,v in names.items() if v[0]==kind]
        group = min(valid,key=lambda k:(groups[k],rng.random()))
        groups[group]+=1
        positions = rng.sample(range(5),5)
        base = f"triad-v23-{scene:02d}"
        images = []
        for j,others in enumerate(contexts(rng,step,t,blocked|targets,ranks)):
            values = [0]*5
            for i,n in zip(positions,t+others,strict=True):
                values[i] = n
            check(tuple(values) not in seen and not all_pairs(values)&blocked and
                  all_pairs(values)&targets==all_pairs(t),"unintended pair or series")
            seen.add(tuple(values))
            item = chart(base+f"-{j}",group,values,step,colour,labelled)
            item.update(scene=scene,top_tick=8*step,triplet=list(t),positions=positions)
            images.append(item)
        for j,(role,a,b) in enumerate(EDGES):
            for arm in ARMS:
                ref = images[shared[scene-1] if arm=="triad" else j]
                q = ask(ref,base+"-"+role,positions[a],positions[b])
                arms[arm].append(dict(q,role=role,gap=q["expected"]))
    validate(arms)
    audit.update(seed=SEED,design_seed=DESIGN_SEED,groups=dict(groups),ranks={str(k+1):v for k,v in ranks.items()},
                 gaps={str(k):v for k,v in sorted(gaps.items())},new_targets=len(targets),
                 blocked_overlap=0,other_old_cooccurrences=sorted(map(list,targets&visible)),
                 short_by_step={str(step):sum(q["gap"]<step for q in arms["cross"] if q["tick_step"]==step)
                                for step in (10,20)})
    return arms, audit, old_hashes

def validate(arms):
    check(set(arms)==set(ARMS),"training arms")
    for name, rows in arms.items():
        n = 96 if name=="cross" else 32
        check(len(rows)==len({q["case_id"] for q in rows})==96, "coverage")
        check(len({q["image_path"] for q in rows})==len({tuple(q["values"]) for q in rows})==n,
              "unexpected image reuse")
        cells = Counter((q["chart_type"],q["value_labels"],q["tick_step"]) for q in rows)
        check(cells=={(k,v,s):12 for k,v in CELLS for s in (10,20)}, "balance")
        check(sum(q["expected"]<q["tick_step"] for q in rows)==76, "gap mix")
    shared = Counter()
    for i in range(32):
        a,b = [arms[arm][i*3:i*3+3] for arm in ARMS]
        ref = b[0]
        positions = ref["positions"]
        values = ref["values"]
        check(len({x["image_path"] for x in b})==1 and sum(x["values"]==values for x in a)==1,
              "shared view")
        for x,y,(role,u,v) in zip(a,b,EDGES,strict=True):
            keys = {"image_path","values","image_sha256"}
            check(x.keys()==y.keys() and all(x[k]==y[k] for k in x.keys()-keys),"different targets")
            changed = {j for j in range(5) if x["values"][j]!=values[j]}
            check(y["values"]==values and (not changed or changed==set(positions[3:])), "wrong distractors")
            check(len(set(x["values"]))==len(set(values))==5 and
                  sorted(range(5),key=x["values"].__getitem__)==sorted(range(5),key=values.__getitem__),
                  "changed rank")
            same = not changed
            check((x["image_path"]==y["image_path"])==same and
                  ("image_sha256" not in x or (x["image_sha256"]==y["image_sha256"])==same),
                  "inconsistent image")
            shared[role]+=int(same)
            hi,lo = positions[u], positions[v]
            labels = catalog()[ref["source_group"]][2]
            check(y["scene"]==i+1 and y["split"]=="train" and y["task"]=="difference"
                  and y["role"]==role and y["indices"]==[hi,lo]
                  and y["operand_labels"]==[labels[hi],labels[lo]]
                  and y["operands"]==[values[hi],values[lo]]
                  and y["expected"]==y["gap"]==values[hi]-values[lo]>0,"wrong target")
        check(b[0]["gap"]==b[1]["gap"]+b[2]["gap"],"non-additive")
    check(sorted(shared.values())==[10,11,11],"shared role skew")


def verify(root, images=False):
    folder = root/"data"
    arms, meta, old_hashes = design()
    by_path = {}
    for arm, rows in arms.items():
        file = folder/(arm+".jsonl")
        for q,saved in zip(rows,read(file),strict=True):
            key = q["image_path"]
            digest = q["image_sha256"] = saved["image_sha256"]
            check(by_path.setdefault(key,digest)==digest,"view mismatch")
        check(file.read_bytes()==lines(rows),"manifest drift")
    validate(arms)
    digests = set(by_path.values())
    check(len(by_path)==len(digests)==96 and not old_hashes & digests,"image reuse")
    if images:
        for key,digest in by_path.items():
            check(sha(folder/key)==digest,"image drift")
    meta = audit(folder,meta)
    check((folder/"audit.json").read_bytes()==encode(meta),"audit drift")
    return arms,meta


def audit(folder,meta):
    return dict(**meta,design=sha(Path(__file__)),font=load(PANEL/"audit.json")["font"],
                manifests={a:sha(folder/(a+".jsonl")) for a in ARMS})


def build(root,font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    folder = root/"data"
    check(sha(font)==load(PANEL/"audit.json")["font"] and not folder.exists(),"wrong font or reused folder")
    arms,meta,_ = design()
    size, plot, bg, palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in arms["cross"]:
        src = sources[q["source_group"]]
        check(q["color"] in palette and q["unit"]==src.unit,"style")
        step = q["tick_step"]
        layout = Layout(q["template_family"],size,plot,step,8*step,q["value_labels"],step==20,bg)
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
    _, audit_info = build(args.root,args.font) if args.font else verify(args.root)
    print("v23",audit_info["manifests"],"short",audit_info["short_by_step"])
