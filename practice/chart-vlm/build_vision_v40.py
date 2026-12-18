"""New v40 16-scene diagnostic. Same training images as v39, never reuse diagnostic answers."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

import build_sequence_v39 as s
from build_sequence_v39 import check, read, sha, r

SEED = 401218
V39 = r.V34.parent/"sequence-v39"
INPUTS = {
    "data/manifest.jsonl":"9aa8427d44cd8d995c1d6fa2b738ae29913ee4c03cccd38e27f19d145b17d3cc",
    "diagnostic/data/manifest.jsonl":"c5f0c646100c2b0aa81284311681d1ee2c3845b53531ec36e8372955c6c1d56a",
}
# Mirror the signed differences between chart types. Each side has 4 higher and 4 lower
# moving targets, with matching absolute gaps and offsets. The axis remains [0,240].
MATCHED = (
    ((120,220,8),(220,100,8)),
    ((180,40,8),(100,220,8)),
    ((40,180,3),(180,20,3)),
    ((200,40,4),(20,160,4)),
    ((20,180,8),(200,20,8)),
    ((220,40,4),(40,200,4)),
    ((220,20,6),(20,200,6)),
    ((20,220,8),(220,0,8)),
)


def inventory():
    visible,targets,protected,images,series,reads,prompts = s.inventory()
    check(all(sha(V39/name)==h for name,h in INPUTS.items()),"v39 manifests changed")
    prior = [q for name in INPUTS for q in read(V39/name)]
    protected.update(s.cooccurrences(prior)|s.historical_pairs(prior))
    visible.update(protected)
    targets.update(s.historical_pairs(prior))
    images.update(q["image_sha256"] for q in prior)
    series.update(tuple(q["values"]) for q in prior)
    reads.update((q["read_label"],q["expected"]) for q in prior if q["task"]=="read")
    return visible,targets,protected,images,series,reads,prompts


def split_blocks():
    return [(kind,spec) for kind,group in zip(("bar","line"),zip(*MATCHED),strict=True)
            for spec in group]


def make_block(n,spec,slots):
    rows = s.make_block("diagnostic",n,spec,slots)
    for q in rows:
        for key in ("case_id","pair_id","image_id","image_path"):
            q[key] = q[key].replace("sequence-v39","vision-v40")
    return rows


def generate(visible,targets,protected,reads):
    blocks = split_blocks()
    held = set().union(*(s.target_pairs(spec) for kind,spec in blocks))
    check(len(held)==48 and not held & (targets|protected),"targets already used")
    names = s.original.catalog()
    rng = Random(SEED)
    used,slots = set(),set()
    rows = []
    for n,(kind,spec) in enumerate(blocks,1):
        blocked = (visible|held|used)-s.target_pairs(spec)
        loc = s.allocate(rng,kind,spec,blocked,slots,reads,names)
        scene = make_block(n,spec,loc)
        rows.extend(scene)
        used.update(s.cooccurrences(scene))
    return rows


def validate(rows,old):
    visible,targets,protected,_,series,reads,prompts = old
    check(len(rows)==len({q["case_id"] for q in rows})==144, "panel size")
    check({q["source_group"] for q in rows}==set(s.original.catalog()),"missing source")
    check(not any(q["question"] in prompts or tuple(q["values"]) in series for q in rows),"exposed input")
    check(not any((q["read_label"],q["expected"]) in reads for q in rows if q["task"]=="read"),
          "repeated read")
    for i,(kind,spec) in enumerate(split_blocks()):
        block = rows[9*i:9*i+9]
        q,t = block[:2]
        point = q["point"]
        slots = q["source_group"],t["point"],point,q["values"]
        check(q["chart_type"]==kind and block==make_block(i+1,spec,slots),"scene drift")
        check(len({sorted(a["values"]).index(a["values"][point]) for a in block})==1,"rank drift")
        check(all(8<=v<=232 for a in block for v in a["values"]),"clipping")
    counts = []
    for kind in ("bar","line"):
        gaps = [q for q in rows if q["task"]=="difference" and q["chart_type"]==kind]
        signed = [q["expected"]*(1 if q["operands"][0]%20 else -1) for q in gaps]
        check(len(signed)==24 and sum(x>0 for x in signed)==12 and sum(signed)==0,"unbalanced directions")
        counts.append(Counter((abs(x),abs(q["offset"]-10)) for x,q in zip(signed,gaps,strict=True)))
    check(counts[0]==counts[1],"different gap or offset distributions")
    covered = s.cooccurrences(rows)
    asked = s.historical_pairs(rows)
    check(len(covered)==288 and len(asked)==48 and not covered & (targets|protected),
          "split or historical target overlap")
    check(covered & visible==asked & visible and len(covered & visible)==5,"incidental exposure drift")
    return dict(script=sha(Path(__file__)),seed=SEED,split="diagnostic",rows=len(rows),images=48,scenes=16,
                source_manifests=INPUTS,prior_digests=dict(visible=s.VISIBLE,targets=s.TARGETS,protected=s.PROTECTED),
                groups=dict(sorted(Counter(q["source_group"] for q in rows[::9]).items())),
                offsets=dict(sorted(Counter(str(q["offset"]) for q in rows[::3]).items())),
                prior_visible=len(visible),prior_targets=len(targets),prior_protected=len(protected),
                distinct_pairs=len(covered),distinct_targets=len(asked),protected_overlap=len(covered&protected),
                visible_history_as_target=len(covered&targets),target_history_as_target=len(asked&targets),
                visible_history=len(covered&visible),target_history_as_visible=len(asked&visible),
                historical_incidental_pairs=sorted(asked&visible),
                scope="Train-source diagnostic only. Compare arms on the same panel, not scores across versions. "
                      "Disjoint from v39 and all explicit historical targets or protected numeric pairs. "
                      "Five target pairs were previously visible without being queried.",
                font=s.FONT,pillow="13.0.0",canvas=s.SIZE,plot=s.PLOT,step=s.STEP,top_tick=s.TOP)


def build(root,font=None):
    old = inventory()
    rows = generate(*old[:3],old[5])
    meta = validate(rows,old)
    s.render_split(rows,meta,root/"diagnostic/data",font,old[3])
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--font",type=Path)
    action.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    print(len(build(args.root,args.font)),"diagnostic rows")
