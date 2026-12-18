"""How often does the answer follow a point within a single interval?"""
import argparse
from pathlib import Path

from move_ticks_v38 import OFFSETS, panel
from score_ticks_v38 import (ARMS, REFERENCE, REF_SHA, archive, check, encode, load, read_cases,
                             read_run, sha)
from transfer_layout_v19 import read


def audit(points, role):
    check(len(points)==16 and set(points)==set(range(1,17)),"incomplete intervention")
    stats,details={},[]
    for scene,block in points.items():
        check(tuple(block)==OFFSETS,"wrong intervention order")
        ordered=list(block.values())
        target=[q["expected"] for q in ordered]
        check(target[1]-target[0]==target[2]-target[1]==5,"wrong targets")
        seen=[]
        for q in ordered:
            r=q["score"]
            seen.append(r["observed"] if r["unit_correct"] and type(r["observed"]) is int else None)
        valid=None not in seen
        stats[scene]=dict(valid=valid,constant=valid and len(set(seen))==1,
                           increasing=valid and seen[0]<seen[1]<seen[2],
                           exact_shift=valid and seen[2]-seen[0]==10,
                           all_correct=valid and all(q["score"]["status"]=="correct" for q in ordered))
        details.append(dict(scene=scene,target=target,observed=seen))
    return dict(n=len(points),**{k:sum(d[k] for d in stats.values()) for k in stats[1]},
                correct=[sum(block[a]["score"]["status"]=="correct" for block in points.values())
                         for a in OFFSETS],
                tens=sum(v==10 for r in details for v in r["observed"]) if role=="offset" else None,
                details=details)


def run(root,replay):
    manifest=panel(root)
    check(sha(REFERENCE)==REF_SHA and sha(manifest)=="1e4647c947d823d433831eec2813e282291842342eecf8d73f67057e574b4503",
          "intervention drift")
    cases=read_cases(manifest)
    adapters=load(root/"scores/dev.json")["adapters"]
    result=dict(scope="Post-hoc, seen scenes, no gate changes.", offsets=OFFSETS,manifest=sha(manifest),models={})
    for arm in ARMS:
        folder=root/"movement"/arm
        scores,layout,receipt=read_run(folder,cases,load(REFERENCE),adapters[arm],manifest)
        if arm==ARMS[0]:
            reference=layout
        check(layout==reference,"different prompt sizes")
        previous=read_cases(root/"diagnostic"/arm/"predictions.jsonl")
        original=read(root/"diagnostic/data/combined.jsonl")[:80]
        outputs=read_cases(folder/"predictions.jsonl")
        matches=[]
        tables={"direct":{},"offset":{}}
        for key,q in cases.items():
            group=tables[q["role"]].setdefault(q["scene"],{})
            group[q["offset"]]=dict(expected=q["expected"],score=scores[key]["formatted"])
            old=[x["case_id"] for x in original if x["image_sha256"]==q["image_sha256"]
                 and x["question"]==q["question"]]
            if old:
                check(len(old)==1 and outputs[key]["output"]==previous[old[0]]["output"],"repeat changed")
                matches.append(key)
        check(len(matches)==4, "missing duplicate controls")
        result["models"][arm]=dict(run=receipt,repeat_controls=matches,
                                    **{k:audit(table,k) for k,table in tables.items()})
    archive(root/"scores",{"movement.json":encode(result)},replay)
    for arm,r in result["models"].items():
        for k in ("direct","offset"):
            print(arm,k,{a:b for a,b in r[k].items() if a!="details"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    run(args.root,args.replay)
