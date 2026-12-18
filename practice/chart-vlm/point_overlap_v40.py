"""Descriptive v40 transfer exposure only. Never changes eligibility or scores."""
import argparse
from pathlib import Path

import build_sequence_v39 as seq
import range_ruler_v35 as r
from transfer_layout_v19 import P, archive, check, encode, load, read, sha

TRAIN = r.V34.parent/"sequence-v39/data/manifest.jsonl"
PINS = {"transfer/data/combined.jsonl":"8e637590008bb442c44cef0bcebf54bcf93d6803a84a01845d54a18f46c8c439",
        "scores/transfer.jsonl":"6c316184772ab6a80ed1015861c0a671edccfcfffa365e978e7e943e552167f8",
        "scores/transfer.json":"a8c4bbe480b72a7c47796e07b6c8b1eefed05611c788deba53be1de0047ca358"}


def historical_files():
    files = set(seq.original.history())
    prior,_ = r.pools(seq.original.history(),seq.original.parent_pools(),[])
    files.update(P/q["origin"] for q in prior if q.get("origin"))
    files.update([r.paired.V30/"data/manifest.jsonl",r.paired.V30/"transfer/data/combined.jsonl",
                  r.paired.V31/"data/manifest.jsonl",*[r.paired.V32/k for k in r.paired.PREVIOUS],
                  *[r.V33/k for k in r.paired.RECENT],*[r.V34/k for k in r.FILES],
                  P/"results/2026-12-16/views-v16/partial/data/manifest.jsonl",
                  *[r.V34.parent/k for k in seq.v38.RECENT],*[r.V34.parent/k for k in seq.RECENT],
                  TRAIN,TRAIN.parent.parent/"diagnostic/data/manifest.jsonl"])
    return sorted(files)


def keys(q):
    if q["task"]=="read":
        return {(q["read_label"],q["expected"])}
    check(q["task"]=="difference" and len(q["operand_labels"])==len(q["operands"])==2,"bad operands")
    return set(zip(q["operand_labels"],q["operands"],strict=True))


def exposures(rows,catalog):
    visible,queried=set(),set()
    recovered=0
    for q in rows:
        labels=catalog.get(q.get("source_group"))
        if labels and len(q.get("values",[]))==5:
            visible.update(zip(labels[2],q["values"],strict=True))
            recovered+=1
        if q.get("task")=="read" and q.get("read_label") and q.get("role") not in ("lower","offset"):
            queried.add((q["read_label"],q["expected"]))
        if q.get("task")=="difference" and q.get("operand_labels") and q.get("operands"):
            queried.update(zip(q["operand_labels"],q["operands"],strict=True))
    return visible,queried,recovered


def summary(rows):
    correct = {m:{q["case_id"] for q in rows if q["outputs"][m]["formatted"]["status"]=="correct"}
               for m in ("base","vision")}
    a,b=correct["base"],correct["vision"]
    return dict(n=len(rows),base=len(a),vision=len(b),delta=len(b)-len(a),both=len(a&b),
                gained=sorted(b-a),lost=sorted(a-b))


def restricted(rows,exclude):
    kept=[q for q in rows if not keys(q)&exclude]
    groups={name:[q for q in kept if q["task"]==task and (mode is None or q["value_labels"]==mode)]
            for name,task,mode in (("axis","difference",False),("labels","difference",True),
                                   ("probes","read",None),("axis_reads","read",False),
                                   ("labelled_reads","read",True))}
    return dict(excluded=[q["case_id"] for q in rows if keys(q)&exclude],
                metrics={k:summary(g) for k,g in groups.items()})


def run(root,replay):
    check(all(sha(root/name)==pin for name,pin in PINS.items()),"transfer changed")
    check(sha(TRAIN)==load(P/"vision-plan-v40.json")["manifest"],"training manifest changed")
    manifest=read(root/"transfer/data/combined.jsonl")
    rows=read(root/"scores/transfer.jsonl")
    check(len(rows)==len(manifest)==192 and len({q["case_id"] for q in rows})==192 and
          all(dict(q,outputs=t["outputs"])==t and set(t["outputs"])=={"base","vision"}
              for q,t in zip(manifest,rows,strict=True)),"misaligned cases")
    names=seq.original.catalog()
    visible,asked,count=exposures(rows,names)
    train,supervised,n=exposures(read(TRAIN),names)
    check(count==192 and n==360 and asked<=visible and supervised<=train,"incomplete chart coverage")
    files={f.relative_to(P).as_posix():f for f in historical_files()}
    files["vision-v40/diagnostic/data/manifest.jsonl"]=root/"diagnostic/data/manifest.jsonl"
    sources={}
    for ref,path in files.items():
        source=read(path)
        shown,queried,k=exposures(source,names)
        sources[ref]=dict(sha256=sha(path),rows=len(source),recoverable_chart_rows=k,
                          queried_on_transfer=sorted(asked & shown),visible_on_transfer=sorted(visible & shown),
                          explicit_on_both=sorted(asked & queried))
    match=sorted(visible & train)
    direct=[]
    for key in match:
        direct.append(dict(point=key,train_queried=key in supervised,transfer_queried=key in asked,
                           affected=[q["case_id"] for q in rows if key in keys(q)],
                           train_images=sorted({q["image_id"] for q in read(TRAIN)
                                                if key in exposures([q],names)[0]})))
    effect={k:restricted(rows,v) for k,v in (("full",set()),("without_visible",train),
                                             ("without_supervised",supervised))}
    original=load(root/"scores/transfer.json")
    for kind in ("axis","labels","probes"):
        m=effect["full"]["metrics"][kind]
        check({a:m[a] for a in ("base","vision")}==original["metrics"][kind]["formatted"]["correct"],
              "score drift")
    result=dict(scope="Post-hoc only. Exclude an affected read or either operand of a difference. "
                      "Historical files may include diagnostics and other experiments, not necessarily training. "
                      "Full chart positions only for v3 training source groups with five explicit values. "
                      "Explicit queried pairs include labelled reads and named difference operands. "
                      "Unrecoverable positions are unknown, not verified disjoint.",
                files=PINS,training=TRAIN.relative_to(P).as_posix(),train_points=len(train),
                train_queried=len(supervised),transfer_points=len(visible),transfer_queried=len(asked),
                overlaps=direct,visible_matches=len(match),query_matches=len(asked&train),
                query_matches_supervised=len(asked&supervised),effects=effect,sources=sources)
    archive(root/"scores",{"overlap.json":encode(result)},replay)
    print(len(files),len(match),len(asked&train),len(asked&supervised))
    for k,d in effect.items():
        print(k,[(m["n"],m["base"],m["vision"]) for m in d["metrics"].values()])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    run(args.root,args.replay)
