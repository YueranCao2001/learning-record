"""Post-decision comparison of both unmodified parents and their matched restarts."""
import argparse
from pathlib import Path

from score_origin_v13 import (PANEL,V8,V12,DAY,analyze,archive,check,encode,lines,load,midpoint_dev,
                              paired,panel,read,seen,sha)
from train_origin_v13 import V3


def change_on_development(root, blend):
    runs = dict(base=V3/"dev/base",full=DAY/"mask-v6/dev/full",both=V12/"dev/both",
                local=V8/"dev/local",restart=root/"dev/restart")
    if blend:
        runs["midpoint"] = root/"dev/midpoint"
    predictions = {k:{r["case_id"]:r["output"] for r in read(d/"predictions.jsonl")} for k,d in runs.items()}
    ids = list(predictions["base"])
    check(len(ids)==48 and all(list(table)==ids for table in predictions.values()),"development order")
    pairs = [("full","both"),("local","restart"),("both","restart")]
    if blend:
        pairs += [("both","midpoint"),("restart","midpoint")]
    changes = {a+"_to_"+b:[k for k in ids if predictions[a][k]!=predictions[b][k]] for a,b in pairs}
    return dict(changes=changes,sources={k:sha(v/"predictions.jsonl") for k,v in runs.items()})


def audit(root,replay):
    fixed = seen(root,True)
    if fixed["may_blend"]:
        midpoint_dev(root,True)
    parents = dict(local=V8/"train/local/train-receipt.json",full=DAY/"mask-v6/train/full/train-receipt.json")
    models = {name:(root/"post"/name,load(path)["artifact_sha256"]) for name,path in parents.items()}
    models.update(both=(V12/"runs/both",load(V12/"scores/dev.json")["adapters"]["both"]),
                  restart=(root/"seen/restart",load(root/"scores/dev.json")["adapter"]))
    rows,runs = paired(PANEL/panel.MANIFEST,models)
    check(all(runs[name]==fixed["runs"][name] for name in ("both","restart")),"changed evaluation")
    pairs = [("full","both"),("local","restart"),("full","local"),("both","restart")]
    comparisons = {a+"_to_"+b:analyze(rows,a,b) for a,b in pairs}
    check(comparisons["both_to_restart"]==fixed["matched"],"comparison drift")
    interaction = {}
    for group in comparisons["full_to_both"]:
        x,y = (comparisons[k][group] for k in ("full_to_both","local_to_restart"))
        def reduction(block,start,end):
            return block["errors"][start]["in_top_five"]-block["errors"][end]["in_top_five"]
        interaction[group] = dict(correct=y["net"]-x["net"],
                                  error_reduction=reduction(y,"local","restart")-reduction(x,"full","both"))
    report = dict(scope="Same v12 diagnostic questions. No new gate, tuning or model selection.",
                  decision=sha(root/"scores/seen.json"),runs=runs,comparisons=comparisons,interaction=interaction,
                  development=change_on_development(root,fixed["may_blend"]),
                  parent_receipts={k:sha(v) for k,v in parents.items()})
    archive(root/"scores",{"parents.json":encode(report),"parents.jsonl":lines(rows)},replay)
    for k,values in comparisons.items():
        print(k,values["all"]["correct"],"Single reads:",values["probes"]["correct"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
