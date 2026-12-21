"""Read the fixed 752x508 v63 panel only. Keep the registered parser and transfer veto."""
import argparse
from pathlib import Path
from transfer_range_v63 import panel, reload_check, regression
from transfer_layout_v19 import (REFERENCE, REF_SHA, MANIFEST, archive, check, encode,
                                  lines, load, read_cases, sha, summarize)
from score_prompt_v10 import parse
from audit_triad_v23 import summarize as triads

GRID_SHA = "5ce224b6d85e5c7b232faf8a4e1c4059028f4f91e4958bda783dc04b5eb235c8"
MANIFEST_SHA = "04f272d51e1f1a810269dcf31b9eb9ce543cdf51a0fa63af63e580afc153f5eb"


def layout_record(root, audit):
    grid = root/"transfer/grid.json"
    check(root.name=="range-v63" and sha(grid)==GRID_SHA, "wrong trial or processor receipt")
    metadata=load(grid)
    check(audit["manifest"]==metadata["manifest"]==MANIFEST_SHA and
          audit["geometry"]["canvas"]==metadata["canvas"]==[752,508] and
          metadata["grid"]==[1,32,48] and metadata["images"]==32 and len(metadata["lengths"])==192 and
          metadata["script"]==sha(Path(__file__).with_name("measure_grid_v63.py")) and
          metadata["runner"]==load(REFERENCE)["runner_sha256"] and
          metadata["revision"]==load(REFERENCE)["revision"],"grid does not match locked inputs")
    return metadata


def check_layout(preds,metadata,rec):
    check(list(preds)==list(metadata["lengths"]), "unexpected prompt order")
    for key,row in preds.items():
        check(row["image_grid_thw"]==metadata["grid"], "unexpected visual grid")
        check(type(row["input_tokens"]) is int and row["input_tokens"]==metadata["lengths"][key]>0 and
              type(row["generated_tokens"]) is int and
              1 <= row["generated_tokens"] <= rec["generation"]["max_new_tokens"],"invalid token counts")


def read_run(folder, cases, ref, adapter, manifest, metadata):
    receipt=folder/"run-receipt.json"
    output=folder/"predictions.jsonl"
    rec=load(receipt)
    for k in ("model_id","revision","weight_sha256","runner_sha256","model_config","software","generation"):
        check(rec[k]==ref[k],"unexpected setting: "+k)
    check(rec["manifest_sha256"]==sha(manifest)==MANIFEST_SHA and rec["cases"]==len(cases)==192,"manifest drift")
    check(rec.get("adapter_sha256")==adapter,"wrong model")
    preds=read_cases(output)
    check_layout(preds,metadata,rec)
    return parse(cases,preds),dict(receipt=sha(receipt),predictions=sha(output),n=len(preds))


def score(root,frozen,replay):
    arm="range"
    check(frozen["sources"]["candidate"]==arm and sha(REFERENCE)==REF_SHA,"candidate or reference drift")
    meta=layout_record(root,frozen)
    folder=root/"transfer"
    manifest=folder/"data"/MANIFEST
    check(sha(manifest)==frozen["manifest"],"run inputs changed")
    cases=read_cases(manifest)
    adapter=frozen["sources"]["adapter"]
    scores,runs={},{}
    for name,artifact in (("base",None),(arm,adapter)):
        scores[name],runs[name]=read_run(folder/name,cases,load(REFERENCE),artifact,manifest,meta)
    rows=[dict(q,outputs={name:table[k] for name,table in scores.items()}) for k,q in cases.items()]
    report=dict(scope=frozen["scope"],audit=sha(folder/"data/audit.json"),adapter=adapter,
                candidate=arm,runs=runs,grid_receipt=GRID_SHA,reader=sha(Path(__file__)),**summarize(rows,arm))
    archive(root/"scores",{"transfer.json":encode(report),"transfer.jsonl":lines(rows),
                           "triad.json":encode(triads(rows))},replay)
    print("Transfer",report["transfer_checks"])
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    cli.add_argument("--root",required=True,type=Path)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--score",action="store_true")
    mode.add_argument("--reload",action="store_true")
    mode.add_argument("--regression",action="store_true")
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    current=score(args.root,panel(args.root),args.replay or not args.score)
    if args.reload or args.regression:
        reload=reload_check(args.root,current,args.replay or args.regression)
        if args.regression:
            regression(args.root,reload,args.replay)
