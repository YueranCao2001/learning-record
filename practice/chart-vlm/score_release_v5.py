"""Single-candidate v5 holdout. Regenerate the verdict from synthetic chart evidence."""
import argparse
from pathlib import Path

from build_offset import encode
from build_short_contrast import check, sha, read, lines
from score_response_v4 import load, archive
from score_motion_v5 import PANEL, regression, compare
from score_independent import decision
from review_chart_gaps import flags


def preflight(root, disk=None, adapter=None):
    freeze = regression(root,True)
    check(freeze["may_open_fresh"], "holdout locked")
    data = load(PANEL/"input-freeze.json")
    if disk is not None:
        from build_fresh_v5 import isolation
        check(sha(disk/"input-freeze.json")==freeze["fresh"], "fresh snapshot")
        for label in ("data","rebuild"):
            d = disk/label/"holdout"
            check({f.relative_to(d).as_posix():sha(f) for f in d.rglob("*") if f.is_file()} ==
                  data["files_sha256"], "different renders")
        isolation(read(d/"combined.jsonl"),extra=read(root/"data/manifest.jsonl"))
        check(all(sha(adapter/f)==v for f,v in freeze["adapter"].items()), "unfrozen model")
    return dict(training=sha(root/"data/manifest.jsonl"), freeze=sha(root/"scores/freeze.json"),
                panel=freeze["fresh"], adapter=freeze["adapter"], code=sha(Path(__file__)))


def identical(streams):
    check(len(streams)==3 and all(len(r)==80 for r in streams), "80 required")
    drift=[]
    for x,y,z in zip(*streams,strict=True):
        check(all(x[f]==y[f]==z[f] for f in ("case_id","image_grid_thw","input_tokens")), "input mismatch")
        if y["output"]!=z["output"] or y["generated_tokens"]!=z["generated_tokens"]:
            drift.append(y["case_id"])
    return dict(identical=80-len(drift),changed=drift)


def evaluate(root,replay):
    path = root/"independent"
    prior = preflight(root)
    check((path/"before.json").read_bytes()==encode(prior), "preflight changed")
    data = PANEL/"data/holdout"
    report, paired, gaps = compare(data,path/"base",path/"candidate",prior["adapter"])
    compare(data,path/"base",path/"repeat",prior["adapter"])
    names = ("base","candidate","repeat")
    streams = [read(path/n/"predictions.jsonl") for n in names]
    reload = identical(streams)
    verdict = decision(report["original"],report["additional"],reload["identical"])
    review = flags(streams[1],16)
    errors = {q["case_id"] for q in paired if q["candidate"]["raw"]["status"]!="correct"}
    alerts = {r["case_id"] for r in review if r["needs_review"]}
    ids = {q["case_id"] for q in gaps}
    check(ids=={r["case_id"] for r in review}, "incorrect review coverage")
    workload = dict(caught=sorted(alerts & errors), missed=sorted((errors & ids)-alerts),
                    false_alarms=sorted(alerts-errors))
    report.update(preflight=prior,reload=reload,decision=verdict,review_only=workload,
                  evidence={n:{f:sha(path/n/f) for f in ("run-receipt.json","predictions.jsonl")} for n in names})
    archive(path, {"decision.json":encode(report),"paired.jsonl":lines(paired),"gaps.jsonl":lines(gaps),
                   "review.jsonl":lines(review)}, replay)
    print(verdict, reload)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.data and args.adapter:
        before=preflight(args.root,args.data,args.adapter)
        archive(args.root/"independent",{"before.json":encode(before)},False)
    else:
        evaluate(args.root,args.replay)
