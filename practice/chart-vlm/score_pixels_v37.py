"""Matched within-canvas comparison. No input to any release condition."""
import argparse
from pathlib import Path

from pair_pixels_v37 import ARMS, build, v, read_cases, parse


def compare(cases, scores):
    result = {}
    for task in ("read","difference"):
        keys = [k for k,c in cases.items() if c["arm"] == "coarse" and c["task"] == task]
        v.check(len(keys)==24, "missing stratum")
        totals = {a:0 for a in ARMS}
        gained, lost, different = [], [], []
        for key in keys:
            original = cases[key]["original"]
            left,right = (scores[original+"-"+a]["formatted"] for a in ARMS)
            before,after = left["status"]=="correct", right["status"]=="correct"
            totals["coarse"] += before
            totals["fine"] += after
            if after and not before:
                gained.append(original)
            if before and not after:
                lost.append(original)
            if left["observed"] != right["observed"]:
                different.append(original)
        result[task] = dict(n=len(keys),correct=totals,gained=gained,lost=lost,changed=different)
    return result


def run(root, replay):
    manifest = build(root,None)
    cases = read_cases(manifest)
    folder = root/"pixel-pair"
    summary, layouts, records = {}, {}, {}
    for name in ("base","splice"):
        ref = v.load(root/"transfer"/name/"run-receipt.json")
        receipt = folder/name/"run-receipt.json"
        rec = v.load(receipt)
        for k in ("model_id","revision","weight_sha256","runner_sha256","model_config",
                  "software","generation","adapter_sha256"):
            v.check(rec.get(k) == ref.get(k), "unexpected setting: "+k)
        v.check(v.sha(v.P/"run_baseline.py") == rec["runner_sha256"], "runner changed")
        v.check(rec["manifest_sha256"]==v.sha(manifest) and rec["cases"]==len(cases), "wrong inputs")
        output = folder/name/"predictions.jsonl"
        preds = read_cases(output)
        for k,row in preds.items():
            v.check(row["image_grid_thw"] == [1,48,48], "wrong visual grid")
            v.check(type(row["input_tokens"]) is int and row["input_tokens"]>0
                    and type(row["generated_tokens"]) is int
                    and 1<=row["generated_tokens"]<=rec["generation"]["max_new_tokens"], "token count")
            layouts.setdefault(cases[k]["original"],set()).add(row["input_tokens"])
        scores = parse(cases,preds)
        records[name] = scores
        summary[name] = dict(receipt=v.sha(receipt),predictions=v.sha(output),**compare(cases,scores))
    v.check(len(layouts)==48 and all(len(a)==1 for a in layouts.values()),"unmatched layout")
    table = [dict(case_id=k,expected=c["expected"],task=c["task"],arm=c["arm"],
                  outputs={m:r[k] for m,r in records.items()}) for k,c in cases.items()]
    result = dict(scope="Post-hoc on reused v37 scenes 9-16, never a release gate.",
                  manifest=v.sha(manifest), models=summary)
    v.archive(root/"scores", {"pixel-pair.json":v.encode(result),"pixel-pair.jsonl":v.lines(table)}, replay)
    for name,r in summary.items():
        print(name,[(k,r[k]["correct"],len(r[k]["changed"])) for k in ("read","difference")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args=parser.parse_args()
    run(args.root,args.replay)
