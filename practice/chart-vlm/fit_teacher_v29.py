"""v29 training-set fit. Keep online optimizer logs separate from fixed-model generation."""
import argparse
from collections import Counter
from math import fsum, isfinite
from pathlib import Path

from transfer_layout_v19 import (
    REFERENCE, REF_SHA, archive, changes, check, encode, lines, load, read_cases, read_run, sha,
)

ARMS = ("parent","plain","align")
TRIALS = ARMS[1:]


def classify(expected, answer):
    value = answer["observed"]
    valid = type(value) is int and answer["unit_correct"] is True
    check((answer["status"]=="correct")==bool(valid and value==expected), "strict score mismatch")
    if not valid:
        return dict(kind="invalid_or_wrong_unit",error=None)
    if value==expected:
        kind = "correct"
    elif str(value)[0]!=str(expected)[0]:
        kind = "first_digit"
    else:
        kind = "later_digit"
    return dict(kind=kind,error=value-expected)


def fixed(rows):
    check(rows and len({q["case_id"] for q in rows})==len(rows), "missing or duplicate case")
    models, flags = {}, {}
    for name in ARMS:
        info = {q["case_id"]:classify(q["expected"],q["outputs"][name]["formatted"]) for q in rows}
        flags[name] = {key:x["kind"]=="correct" for key,x in info.items()}
        kinds = Counter(x["kind"] for x in info.values())
        hist = Counter(x["error"] for x in info.values() if x["error"] is not None)
        models[name] = {k:kinds[k] for k in ("correct","first_digit","later_digit","invalid_or_wrong_unit")}
        models[name]["signed_error"] = {str(k):n for k,n in sorted(hist.items())}
    comparisons = {}
    for a,b in (("parent","plain"),("parent","align"),TRIALS):
        moves = changes(flags[a],flags[b])
        moves["net"] = moves["gained"]-moves["lost"]
        comparisons[a+"_to_"+b] = moves
    return dict(n=len(rows),models=models,comparisons=comparisons)


def steps(records,ids,eligible):
    """Join by the shuffled training order, never by the manifest index."""
    check(len(ids)==len(set(ids))==48 and set(eligible)<=set(ids), "expected 48 distinct training ids")
    paired = {}
    for name in TRIALS:
        run = records[name]
        check(len(run["alignment"])==len(run["step_logs"])==48, "step count")
        for i,(a,b) in enumerate(zip(run["alignment"],run["step_logs"],strict=True),1):
            k = b["case_id"]
            check(k==a["case_id"] and b["step"]==i, "unmatched training logs")
            check(("distance" in a)==(k in eligible) and a["active"] is (name=="align" and k in eligible),
                  "teacher coverage")
            item = paired.setdefault(k,dict(step=i,case_id=k))
            check(item["step"]==i and name not in item, "training order drift")
            sample = dict(ce=a["ce"],gradient=b["gradient_norm_before_clip"],distance=a.get("distance"))
            check(all(isfinite(v) and v>=0 for v in sample.values() if v is not None)
                  and (k not in eligible or sample["distance"] is not None), "invalid training log")
            item[name] = sample
    check(paired.keys()==set(ids), "missing training case")
    for item in paired.values():
        if item["case_id"] in eligible:
            item["distance_delta"] = item["align"]["distance"]-item["plain"]["distance"]
    return paired


def mean(values):
    return fsum(values)/len(values) if values else None


def block(part):
    models = {}
    for name in TRIALS:
        gradients = [r[name]["gradient"] for r in part]
        models[name] = dict(mean_ce=mean([r[name]["ce"] for r in part]),
                            mean_distance=mean([r[name]["distance"] for r in part if "distance_delta" in r]),
                            mean_gradient=mean(gradients),max_gradient=max(gradients),
                            above_clip=sum(x>1.0 for x in gradients))
    delta = [r["distance_delta"] for r in part if "distance_delta" in r]
    paired = dict(n=len(delta),mean_delta=mean(delta),lower=sum(x<0 for x in delta),
                  same=delta.count(0),higher=sum(x>0 for x in delta))
    return dict(first=part[0]["step"],last=part[-1]["step"],n=len(part),
                models=models,paired_distance=paired)


def online(paired):
    items = sorted(paired.values(),key=lambda r:r["step"])
    return dict(epoch=block(items),blocks=[block(items[i:i+12]) for i in range(0,len(items),12)])


def fit(root,replay):
    from train_teacher_v29 import development

    dev = development(root,True)
    folder = root/"scores"
    pre = load(folder/"screen.json")
    manifest = root/"data/manifest.jsonl"
    cases = read_cases(manifest)
    adapters = dev["adapters"]
    check(dev["candidate"]=="align" and set(adapters)==set(ARMS) and adapters["parent"]==pre["parent"]
          and len({v["adapter_model.safetensors"] for v in adapters.values()})==3, "adapter drift")
    check(sha(REFERENCE)==REF_SHA and encode(dev)==(folder/"dev.json").read_bytes()
          and sha(manifest)==pre["manifest"] and len(cases)==48, "fit input drift")
    scores,runs,records = {},{},{}
    for name in ARMS:
        path = root/"pre/visual" if name=="parent" else root/"fit"/name
        scores[name],layout,runs[name] = read_run(path,cases,load(REFERENCE),adapters[name],manifest)
        if name=="parent":
            check(runs[name]==pre["runs"]["visual"], "parent run drift")
            reference = layout
        else:
            receipt = root/"train"/name/"train-receipt.json"
            records[name] = load(receipt)
            check(sha(receipt)==dev["receipts"][name] and records[name]["artifact_sha256"]==adapters[name]
                  and records[name]["manifest_sha256"]==pre["manifest"], "training receipt drift")
        check(layout==reference and list(scores[name])==list(cases), "unmatched fit prompts")
    paired = steps(records,list(cases),set(pre["eligible"]))
    rows = [dict(q,online=paired[k],outputs={m:scores[m][k] for m in ARMS}) for k,q in cases.items()]
    report = dict(scope="Training set only. No selection or release decision.",
                  definitions="Fixed: formatted direct integer and unit. Error is observed minus expected. "
                              "First digit includes a sign mismatch. Later includes length changes with "
                              "the same first digit. Online: pre-update step means, gradients before "
                              "clipping at 1. Cosine distance is measured only on eligible examples. "
                              "Paired delta is align minus plain on the same step.",
                  script=sha(Path(__file__)),manifest=sha(manifest),dev=sha(folder/"dev.json"),
                  screen=sha(folder/"screen.json"),receipts=dev["receipts"],runs=runs,
                  fixed=fixed(rows),online=online(paired))
    archive(folder,{"fit.json":encode(report),"fit.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = fit(args.root,args.replay)
    print("Training hits",{m:v["correct"] for m,v in report["fixed"]["models"].items()})
    print("Online paired distances",report["online"]["epoch"]["paired_distance"])
