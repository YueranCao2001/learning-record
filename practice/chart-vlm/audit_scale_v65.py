"""Describe reading errors after scoring. No rounding, substitution or change to the release gates."""
import json
from statistics import mean
from score_binding_v55 import DAY, check, read, load, sha

ROOT = DAY/"repair-v65"


def subgroup(questions, tick, arm, labels):
    subset = [r for r in questions if r["tick_step"]==tick and r["value_labels"] is labels]
    answers = [r["outputs"][arm]["formatted"] for r in subset]
    check(len(subset)==24 and len({r["case_id"] for r in subset})==24, "incomplete stratum")
    check(all(type(a["observed"]) is int for a in answers), "non-integer answer, error undefined")
    errors = [a["observed"]-r["expected"] for a,r in zip(answers,subset,strict=True)]
    correct = sum(a["status"]=="correct" for a in answers)
    return dict(correct=correct,under=sum(e<0 for e in errors),over=sum(e>0 for e in errors),
                equal=sum(e==0 for e in errors),mean_abs=round(mean(map(abs,errors)),3),
                ticks=round(mean(map(abs,errors))/tick,3))


def summary(root=ROOT):
    arm = root.name.split("-")[0]
    report = load(root/"scores/transfer.json")
    check(report["audit"]==sha(root/"transfer/data/audit.json"),"wrong audit")
    raw = read(root/"transfer/data/combined.jsonl")
    graded = read(root/"scores/transfer.jsonl")
    check(len(raw)==192 and all({k:v for k,v in a.items() if k!="outputs"}==b
                                for a,b in zip(graded,raw,strict=True)), "manifest and scores differ")
    reads = [q for q in graded if q["task"]=="read"]
    groups = {}
    for q in reads:
        key = (q["scene"],q["role"])
        group = groups.setdefault(key,{})
        check(q["value_labels"] not in group, "duplicate read")
        group[q["value_labels"]] = q
    check(len(groups)==48, "missing reads")
    for pair in groups.values():
        check(set(pair)=={True,False} and all(pair[False][field]==pair[True][field] for field in
              ("tick_step","values","expected","unit","question","read_label")), "not a matched read")
    train = read(root/"data/manifest.jsonl")
    result = {}
    for tick in (10,20):
        source = [r["expected"] for r in train
                  if r["tick_step"]==tick and r["task"]=="read" and not r["value_labels"]]
        target = [r["expected"] for r in reads if r["tick_step"]==tick and not r["value_labels"]]
        result[tick] = dict(train=[min(source),max(source)],target=[min(target),max(target)],
                            above_train=sum(v>max(source) for v in target),
                            plain={k:subgroup(reads,tick,k,False) for k in ("base",arm)},
                            marked={k:subgroup(reads,tick,k,True) for k in ("base",arm)})
    for k in ("base",arm):
        hits = sum(t[labels][k]["correct"] for t in result.values() for labels in ("plain","marked"))
        check(hits==report["metrics"]["probes"]["formatted"]["correct"][k],"different read count")
    return result


if __name__ == "__main__":
    print(json.dumps(summary(),indent=2))
