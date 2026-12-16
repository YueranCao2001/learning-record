"""Score each triple separately. Two adjacent observations share their middle image."""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from build_halfstep_v8 import verify
from build_offset import encode
from build_short_contrast import check, lines, sha
from score_dev import read_cases
from score_difference_v2 import diagnose
from score_follow_v4 import verify_inputs
from score_mask_v6 import DAY, P, archive, load
from score_transfer_v6 import parse

PLAN = P/"halfstep-plan-v8.json"
PIN = "baca3ed12af4255e15a0f5ea041558ec9f923549e88bc677454b267424d349ab"
DATA = DAY/"panel-v8/data"
CONTROLS = {"full":DAY/"mask-v6/train/full","spread":DAY/"spread-v7/train/spread"}


def setup():
    check(sha(PLAN)==PIN, "wrong protocol")
    plan = load(PLAN)
    check(sha(DATA/"audit.json")==plan["panel"] and verify(DATA)["files"]["combined.jsonl"]==plan["combined"],
          "wrong panel")
    records = {}
    for arm,folder in CONTROLS.items():
        receipt = folder/"train-receipt.json"
        check(sha(receipt)==plan["models"][arm], "different checkpoint")
        records[arm] = load(receipt)
    for key in ("parameter_sha256_before","steps","seed","optimizer","execution","target","lora","trainer_sha256"):
        check(records["full"][key]==records["spread"][key],"unmatched control "+key)
    return plan,records


def trajectory(values,truth):
    check(len(values)==len(truth)==3 and truth[1]-truth[0]==truth[2]-truth[1]==1, "step size")
    correct = [v==t for v,t in zip(values,truth)]
    change = [b-a if type(a) is type(b) is int else None for a,b in zip(values,values[1:])]
    hit = [x==1 for x in change]
    return dict(values=values,truth=truth,correct=sum(correct),all_correct=all(correct),deltas=change,
                moved_one=sum(hit),both_correct=sum(x and y for x,y in zip(correct,correct[1:])),
                both_moved_one=all(hit),unchanged=change.count(0),invalid=change.count(None))


def blocks(cases,scores):
    mapping = defaultdict(list)
    for key,case in cases.items():
        mapping[case["block"]].append(key)
        scores[key]["diagnosis"] = diagnose(key,case,scores)
    result = []
    for name,ids in mapping.items():
        rows = [cases[k] for k in ids]
        first = rows[0]
        hi,lo = first["indices"]
        check([r["offset"] for r in rows]==[-1,0,1],"wrong order")
        for r in rows:
            check(all(r[k]==first[k] for k in ("question","color","tick_step","chart_type","indices",
                      "unit","value_labels","lower_tick","source_group")), "scene drift")
            check(all(r["values"][i]==v for i,v in enumerate(first["values"]) if i!=hi),"non-target changed")
            check(r["values"][hi]-r["values"][lo]==r["expected"]==r["tick_step"]//2+r["offset"],"bad series")
        def visible(suffix):
            observations = [scores[k+suffix]["formatted"] for k in ids]
            return [r["observed"] if r["unit_correct"] and type(r["observed"]) is int else None
                    for r in observations]
        direct = trajectory(visible(""),[r["expected"] for r in rows])
        high = trajectory(visible("-high"),[r["values"][hi] for r in rows])
        low = visible("-low")
        result.append(dict(block=name,ids=ids,labels=first["value_labels"],chart=first["chart_type"],
                           step=first["tick_step"],lower_tick=first["lower_tick"],direct=direct,high=high,
                           low=low,expected_low=first["values"][lo],low_correct=low.count(first["values"][lo]),
                           low_stable=None not in low and len(set(low))==1,
                           both_read=sum(scores[k]["diagnosis"]["both_read_exact"] for k in ids),
                           missed_despite_reads=sum(scores[k]["diagnosis"]["direct_wrong_both_read_exact"] for k in ids),
                           program=sum(scores[k]["diagnosis"]["program_correct"] for k in ids),
                           cancellation=sum(scores[k]["diagnosis"]["cancellation"] for k in ids)))
    return result


def summarize(rows):
    def counts(task):
        return {f:sum(r[task][f] for r in rows) for f in
                ("correct","all_correct","both_correct","moved_one","unchanged","both_moved_one","invalid")}
    return dict(triples=len(rows),images=3*len(rows),transitions=2*len(rows),
                direct=counts("direct"),high=counts("high"),
                **{f:sum(r[f] for r in rows) for f in
                   ("low_correct","low_stable","both_read","missed_despite_reads","program","cancellation")})


def slices(rows):
    result = {"all":summarize(rows)}
    for name,field,choices in (("step","step",(10,20)),("chart","chart",("bar","line")),
                               ("lower","lower_tick",("on","off")),("labels","labels",(False,True))):
        for value in choices:
            selected = [r for r in rows if r[field]==value]
            check(len(selected)==8,"unbalanced groups")
            result[name+"_"+str(value)] = summarize(selected)
            if name=="step":
                for label,flag in (("axis",False),("labeled",True)):
                    result[f"{value}_{label}"] = summarize([r for r in selected if r["labels"]==flag])
    return result


def assess(folder,artifact,cases,probes,baseline,digest):
    args = SimpleNamespace(manifest=DATA/"manifest.jsonl",protocol=P/"release-protocol-v1.json",
                           base=baseline,candidate=folder)
    if artifact is not None:
        info = verify_inputs(args,DATA/"probes.jsonl",144)
        check(info["combined_manifest_sha256"]==digest and info["adapter_sha256"]==artifact,"wrong input or weights")
    pred = read_cases(folder/"predictions.jsonl")
    signature = [(k,r["input_tokens"],r["image_grid_thw"]) for k,r in pred.items()]
    scores = parse(cases|probes,pred)
    groups = blocks(cases,scores)
    ref = dict(receipt=sha(folder/"run-receipt.json"),predictions=sha(folder/"predictions.jsonl"))
    return groups,slices(groups),signature,ref


def run(root,replay):
    plan,controls = setup()
    main,probes = [read_cases(DATA/f) for f in ("manifest.jsonl","probes.jsonl")]
    tables,totals,evidence = {},{},{}
    for key in ("base","full","spread"):
        adapter = None if key=="base" else controls[key]["artifact_sha256"]
        tab,summary,signature,refs = assess(root/"runs"/key,adapter,main,probes,root/"runs/base",plan["combined"])
        if key=="base":
            original = signature
        check(signature==original,"token or grid change")
        tables[key],totals[key],evidence[key] = tab,summary,refs
        d = summary["all"]
        print(key,d["direct"],"high",d["high"]["correct"],"low",d["low_correct"])
    tick = totals["spread"]["step_20"]
    trigger = tick["direct"]["all_correct"] < tick["triples"]
    report = dict(scope="Historical diagnosis only. Not an enrollment or release gate.",
                  protocol=PIN,metrics=totals,evidence=evidence,run_one_training_control=trigger)
    output = {"diagnosis.json":encode(report)}
    for key,rows in tables.items():
        output[key+".jsonl"] = lines(rows)
    archive(root/"scores",output,replay)
    print("Run one training control",trigger)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(args.root,args.replay)
