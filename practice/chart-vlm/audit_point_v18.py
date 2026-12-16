"""Revisit v17's 12 high-range scenes with v18 adapters, without affecting selection."""
import argparse
from itertools import combinations
from pathlib import Path

from build_ratio_v14 import DAY, check, encode, lines, load, read, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive
from score_step_v17 import GAPS, SCENES, VIEWS, groups, results

V17 = DAY/"step-v17"
PIN = "f3ccfb97712b0fce22dfb731fc38073515f60cdf3a5e9685e57f6e3f33eec8ca"
HISTORY = ("local", "paired")
MODELS = HISTORY + ("difference", "point")


def movement(blocks, arm, flag):
    """Compare gap 10 to gap 9. Do not convert an invalid pair into zero movement."""
    steps, tens = {}, []
    for scene in SCENES:
        a,b = (blocks[scene,flag,g] for g in GAPS)
        moving = a["diff"]["moving"]
        stationary = "low" if moving=="high" else "high"
        row = {"moving_role":moving}
        for key,role in (("direct","diff"),("moving",moving),("stationary",stationary)):
            x,y = (t[role]["outputs"][arm]["raw"] for t in (a,b))
            row[key] = y["observed"]-x["observed"] if x["unit_correct"] and y["unit_correct"] else None
        steps[str(scene)] = row
        for t in (a,b):
            q = t["diff"]
            if q["outputs"][arm]["raw"]["observed"]==10:
                tens.append(q["case_id"])
    return dict(answered_10=len(tens),ten_ids=tens,signed_changes=steps)


def summarize(rows):
    blocks = groups(rows)
    arms,flags,comparisons = {},{},{}
    for arm in MODELS:
        arms[arm],flags[arm] = results(blocks,arm,"raw")
        for view,flag in VIEWS.items():
            arms[arm][view].update(movement(blocks,arm,flag))
    for a,b in combinations(MODELS,2):
        diff = {}
        for key,before in flags[a].items():
            after = flags[b][key]
            change = changes(before,after)
            change["net"] = change["gained"]-change["lost"]
            check(change["net"]==sum(after.values())-sum(before.values()),"unreconciled changes")
            diff[key] = change
        for view in VIEWS:
            old,new = (set(arms[k][view]["ten_ids"]) for k in (a,b))
            diff[view+"_answered_10"] = dict(entered=sorted(new-old),left=sorted(old-new),
                                               net=len(new)-len(old))
        comparisons[a+"_to_"+b] = diff
    return dict(arms=arms,comparisons=comparisons)


def reference():
    path = V17/"scores/probe.json"
    check(sha(path)==PIN and sha(REFERENCE)==REF_SHA,"reference drift")
    ref = load(path)
    manifest = V17/"data/probe.jsonl"
    dev = V17/"scores/dev.json"
    check(sha(manifest)==ref["manifest"] and sha(dev)==ref["dev"],"v17 input drift")
    return ref,manifest,load(dev)["adapters"]


def verify_history(ref,runs,summary):
    for arm in HISTORY:
        check(runs[arm]==ref["runs"][arm],"historical run drift")
        raw = summary["arms"][arm]
        for key,expected in ref["arms"][arm]["raw"].items():
            # The only added fields live inside the two view dictionaries.
            actual = {k:raw[key][k] for k in expected} if key in VIEWS else raw[key]
            check(actual==expected,"historical scores changed: "+arm+" "+key)


def seen(root,replay=False):
    from train_point_v18 import development
    dev = development(root,True)
    ref,manifest,old = reference()
    check(old["local"]==dev["adapters"]["local"],"changed v8 parent")
    adapters = {arm:old[arm] if arm in HISTORY else dev["adapters"][arm] for arm in MODELS}
    check(len({a["adapter_model.safetensors"] for a in adapters.values()})==len(MODELS),"duplicate adapters")
    cases = {q["case_id"]:q for q in read(manifest)}
    scores,layouts,runs = {},{},{}
    for arm in MODELS:
        folder = (V17/"probe" if arm in HISTORY else root/"post")/arm
        scores[arm],layouts[arm],runs[arm] = read_run(folder,cases,load(REFERENCE),adapters[arm],manifest)
        check(layouts[arm]==layouts["local"],"different input tokens")
    rows = [dict(q,outputs={arm:scores[arm][key] for arm in MODELS}) for key,q in cases.items()]
    summary = summarize(rows)
    verify_history(ref,runs,summary)
    report = dict(scope="Known v17 panel only. Raw strict scores. Counts of parsed 10 ignore the unit. "
                        "Signed changes are gap 10 minus gap 9, null without valid units. No selection.",
                  prior=PIN,manifest=sha(manifest),dev=sha(root/"scores/dev.json"),runs=runs,**summary)
    for row in rows:
        row["outputs"] = {arm:v["raw"] for arm,v in row["outputs"].items()}
    archive(root/"scores",{"seen.json":encode(report),"seen.jsonl":lines(rows)},replay)
    for arm,t in summary["arms"].items():
        for name in VIEWS:
            v = t[name]
            print(arm,name,"read",v["read"]["correct"],"moving exact",v["moving"]["exact"]["count"],
                  "moving delta",v["moving"]["delta"]["count"],"diff",v["diff"]["correct"],
                  "answered 10",v["answered_10"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    seen(args.root,args.replay)
