"""Post-decision rehearsal check. Never re-rank models or fix their original answers."""
import argparse
from pathlib import Path

from build_dual_v15 import check, encode, lines, read, sha, load
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import MODELS
from score_prompt_v10 import read_run
from train_dual_v15 import V3, development, inputs, archive


def questions(arms):
    original = arms["dual"]
    versions = {r["question"] for r in read(V3/"data/dev/manifest.jsonl") if r["task"]=="highest"}
    check(len(versions)==1, "ambiguous maximum question")
    prompt = versions.pop()
    alt = [dict(c,case_id=c["case_id"]+"-wording",question=prompt)
           for c in original if c["task"]=="highest"]
    check(len(original)==48 and len(alt)==8 and len(set(c["case_id"] for c in original+alt))==56,
          "unexpected tasks")
    return original+alt


def summarize(rows):
    parts = {}
    for arm in MODELS:
        def counts(items):
            outs = [r["outputs"][arm] for r in items]
            return dict(n=len(items), correct=sum(o["status"]=="correct" for o in outs),
                        valid=sum(not o["status"].startswith("invalid_") for o in outs),
                        bare_expected=sum(o["bare_expected"] for o in outs))

        def count_by(indices):
            return counts([rows[i] for i in indices])

        check(len(rows)==56,"missing answers")
        both, neither, only_old, only_alt = [],[],[],[]
        for i in range(0,24,2):
            x,y = rows[i:i+2]
            check(x["image_sha256"]==y["image_sha256"] and {x["expected"],y["expected"]}=={9,10}
                  and x["repeat_target"]!=y["repeat_target"],"unpaired queries")
            first,other = (x,y) if x["repeat_target"] else (y,x)
            a,b = (q["outputs"][arm]["status"]=="correct" for q in (first,other))
            (neither,only_old,only_alt,both)[a+2*b].append(i//2+1)
        flips = dict(gained=[],lost=[])
        for a,b in zip(rows[40:48],rows[48:],strict=True):
            check(a["image_sha256"]==b["image_sha256"] and a["task"]==b["task"]=="highest"
                  and a["expected"]==b["expected"] and a["question"]!=b["question"],"unpaired wording")
            start,end = (r["outputs"][arm]["status"]=="correct" for r in (a,b))
            if start!=end:
                flips["gained" if end else "lost"].append(a["case_id"])
        parts[arm] = dict(both=both,neither=neither,only_repeat=only_old,only_alternative=only_alt,
                          numeric_pair=counts(rows[:24]),
                          repeat_queries=counts([r for r in rows[:24] if r["repeat_target"]]),
                          alternate_queries=counts([r for r in rows[:24] if not r["repeat_target"]]),
                          nine=counts([r for r in rows[:24] if r["expected"]==9]),
                          ten=counts([r for r in rows[:24] if r["expected"]==10]),
                          labelled_difference=count_by(range(24,32)),read=count_by(range(32,40)),
                          highest=count_by(range(40,48)),reworded=count_by(range(48,56)),changes=flips)
    return parts


def order_check(root,arms):
    logs = [load(root/"train"/k/"train-receipt.json")["step_logs"] for k in ("repeat","dual")]
    paired = list(zip(*logs,strict=True))
    changed = {x["case_id"] for x,y in zip(arms["repeat"],arms["dual"],strict=True) if x!=y}
    first = next(x["step"] for x,y in paired if x["case_id"] in changed)
    return dict(first_different_step=first,identical_logs_before=all(x==y for x,y in paired[:first-1]),
                active_steps=[x["step"] for x,y in paired if x["case_id"] in changed])


def run(root,prepare=False,replay=False):
    dev = development(root,True)
    _,arms,_ = inputs(root,not replay)
    qs = questions(arms)
    path = root/"data/revisit.jsonl"
    archive(path.parent,{path.name:lines(qs)},not prepare)
    if prepare:
        return
    check(sha(REFERENCE)==REF_SHA,"reference drift")
    cases = {c["case_id"]:c for c in qs}
    runs,outputs,layouts = {},{},{}
    for name in MODELS:
        folder = root/"revisit"/name
        paired,layouts[name],runs[name] = read_run(folder,cases,load(REFERENCE),dev["adapters"][name],path)
        check(layouts[name]==layouts["local"],"input size mismatch")
        originals = {r["case_id"]:r["output"] for r in read(folder/"predictions.jsonl")}
        outputs[name] = {key:dict(x["raw"],bare_expected=cases[key]["task"]=="highest" and
                                  originals[key].strip()==cases[key]["expected"]) for key,x in paired.items()}
    seen = {(r["image_sha256"],r["question"]) for r in arms["repeat"][:24]}
    rows = []
    for q in qs:
        row = {k:q[k] for k in ("case_id","image_sha256","task","expected","question","value_labels","unit")}
        row["repeat_target"] = (q["image_sha256"],q["question"]) in seen
        row["outputs"] = {k:outputs[k][q["case_id"]] for k in MODELS}
        rows.append(row)
    report = dict(scope="Seen training images and one diagnostic wording. Raw only.",
                  dev=sha(root/"scores/dev.json"),manifest=sha(path),runs=runs,
                  order=order_check(root,arms),arms=summarize(rows))
    archive(root/"scores",{"revisit.json":encode(report),"revisit.jsonl":lines(rows)},replay)
    for name,part in report["arms"].items():
        print(name,part["both"],part["highest"],part["reworded"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(args.root,args.prepare,args.replay)
