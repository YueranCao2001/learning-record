"""Within-prompt change in strict accuracy and numerical error across 8 vs 10 intervals."""
import argparse
from pathlib import Path

from audit_residual_v25 import audit
from build_scale_v25 import MANIFEST, archive, check, encode, lines, load, read, scale, sha
from transfer_layout_v19 import REFERENCE, changes, read_cases, read_run

ARMS = ("base","residual")


def compare(part,arm):
    check(len(part)==len({q["case_id"] for q in part}) and part,"paired ids")
    flags,raw,errors = {},{},{}
    for view in ("old","new"):
        answers = [q[view][arm]["formatted"] for q in part]
        flags[view] = {q["case_id"]:x["status"]=="correct" for q,x in zip(part,answers,strict=True)}
        raw[view] = [x["observed"] for x in answers]
        distances = [abs(q["expected"]-x["observed"]) for q,x in zip(part,answers,strict=True)
                     if type(x["observed"])==int and x["unit_correct"]]
        errors[view] = dict(valid=len(distances),absolute_sum=sum(distances),
                            within_one=sum(d<=1 for d in distances))
    delta = changes(flags["old"],flags["new"])
    return dict(old=sum(flags["old"].values()),new=sum(flags["new"].values()),changes=delta,
                errors=errors,changed_numbers=sum(x!=y for x,y in zip(raw["old"],raw["new"],strict=True)))


def score(root,replay):
    before,after = scale(root)
    audit(root,True)
    old = {q["case_id"]:q for q in read(root/"scores/seen.jsonl")}
    path = root/"scale/data"/MANIFEST
    cases = read_cases(path)
    dev = load(root/"scores/dev.json")
    scores,runs = {},{}
    for k in ARMS:
        scores[k],sizes,runs[k] = read_run(root/"scale"/k,cases,load(REFERENCE),dev["adapters"].get(k),path)
        if k=="base":
            reference = sizes
        check(reference==sizes,"different prompt lengths")
        previous = read_cases(root/"post/residual/predictions.jsonl")
        check(all(sizes[q["case_id"]]==previous[q["original_case"]]["input_tokens"] for q in after),
              "prompt length drift")
    rows = []
    for q,z in zip(before,after,strict=True):
        check(q["case_id"]==z["original_case"] and
              all(q[k]==z[k] for k in ("expected","question","color","tick_step","values","unit","task")),
              "changed supervision")
        rows.append(dict(case_id=q["case_id"],paired=z["case_id"],expected=q["expected"],
                         tick_step=q["tick_step"],task=q["task"],unit=q["unit"],
                         old={k:old[q["case_id"]]["outputs"][k] for k in ARMS},
                         new={k:scores[k][z["case_id"]] for k in ARMS}))
    groups = {}
    for task in ("read","difference"):
        for step in (None,10,20):
            part = [q for q in rows if q["task"]==task and (not step or q["tick_step"]==step)]
            check(len(part)==(24 if step else 48),"unbalanced panel")
            groups[task+("_"+str(step) if step else "")] = {arm:compare(part,arm) for arm in ARMS}
    report = dict(scope="Post-decision sensitivity only. Same question, values, geometry and model. "
                        "Changing the axis maximum also changes grid spacing and point locations.",
                  runs=runs,script=sha(Path(__file__)),render=sha(path.parent/"audit.json"),
                  old=sha(root/"scores/seen.jsonl"),groups=groups)
    archive(root/"scores",{"scale.json":encode(report),"scale.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    for k,v in score(args.root,args.replay)["groups"].items():
        print(k,[(m,row["old"],row["new"],row["changed_numbers"]) for m,row in v.items()])
