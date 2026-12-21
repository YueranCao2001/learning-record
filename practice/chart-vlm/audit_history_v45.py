"""Recompute six archived v5 regressions. Never runs a new model or selects a candidate."""
import argparse
from pathlib import Path

from score_stop_v7 import PANELS, compare, regression_ok
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

TRIALS = ("17/digit-v27", "17/teacher-v29", "17/borrow-v33",
          "18/paired-v34", "18/ruler-v35", "18/balance-v36")


def summarize(rows,names):
    check(len(rows)==8 and len({q["case_id"] for q in rows})==8,"incomplete historical slice")
    check(len(set(names))==len(names)>0,"duplicate candidate")
    totals={k:0 for k in ["base",*names]}
    common,common_miss,losses,union=[],[],[],[]
    for row in rows:
        values=row["answers"]
        check(set(values)==set(totals),"cohort mismatch")
        right={k for k,v in values.items() if v["correct"]}
        for k in right:
            totals[k]+=1
        if len({(values[k]["observed"],values[k]["unit"]) for k in names})==1:
            common.append(row["case_id"])
        if right.intersection(names):
            union.append(row["case_id"])
        else:
            common_miss.append(row["case_id"])
            if "base" in right:
                losses.append(row["case_id"])
    return dict(correct=totals,unanimous=common,all_wrong=common_miss,
                base_only=losses,any_candidate_correct=union)


def audit(root,replay):
    data,baseline=PANELS["v5"]
    panel={q["case_id"]:q for q in read(data/"manifest.jsonl")
           if q["task"]=="difference" and not q["value_labels"]}
    records={k:dict(case_id=k,expected=q["expected"],unit=q["unit"],answers={})
             for k,q in panel.items()}
    catalog={}
    for key in TRIALS:
        folder=P/"results"/("2026-12-"+key)
        name=folder.name
        scores=folder/"scores"
        report=load(scores/"v5.json")
        adapter=report["verified"]["adapter_sha256"]
        check(load(scores/"transfer.json")["adapter"]==adapter,"changed adapter")
        repeated,paired,_=compare(data,baseline,folder/"regression/v5",adapter)
        check(repeated==report and paired==read(scores/"v5.jsonl"),"v5 replay mismatch")
        catalog[name]=dict(weights=adapter["adapter_model.safetensors"],passed=regression_ok(repeated),
                           report=sha(scores/"v5.json"),predictions=sha(folder/"regression/v5/predictions.jsonl"))
        for row in paired:
            k=row["case_id"]
            if k not in records:
                continue
            answers=records[k]["answers"]
            for field,label in (("base","base"),("candidate",name)):
                m=row[field]["formatted"]
                result=dict(observed=m["observed"],unit=m["observed_unit"],correct=m["status"]=="correct",
                            both_read=row[field]["diagnosis"]["both_read_exact"])
                check(answers.setdefault(label,result)==result,"baseline mismatch")
        for field,label in (("base","base"),("candidate",name)):
            total=sum(r["answers"][label]["correct"] for r in records.values())
            check(total==report["metrics"][field]["formatted"]["axis_only_difference"]["strict_correct"],
                  "slice differs from formal scoring")
    check(len({m["weights"] for m in catalog.values()})==len(TRIALS),"duplicated weights")
    rows=list(records.values())
    result=dict(scope="Previously seen v5 regressions only. No v43-v45 inference or new eligibility.",
                main=sha(data/"manifest.jsonl"),probes=sha(data/"probes.jsonl"),program=sha(Path(__file__)),
                trials=catalog,**summarize(rows,list(catalog)))
    archive(root/"history",{"slice.jsonl":lines(rows),"summary.json":encode(result)},replay)
    print(result["correct"],"same",len(result["unanimous"]),"base only",result["base_only"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    audit(args.root,args.replay)
