"""Match v27, v29 and v33 answers across already-used regression panels."""
import argparse
from pathlib import Path

from history_teacher_v29 import panel, V27
from score_stop_v7 import PANELS, compare
from transfer_layout_v19 import P, archive, check, encode, lines, load, sha

V29 = P/"results/2026-12-17/teacher-v29"


def aligned(root,name):
    pairs,raw = panel(root,name)
    receipt = load(root/"scores/regression.json")
    _,_,gaps = compare(*PANELS[name],root/"regression"/name,receipt["adapter"])
    check(lines(gaps)==(root/"scores"/(name+"-gaps.jsonl")).read_bytes(),"gap evidence changed")
    return pairs,raw,{r["case_id"]:r for r in gaps}


def summarize(part,arm):
    outcomes = [r[arm] for r in part]
    return dict(direct=sum(o["direct"]==r["expected"] and not o["unit_mismatch"]
                           for o,r in zip(outcomes,part,strict=True)),
                both_read=sum(o["both_read_exact"] for o in outcomes),
                wrong_after_exact_reads=sum(o["direct_wrong_both_read_exact"] for o in outcomes),
                calculated=sum(o["program_correct"] for o in outcomes),
                cancellation=sum(o["cancellation"] for o in outcomes))


def audit(root,replay):
    runs = dict(v27=V27,v29=V29,v33=root)
    report = dict(scope="Same prompts in earlier regressions. Descriptive only. No selection or score changes.",
                  script=sha(Path(__file__)),sources={m:sha(q/"scores/regression.json") for m,q in runs.items()},
                  panels={})
    rows = []
    for name in load(root/"scores/regression.json")["regression"]:
        bundles = {m:aligned(src,name) for m,src in runs.items()}
        current,raw,gaps = bundles["v33"]
        changes = {}
        for m in ("v27","v29"):
            before,preds,hist = bundles[m]
            check(list(hist)==list(gaps),"different question order")
            changed = []
            for b,a in zip(before,current,strict=True):
                k = b["case_id"]
                check(all(a[t]==b[t] for t in ("case_id","base","expected","expected_unit")) and
                      raw[k]["input_tokens"]==preds[k]["input_tokens"],"different prompt or reference")
                if raw[k]["output"]!=preds[k]["output"]:
                    old,new = [q["candidate"]["formatted"] for q in (b,a)]
                    changed.append(dict(case_id=k,before=old,after=new))
            changes[m] = dict(identical=80-len(changed),changed=changed)
        part = []
        for k,q in gaps.items():
            row = {field:v for field,v in q.items() if field!="candidate"}
            for m,(_,_,answers) in bundles.items():
                check(all(answers[k][field]==v for field,v in q.items() if field!="candidate"),
                      "different regression problem")
                row[m] = answers[k]["candidate"]
            part.append(row)
        rows.extend(part)
        block = report["panels"][name] = dict(v33_vs=changes)
        for labelled,key in ((False,"axis"),(True,"labels")):
            view = [q for q in part if q["labelled"]==labelled]
            check(len(view)==8,"view coverage")
            block[key] = {m:summarize(view,m) for m in ("base",*runs)}
            for m,dest in (("v27",V27),("v29",V29),("v33",root)):
                result = load(dest/"scores"/(name+".json"))["metrics"]
                for ref,scored in (("base","base"),(m,"candidate")):
                    values = result[scored]["formatted"]
                    count = values["axis_only_difference"]["strict_correct"]
                    if labelled:
                        count = values["difference"]["strict_correct"]-count
                    check(block[key][ref]["direct"]==count,"direct score mismatch")
    archive(root/"scores",{"history.json":encode(report),"history.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    for tag,group in audit(args.root,args.replay)["panels"].items():
        print(tag,group["axis"]["v33"],group["v33_vs"]["v29"]["identical"])
