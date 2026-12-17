"""Compare frozen v27 and v29 full generations on every completed regression panel."""
import argparse
from pathlib import Path

from score_stop_v7 import PANELS, compare, regression_ok
from train_teacher_v29 import V27
from transfer_layout_v19 import archive, check, encode, lines, load, read_cases, sha


def panel(root,name):
    info = load(root/"scores/regression.json")
    folder = root/"regression"/name
    summary,paired,_ = compare(*PANELS[name],folder,info["adapter"])
    check(encode(summary)==(root/"scores"/(name+".json")).read_bytes() and
          lines(paired)==(root/"scores"/(name+".jsonl")).read_bytes() and
          regression_ok(summary) is info["regression"][name],"regression drift")
    raw = read_cases(folder/"predictions.jsonl")
    check(list(raw)==[q["case_id"] for q in paired] and len(raw)==80,"case identity")
    return paired,raw


def review(root,replay):
    status = load(root/"scores/regression.json")
    report = dict(scope="Historical diagnostics only. No selection among arms or revisions.",
                  script=sha(Path(__file__)),parent=sha(V27/"scores/regression.json"),
                  candidate=sha(root/"scores/regression.json"),panels={})
    for name in status["regression"]:
        old,a = panel(V27,name)
        new,b = panel(root,name)
        changes = []
        for x,y in zip(old,new,strict=True):
            key = x["case_id"]
            check(all(x[k]==y[k] for k in ("case_id","expected","expected_unit","base")) and
                  a[key]["input_tokens"]==b[key]["input_tokens"],"unmatched questions")
            before,after = (r["candidate"]["formatted"] for r in (x,y))
            if a[key]["output"]!=b[key]["output"]:
                changes.append(dict(case_id=key,expected=x["expected"],before=before,after=after))
            else:
                check(before==after,"same text scored differently")
        report["panels"][name] = dict(n=len(old),unchanged_text=len(old)-len(changes),changed=changes,
            gained=sum(q["before"]["status"]!="correct" and q["after"]["status"]=="correct" for q in changes),
            lost=sum(q["before"]["status"]=="correct" and q["after"]["status"]!="correct" for q in changes))
    archive(root/"scores",{"history.json":encode(report)},replay)
    return report


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    arg.add_argument("--root",required=True,type=Path)
    arg.add_argument("--replay",action="store_true")
    args = arg.parse_args()
    for key,part in review(args.root,args.replay)["panels"].items():
        print(key,part["unchanged_text"],part["gained"],part["lost"])
