"""Describe rejected answers and earlier checks without running inference or changing gates."""
from pathlib import Path
import json
from compare_sprint_v54 import common_outputs

DAY = Path(__file__).resolve().parent / "results/2026-12-21"
CURRENT = DAY/"optics-v62"
REFERENCE = DAY/"contrast-v48"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def paired_answers(root, reference, panel):
    left,right=(q/"regression"/panel for q in (reference,root))
    result=common_outputs(left,right)
    first,second=(rows(q/"scores"/(panel+".jsonl")) for q in (reference,root))
    changes=[]
    for a,b in zip(first,second,strict=True):
        if any(a[k]!=b[k] for k in ("case_id","expected","expected_unit","base")):
            raise ValueError("unmatched reference: "+a["case_id"])
        if a["case_id"] not in result["changed"]:
            continue
        x,y=(p["candidate"]["formatted"] for p in (a,b))
        changes.append(dict(case=a["case_id"],expected=[a["expected"],a["expected_unit"]],
                            before=[x["observed"],x["observed_unit"],x["status"]],
                            after=[y["observed"],y["observed_unit"],y["status"]]))
    if len(changes)!=len(result["changed"]):
        raise ValueError("missing raw answer")
    return dict(same=result["same"],changes=changes)


def four_audit(root):
    tasks=[q for q in rows(root/"scores/transfer.jsonl") if q["task"]=="difference"]
    if len(tasks)!=96 or len({q["case_id"] for q in tasks})!=96:
        raise ValueError("incomplete comparison")
    name=root.name.split("-")[0]
    result={"expected_four":sum(q["expected"]==4 for q in tasks)}
    for arm in ("base",name):
        items=[q for q in tasks if q["outputs"][arm]["formatted"]["observed"]==4]
        result[arm]=dict(predicted=len(items),correct=sum(q["expected"]==4 for q in items),
                         lost_to_four=[q["case_id"] for q in items if q["expected"]!=4 and
                                       q["outputs"]["base"]["formatted"]["status"]=="correct"])
    return result


if __name__=="__main__":
    for folder in (DAY/"endpoints-v61",CURRENT):
        print(folder.name,four_audit(folder))
    for panel in ("v3","v4","v5"):
        if (CURRENT/"scores"/(panel+".jsonl")).exists():
            print(panel,"against v48",paired_answers(CURRENT,REFERENCE,panel))
            if panel=="v3":
                print(panel,"against v57",paired_answers(CURRENT,DAY/"replay-v57",panel))
