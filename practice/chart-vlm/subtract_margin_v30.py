"""Compare direct gaps to ordered subtraction of independent same-view reads."""
import argparse
from pathlib import Path

from contrast_margin_v30 import ARMS, contrast
from transfer_layout_v19 import archive, check, encode, lines, read_cases, sha


def pair(row, records):
    a,b = [records[key] for key in row["read_ids"]]
    check(all(q["task"]!="difference" and q["image_sha256"]==row["image_sha256"]
              and q["unit"]==row["unit"] and q["scene"]==row["scene"]
              and q["value_labels"] is row["value_labels"] for q in (a,b)), "mixed views")
    check(a["role"]+b["role"]==row["role"] and [a["expected"],b["expected"]]==row["operands"]
          and a["expected"]-b["expected"]==row["expected"], "wrong order")
    models = {}
    for model in ARMS:
        first,second,direct = [q["outputs"][model]["formatted"] for q in (a,b,row)]
        usable = all(type(r["observed"]) is int and r["unit_correct"] is True for r in (first,second))
        diff = first["observed"]-second["observed"] if usable else None
        both = first["status"]==second["status"]=="correct"
        check(both is row["both_reads"][model] and (not both or diff==row["expected"]),"read mismatch")
        models[model] = dict(left=first["observed"],right=second["observed"],both=both,
                             delta=diff,computed_ok=diff==row["expected"],
                             direct=direct["observed"],direct_ok=direct["status"]=="correct")
    return dict(case_id=row["case_id"],read_ids=row["read_ids"],value_labels=row["value_labels"],
                operands=row["operands"],expected=row["expected"],models=models)


def summarize(rows,model):
    values = [r["models"][model] for r in rows]
    n = len(values)
    direct = sum(q["direct_ok"] for q in values)
    both = sum(q["both"] for q in values)
    computed = sum(q["computed_ok"] for q in values)
    retained = sum(q["direct_ok"] and q["computed_ok"] for q in values)
    return dict(n=n,direct=direct,both_reads=both,computed=computed,
                cancellation=computed-both,retained=retained,gained=computed-retained,
                lost=direct-retained,neither=n-direct-computed+retained,
                unavailable=sum(q["delta"] is None for q in values))


def review(root,replay):
    contrast(root,True)
    folder = root/"scores"
    path = folder/"contrast.jsonl"
    cases = read_cases(path)
    rows = [pair(q,cases) for q in cases.values() if q["task"]=="difference"]
    info = dict(scope="Post hoc only. Reuse existing read prompts and manifest pairing. "
                "No question parser, oracle correction, absolute value or serving result. "
                "Invalid reads count as failures. An exact difference can hide two equal offsets.",
                script=sha(Path(__file__)),source=sha(path))
    for name,labels in (("axis",False),("labels",True)):
        items = [q for q in rows if q["value_labels"] is labels]
        check(len(items)==48,"wrong population")
        info[name] = {m:summarize(items,m) for m in ARMS}
    archive(folder,{"subtract.json":encode(info),"subtract.jsonl":lines(rows)},replay)
    return info


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    info = review(args.root,args.replay)
    for k in ("axis","labels"):
        print(k,info[k]["margin"])
