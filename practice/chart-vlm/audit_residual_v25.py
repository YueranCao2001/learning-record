"""Unchanged v23 diagnostic after signed LoRA composition, with all controls."""
import argparse
from pathlib import Path

from audit_guard_v24 import V23, ARMS, correct, report
from audit_triad_v23 import summarize
from residual_v25 import development
from train_guard_v24 import development as previous
from transfer_layout_v19 import MANIFEST, REFERENCE, archive, check, encode, lines, load, read_cases, read_run, sha


def focus(rows,ids):
    selected = [q for q in rows if q["case_id"] in ids]
    check(len(selected)==len(set(ids))==5 and
          all(q["value_labels"] and q["task"]=="difference" and correct(q,"base") for q in selected),
          "changed v23 losses")
    return [dict(case_id=q["case_id"],operands=q["operands"],expected=q["expected"],
                 correct=correct(q,"residual"),answers={k:v["formatted"]["observed"]
                 for k,v in q["outputs"].items()}) for q in selected]


def audit(root,replay):
    dev = development(root,True)
    old = root.parent/"guard-v24"
    before,rows = report(old,previous(old,True))
    archive(old/"scores",{"seen.json":encode(before),"seen.jsonl":lines(rows)},True)
    path = V23/"transfer/data"/MANIFEST
    cases = read_cases(path)
    ref = load(REFERENCE)
    _,expected,_ = read_run(V23/"transfer/base",cases,ref,None,path)
    scores,size,run = read_run(root/"post/residual",cases,ref,dev["adapters"]["residual"],path)
    check(size==expected,"prompt changed")
    for q in rows:
        q["outputs"]["residual"] = scores[q["case_id"]]
    stats = summarize(rows)
    check(all(values[m]==before["groups"][view][m] for view,values in stats["groups"].items()
              for m in ARMS),"prior metrics changed")
    losses = focus(rows,[q["case_id"] for q in before["annotated"]["v23_losses"]])
    result = dict(scope="Seen v23 regression only. No selection or release decision.",
                  script=sha(Path(__file__)),dev=sha(root/"scores/dev.json"),
                  source=sha(old/"scores/seen.json"),run=run,prior_losses=losses,**stats)
    archive(root/"scores",{"seen.json":encode(result),"seen.jsonl":lines(rows)},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    result = audit(args.root,args.replay)
    for view,group in result["groups"].items():
        print(view,{m:[v["direct_correct"],v["read_correct"]] for m,v in group.items()})
    print("Prior losses recovered",sum(q["correct"] for q in result["prior_losses"]))
