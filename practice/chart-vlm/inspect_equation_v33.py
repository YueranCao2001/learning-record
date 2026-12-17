"""Post-hoc auxiliary-prompt diagnosis on held-out labelled v33 images only."""
import argparse
from pathlib import Path
import re
import sys

from train_borrow_v33 import AUX, PLAN, development
from score_borrow_v33 import ARMS, CELLS, cell, identities
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, changes, check, encode,
                                 lines, load, read_cases, read_run, sha)


EXPR = re.compile(r"(0|[1-9][0-9]*)-(0|[1-9][0-9]*)=(0|-?[1-9][0-9]*)")
FLAGS = ("formatted","high_correct","low_correct","both","consistent","all_correct","c_correct",
         "program_correct","program_with_both","direct_correct","direct_raw_correct")


def evaluate(q,text,direct):
    """Use the stored decoder output verbatim, without normalization or extraction."""
    check(type(text) is str,"expected raw decoder text")
    high,low = q["operands"]
    check(high>low>0 and high-low==q["expected"],"invalid target")
    match = EXPR.fullmatch(text)
    a,b,c = map(int,match.groups()) if match else (None,None,None)
    diff = a-b if match else None
    both = a==high and b==low
    consistent = match is not None and diff==c
    return dict(output=text,formatted=match is not None,a=a,b=b,c=c,
                high_correct=a==high,low_correct=b==low,both=both,consistent=consistent,
                all_correct=both and consistent,c_correct=c==q["expected"],
                program=diff,program_correct=diff==q["expected"],
                program_with_both=both and diff==q["expected"],
                direct_correct=direct["formatted"]["status"]=="correct",
                direct_raw_correct=direct["raw"]["status"]=="correct")


def tally(rows,arm,compare=True):
    by_id = {q["case_id"]:q["models"][arm] for q in rows}
    check(len(by_id)==len(rows)>0,"missing or duplicate cases")
    result = {k:sum(r[k] for r in by_id.values()) for k in FLAGS}
    both,hits = result["both"],result["all_correct"]
    check(result["program_with_both"]==both and hits<=both,"arithmetic decomposition")
    result.update(n=len(rows),arithmetic_given_both=dict(correct=hits,n=both,rate=hits/both if both else None),
                  wrong_arithmetic_given_both=both-hits,
                  program_correct_wrong_operands=result["program_correct"]-both,
                  c_correct_wrong_operands=result["c_correct"]-hits,
                  grounded_ceiling=both,oracle_c_repair_only_if_both=result["c_correct"]+both-hits)
    if compare:
        def flags(key):
            return {k:v[key] for k,v in by_id.items()}
        result["comparisons"] = {key:changes(flags("direct_correct"),flags(key))
                                 for key in ("all_correct","c_correct","program_correct","program_with_both")}
    return result


def runs(root,mode,cases,adapters,path):
    ref = load(REFERENCE)
    if mode=="equations":
        ref["generation"]["system_prompt"] = AUX
    evidence,raw,scores = {},{},{}
    for arm in ARMS:
        folder = root/mode/arm
        scores[arm],layout,evidence[arm] = read_run(folder,cases,ref,adapters[arm],path)
        file = folder/"predictions.jsonl"
        raw[arm] = read_cases(file)
        if arm=="parent":
            reference = layout
        check(list(raw[arm])==list(scores[arm])==list(cases)==list(layout) and layout==reference
              and sha(file)==evidence[arm]["predictions"],"changed predictions or unpaired token lengths")
    return evidence,raw,scores


def inspect(root,replay=False):
    dev = development(root,True)
    plan = load(PLAN)
    adapters = identities(root,dev,plan["manifest"])
    path,folder = root/"data/probe.jsonl",root/"scores"
    cases = read_cases(path)
    check(sha(path)==plan["probe"] and len(cases)==len({r["image_sha256"] for r in cases.values()})==48
          and all(q["split"]=="diagnostic" for q in cases.values()),"unexpected diagnostic images")
    direct,original,scores = runs(root,"probe",cases,adapters,path)
    auxiliary,raw,_ = runs(root,"equations",cases,adapters,path)
    records = []
    for key,q in cases.items():
        models = {}
        for arm in ARMS:
            pred = raw[arm][key]
            row = evaluate(q,pred["output"],scores[arm][key])
            row.update(direct_output=original[arm][key]["output"],
                       input_tokens=pred["input_tokens"],generated_tokens=pred["generated_tokens"])
            models[arm] = row
        item = {k:q[k] for k in ("case_id","scene","image_sha256","question","operands","expected","unit")}
        records.append(dict(item,cell=cell(q),models=models))
    groups = {name:[q for q in records if q["cell"]==name] for name in CELLS.values()}
    check(all(len(v)==12 for v in groups.values()),"cell imbalance")
    report = dict(scope="Post-hoc auxiliary prompt on 48 diagnostic questions. No score replacement or selection.",
                  definitions=dict(formatted="Full ASCII expression with unsigned operands, signed result, "
                                   "canonical decimal notation and no whitespace. Invalid outputs count as misses.",
                                   consistent="a-b=c for the generated values, regardless of the true operands.",
                                   grounded_ceiling="Correct ordered operands with program subtraction. This upper "
                                   "bound applies to all three fields being correct at fixed a,b.",
                                   program_correct="Subtract every parsed a,b, allowing cancellation of operand errors.",
                                   oracle_c_repair_only_if_both="Keep generated c unless both operands are known "
                                   "correct, then subtract. This uses ground truth and cannot be deployed.",
                                   comparisons="Original strict formatted JSON and unit versus each equation metric "
                                   "on the same cases. Equation results do not test the unit."),
                  prompt=AUX,pattern=EXPR.pattern,reference=REF_SHA,manifest=sha(path),plan=sha(PLAN),
                  development=sha(folder/"dev.json"),script=sha(Path(__file__)),
                  sources={f:sha(P/f) for f in ("run_baseline.py","train_borrow_v33.py","score_borrow_v33.py")},
                  adapters=adapters,runs=dict(probe=direct,equations=auxiliary),
                  models={m:tally(records,m) for m in ARMS},
                  cells={k:{m:tally(v,m,False) for m in ARMS} for k,v in groups.items()})
    archive(folder,{"equations.json":encode(report),"equations.jsonl":lines(records)},replay)
    return report


def main():
    if any(a.split("=",1)[0]=="--model-snapshot" for a in sys.argv[1:]):
        import run_baseline
        run_baseline.SYSTEM_PROMPT = AUX
        return run_baseline.main()
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = inspect(args.root,args.replay)
    for arm,row in report["models"].items():
        print(arm,{k:v for k,v in row.items() if k!="comparisons"})


if __name__=="__main__":
    main()
