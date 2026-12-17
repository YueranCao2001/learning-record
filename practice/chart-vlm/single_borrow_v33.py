"""One-pass chart extraction + checked integer subtraction. No gate consumes this output."""
import argparse
import json
from pathlib import Path

from inspect_equation_v33 import EXPR, AUX
from matched_borrow_v33 import compare, review
from route_shift_v31 import DIFF
from score_dev import score_answer
from transfer_borrow_v33 import panel
from transfer_layout_v19 import (REFERENCE, REF_SHA, archive, check, encode, lines,
                                 load, read_cases, read_run, sha)

MODELS = ("plain","equation")
SOURCE = "c65845b60df5c565ecb6c2024c5cde6bf8084fc1a846158576033ca0b37aae23"
PUBLIC = ("case_id","image_path","image_sha256","question")


def calculate(question, response):
    """Return a chart answer or abstain. No chart metadata, truth or competing answers."""
    if not isinstance(question,str) or not isinstance(response,str) or len(response)>64:
        return None
    prompt, expression = DIFF.fullmatch(question), EXPR.fullmatch(response)
    if not prompt or not expression or prompt[1]==prompt[2]:
        return None
    a,b,_ = map(int,expression.groups())
    if not a>b>0:
        return None
    return {"answer":a-b,"unit":prompt[3]}


def extract(cases):
    selected = {k:q for k,q in cases.items() if DIFF.fullmatch(q["question"])}
    check(all((k in selected)==(q["task"]=="difference") for k,q in cases.items()),"question coverage")
    return selected,lines([{k:q[k] for k in PUBLIC} for q in selected.values()])


def prepare(root, replay):
    frozen = panel(root)
    folder = root/"transfer/data"
    src = folder/"combined.jsonl"
    check(sha(src)==frozen["manifest"]==SOURCE,"panel drift")
    cases,data = extract(read_cases(src))
    check(len(cases)==96 and len({q["image_sha256"] for q in cases.values()})==32,"coverage")
    archive(folder,{"requests.jsonl":data},replay)
    return cases,folder/"requests.jsonl"


def assess(case, response, direct):
    out = calculate(case["question"],response)
    passed = out is not None and score_answer(json.dumps(out),case)[0]=="correct"
    parsed = EXPR.fullmatch(response) if out else None
    both = bool(parsed and list(map(int,parsed.groups()[:2]))==case["operands"])
    consistent = bool(parsed and out["answer"]==int(parsed[3]))
    check(not both or passed,"grounded pair failed")
    return dict(response=response,answer=out,emitted=out is not None,both=both,
                consistent=consistent,correct=passed,coincidence=passed and not both,
                direct=direct["strict"],twice=direct["computed"],read_both=direct["both_reads"])


def summarize(part,arm):
    keys = ("emitted","both","consistent","correct","coincidence","direct","twice","read_both")
    flags = {k:{q["case_id"]:q[arm][k] for q in part} for k in keys}
    totals = {k:sum(v.values()) for k,v in flags.items()}
    return dict(n=len(part),**totals,
                vs_direct=compare(flags["direct"],flags["correct"]),
                vs_two=compare(flags["twice"],flags["correct"]),
                generated={k:sum(r[arm]["tokens"][k] for r in part) for k in ("direct","single","two")},
                reliable=sorted(set(q["scene"] for q in part
                                    if all(r[arm]["both"] for r in part if r["scene"]==q["scene"]))))


def audit(root,replay=False):
    cases,path = prepare(root,True)
    matched = review(root,True)
    out = root/"scores"
    prior = read_cases(out/"matched.jsonl")
    dev = load(out/"dev.json")
    check(sha(REFERENCE)==REF_SHA,"reference drift")
    ref = load(REFERENCE)
    ref["generation"]["system_prompt"] = AUX
    records = {k:dict(case_id=k,scene=q["scene"],view=prior[k]["view"],expected=q["expected"],
                      unit=q["unit"],operands=q["operands"]) for k,q in cases.items()}
    result = dict(scope="Auxiliary prompt then local subtraction, retrospective diagnostic only. "
                        "Abstentions are errors. No fallback or changes to official direct responses.",
                  cost="Generated tokens per request. Two reads are charged without caching.",
                  source=SOURCE, requests=sha(path),program=sha(Path(__file__)),
                  runner=sha(Path(__file__).with_name("inspect_equation_v33.py")),
                  match=sha(out/"matched.json"),runs={},groups={})
    layout = None
    for m in MODELS:
        dest = root/"single"/m
        _,ids,stamp = read_run(dest,cases,ref,dev["adapters"][m],path)
        if layout is None:
            layout = ids
        check(ids==layout and list(ids)==list(cases),"different model inputs")
        pred = read_cases(dest/"predictions.jsonl")
        baseline = root/("extra" if m=="plain" else "transfer")/m/"predictions.jsonl"
        check(sha(baseline)==matched["runs"][m]["predictions"],"unpaired generation")
        base = read_cases(baseline)
        result["runs"][m] = stamp
        for k,q in cases.items():
            old = prior[k][m]
            record = assess(q,pred[k]["output"],old)
            record["tokens"] = dict(single=pred[k]["generated_tokens"],direct=base[k]["generated_tokens"],
                                    two=sum(base[j]["generated_tokens"] for j in old["reads"]))
            records[k][m] = record
    for view in ("axis","labels"):
        part = [q for q in records.values() if q["view"]==view]
        check(len(part)==48 and len({q["scene"] for q in part})==16,"view mismatch")
        block = result["groups"][view] = {m:summarize(part,m) for m in MODELS}
        block["new_vs_control"] = compare(*({r["case_id"]:r[m]["correct"] for r in part} for m in MODELS))
    archive(out,{"single.json":encode(result),"single.jsonl":lines(list(records.values()))},replay)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--prepare",action="store_true")
    cli.add_argument("--replay",action="store_true")
    cli.add_argument("--question")
    cli.add_argument("--expression")
    args = cli.parse_args()
    if args.question is not None or args.expression is not None:
        if args.root or args.prepare or args.replay or args.question is None or args.expression is None:
            cli.error("provide only --question and --expression")
        print(json.dumps(calculate(args.question,args.expression),ensure_ascii=False))
    elif not args.root:
        cli.error("missing --root")
    elif args.prepare:
        print(prepare(args.root,args.replay)[1])
    else:
        for view,group in audit(args.root,args.replay)["groups"].items():
            print(view,{m:group[m]["correct"] for m in MODELS})


if __name__=="__main__":
    main()
