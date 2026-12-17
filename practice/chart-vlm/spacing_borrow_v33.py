"""Isolate whitespace sensitivity in archived responses, without reranking or retraining."""
import argparse
import json
from pathlib import Path
import re

from inspect_equation_v33 import inspect
from legacy_borrow_v33 import canonical, measure
from matched_borrow_v33 import compare
from single_borrow_v33 import audit, calculate
from transfer_layout_v19 import archive, check, encode, lines, read_cases, sha


EQUATION = re.compile(r"([1-9][0-9]*)[ \t]*-[ \t]*([1-9][0-9]*)[ \t]*=[ \t]*(0|-?[1-9][0-9]*)")


def normalize(text):
    if not isinstance(text,str) or len(text)>64:
        return None
    match = EQUATION.fullmatch(text)
    if not match:
        return None
    a,b,c = match.groups()
    return f"{a}-{b}={c}"


def answer(question,response):
    return calculate(canonical(question) or question,normalize(response))


def analyze(question,raw,operands,expected,unit,strict,direct):
    original = canonical(question) or question
    truth = dict(answer=expected,unit=unit)
    check((calculate(original,raw)==truth)==strict,
          "strict score mismatch")
    parsed = answer(question,raw)
    check(not calculate(original,raw) or calculate(original,raw)==parsed,"changed accepted answer")
    valid = parsed is not None
    a,b,c = map(int,EQUATION.fullmatch(raw).groups()) if valid else (None,None,None)
    return dict(raw=raw,direct=direct,strict=strict,emitted=valid,correct=parsed==truth,
                both=[a,b]==operands,coincidence=parsed==truth and [a,b]!=operands,
                consistent=valid and a-b==c,c_correct=c==expected,output=parsed)


def summary(records,models):
    table = {}
    for m in models:
        def flags(k):
            return {r["case_id"]:r["models"][m][k] for r in records}
        v = {key:sum(flags(key).values()) for key in
             ("direct","strict","emitted","correct","both","coincidence","consistent","c_correct")}
        table[m] = dict(n=len(records),**v,change=compare(flags("direct"),flags("correct")))
    if "plain" in models:
        table["vs_plain"] = compare(*({r["case_id"]:r["models"][m]["correct"] for r in records}
                                      for m in ("plain","equation")))
    return table


def score(root,replay):
    inspect(root,True)
    audit(root,True)
    measure(root,True)
    src = root/"scores"
    reports = {}
    all_rows = []
    sources = {}
    historical = {k:v["expected_unit"] for name in ("v3","v4","v5")
                  for k,v in read_cases(src/(name+".jsonl")).items()}
    for name,where,asked,arms in (
            ("probe","equations","data/probe.jsonl",("parent","plain","equation")),
            ("transfer","single","transfer/data/combined.jsonl",("plain","equation")),
            ("history","legacy","legacy/data/requests.jsonl",("equation",))):
        path = src/(where+".jsonl")
        sources[where] = sha(path)
        pool = read_cases(root/asked)
        groups = {}
        for k,r in read_cases(path).items():
            meta = pool[k]
            tag = name if name=="probe" else name+"_"+r["view"]
            question = meta["question"]
            unit = historical[k] if name=="history" else r["unit"]
            if name=="history":
                check(unit==r["answer"]["unit"] if r["answer"] else True,"unit mismatch")
            record = dict(case_id=k,group=tag,operands=r["operands"],expected=r["expected"],models={})
            for m in arms:
                v = r["models"][m] if name=="probe" else r[m] if name=="transfer" else r
                if name=="probe":
                    raw,direct = v["output"],v["direct_correct"]
                    strict = calculate(question,raw)==dict(answer=r["expected"],unit=unit)
                else:
                    raw,direct,strict = v["response"],v["direct"],v["correct"]
                record["models"][m] = analyze(question,raw,r["operands"],r["expected"],unit,strict,direct)
            groups.setdefault(tag,[]).append(record)
            all_rows.append(record)
        reports.update({g:summary(batch,arms) for g,batch in groups.items()})
    check(len(all_rows)==len({r["case_id"] for r in all_rows})==192,"coverage")
    result = dict(scope="Retrospective only. Horizontal ASCII whitespace next to operators only. "
                        "Positive ordered operands and supported templates required. No score or gate changes.",
                  script=sha(Path(__file__)),sources=sources,groups=reports)
    archive(src,{"spacing.json":encode(result),"spacing.jsonl":lines(all_rows)},replay)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--replay",action="store_true")
    cli.add_argument("--question")
    cli.add_argument("--expression")
    args = cli.parse_args()
    if args.root and not (args.question or args.expression):
        for group,results in score(args.root,args.replay)["groups"].items():
            print(group,{m:v["correct"] for m,v in results.items() if "correct" in v})
    elif args.question and args.expression and not (args.root or args.replay):
        print(json.dumps(answer(args.question,args.expression),ensure_ascii=False))
    else:
        cli.error("use --root [--replay] or --question and --expression")
