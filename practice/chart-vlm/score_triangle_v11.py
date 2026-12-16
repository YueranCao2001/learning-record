"""Evaluate additivity and the separately scored three direct-answer transfer checks."""
import argparse
from collections import Counter
from pathlib import Path

from build_offset import encode
from build_triangle_v11 import DAY, MANIFEST, P, check, lines, load, read, sha, verify
from score_dev import read_cases
from score_operand_v9 import ARMS, compact, count, transition
from score_prompt_v10 import read_run
from score_response_v4 import archive

PIN = "3d2d8533eb64f682c14d7840eba8823cf0711531aef0c9d77c1eabf6b20531e6"
DATA = DAY/"panel-v11/data"
VIEWS = ("axis","labels")
KEYS = ("hl","hm","ml","h","m","l")


def inputs():
    plan = P/"triangle-plan-v11.json"
    check(sha(plan)==PIN, "v11 plan drift")
    for path,digest in load(plan)["inputs"].items():
        check(sha(P/path)==digest, "input drift "+path)
    verify(DATA)
    ref = load(DAY/"operand-v9/visual/base/run-receipt.json")
    adapter = load(DAY/"local-gaps-v8/train/local/train-receipt.json")["artifact_sha256"]
    return read_cases(DATA/MANIFEST), ref, adapter


def combine(a,b,sign):
    # No expected answer, expected unit, chart annotation flag or operands enter this function.
    x,y = a["observed"],b["observed"]
    u = a["observed_unit"]
    if not (type(x) is int and type(y) is int and u and u==b["observed_unit"]):
        return None,None
    return x+sign*y,u


def graded(pair,target,unit):
    return dict(observed=pair[0],observed_unit=pair[1],correct=pair==(target,unit))


def evaluate(items, target, unit):
    direct,hm,ml,h,m,l = [items[k] for k in KEYS]
    added = graded(combine(hm,ml,1),target,unit)
    program = graded(combine(h,l,-1),target,unit)
    all_exact = all(items[k]["correct"] for k in KEYS[:3])
    if added["observed"] is None or direct["observed"] is None or direct["observed_unit"]!=added["observed_unit"]:
        state = "invalid"
    elif direct["observed"] != added["observed"]:
        state = "inconsistent"
    else:
        state = "all_correct" if all_exact else "consistent_wrong"
    check(all_exact == (state=="all_correct"), "inconsistent references")
    return dict(direct=direct, hm=hm, ml=ml, h=h, m=m, l=l, sum=added, program=program, state=state,
                reads_exact=all(x["correct"] for x in (h,m,l)),
                sum_cancellation=added["correct"] and not (hm["correct"] and ml["correct"]),
                read_cancellation=program["correct"] and not (h["correct"] and l["correct"]))


def pair(cases,scores):
    rows = []
    for c in cases.values():
        if c["role"]!="hl":
            continue
        key = c["image_id"]
        row = {k:c[k] for k in ("scene","value_labels","tick_step","chart_type","triplet","expected","unit")}
        row.update(case_id=key)
        for arm,table in scores.items():
            items = {role:compact(table[key+"-"+role]) for role in KEYS}
            row[arm] = evaluate(items,c["expected"],c["unit"])
        rows.append(row)
    check(len({r["case_id"] for r in rows})==len(rows)==32, "incomplete chart pairs")
    return rows


def group(items):
    report = dict(n=len(items), states=dict(Counter(x["state"] for x in items)))
    for name in ("reads_exact","sum_cancellation","read_cancellation"):
        report[name] = sum(item[name] for item in items)
    for name in ("sum","program"):
        moves = transition((x["direct"],x[name]) for x in items)
        report[name] = dict(**moves,net=moves["gained"]-moves["lost"])
    report["differences"] = count([x[q] for x in items for q in ("direct","hm","ml")])
    report["probes"] = count([x[q] for x in items for q in ("h","m","l")])
    report["long"] = count([x["direct"] for x in items])
    report["wrong_long_given_exact_reads"] = sum(x["reads_exact"] and not x["direct"]["correct"] for x in items)
    return report


def stats(rows, arm):
    return dict(all=group([r[arm] for r in rows]),
                **{v:group([r[arm] for r in rows if r["value_labels"]==bool(j)]) for j,v in enumerate(VIEWS)})


def baseline(root, replay):
    cases,ref,adapter = inputs()
    scores,tokens,runs = {},{},{}
    for arm in ARMS:
        scores[arm],tokens[arm],runs[arm] = read_run(root/"runs"/arm,cases,ref,
                                                    adapter if arm=="local" else None,DATA/MANIFEST)
    check(tokens["base"]==tokens["local"],"input length drift")
    rows = pair(cases,scores)
    arms = {arm:stats(rows,arm) for arm in ARMS}
    nets = [arms["local"][v]["sum"]["net"] for v in VIEWS]
    summary = dict(plan=PIN, runs=runs, generations=sum(x["n"] for x in runs.values()),
                   arms=arms, consider_decomposition=min(nets)>=0 and max(nets)>0)
    archive(root/"scores",{"summary.json":encode(summary),"paired.jsonl":lines(rows)},replay)
    for arm,s in arms.items():
        print(arm, "direct, sum, program:", [(v, s[v]["long"]["correct"],s[v]["sum"]["net"],
                                             s[v]["program"]["net"]) for v in VIEWS])
    print("Consider decomposition:",summary["consider_decomposition"])
    return summary


def transfers(rows):
    result = {}
    for name in (*VIEWS,"probes"):
        which = ("h","m","l") if name=="probes" else ("direct","hm","ml")
        subset = [r for r in rows if name=="probes" or r["value_labels"]==(name=="labels")]
        moves = transition((r["base"][k],r["mixed"][k]) for r in subset for k in which)
        result[name] = dict(**moves,passed=moves["gained"]>=moves["lost"])
    return result


def transfer(root, adapter, dev_digest, replay):
    cases,ref,_ = inputs()
    a,b,receipts = {},{},{}
    for arm in ("base","mixed"):
        a[arm],b[arm],receipts[arm] = read_run(root/"runs"/arm,cases,ref,
                                               adapter if arm=="mixed" else None,DATA/MANIFEST)
    check(b["base"]==b["mixed"],"transfer input drift")
    rows = pair(cases,a)
    checks = transfers(rows)
    out = dict(plan=PIN,dev=dev_digest,runs=receipts,checks=checks,arms={arm:stats(rows,arm) for arm in a},
               allow_regression=all(x["passed"] for x in checks.values()))
    archive(root/"transfer",{"summary.json":encode(out),"paired.jsonl":lines(rows)},replay)
    print("Transfer:",checks)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    baseline(args.root,args.replay)
