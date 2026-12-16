"""Audit same-image answers before and after rehearsal, without replacing any decision."""
import argparse
from pathlib import Path

from judge_mixed_v11 import judge
from score_triangle_v11 import (DATA, MANIFEST, archive, check, compact, encode, inputs, lines, load,
                               read_cases, read_run, sha, transition)
from train_mixed_v11 import V6, V3
from score_triangle_v11 import transfers

ARMS = ("full", "rehearsed", "mixed")
VIEWS = ("axis","labels","probes")


def compare(cases, outputs, scores, left, right):
    result = {}
    for v in VIEWS:
        keys = [k for k,r in cases.items() if
                (v=="probes" and r["task"]=="read") or
                (v!="probes" and r["task"]=="difference" and r["value_labels"]==(v=="labels"))]
        check(len(keys)==(96 if v=="probes" else 48),"unexpected slice")
        moves = transition((scores[left][k],scores[right][k]) for k in keys)
        result[v] = dict(**moves,equal_output=sum(outputs[left][k]["output"]==outputs[right][k]["output"]
                                                  for k in keys))
    return result


def sensitivity(root,mixed):
    # A training target created after panel construction can duplicate an ordered pair.
    train = read_cases(mixed/"data/manifest.jsonl")
    changed = {k:r for k,r in train.items() if r["task"]=="difference"}
    cases = read_cases(DATA/MANIFEST)
    dev = read_cases(V3/"data/dev/manifest.jsonl")
    pairs = {tuple(r["operands"]) for r in changed.values()}
    duplicates = {}
    for name,table in (("dev",dev),("transfer",cases)):
        for field in ("image_sha256","values"):
            seen = {str(r[field]) for r in train.values()}
            check(not seen.intersection(str(r[field]) for r in table.values()), "same image or series")
        duplicates[name] = {k:r["operands"] for k,r in table.items()
                            if r["task"]=="difference" and tuple(r["operands"]) in pairs}
    removed = sorted({cases[k]["scene"] for k in duplicates["transfer"]})
    data = read_cases(root/"transfer/paired.jsonl")
    reduced = transfers([r for r in data.values() if r["scene"] not in removed])
    short = {}
    for label,flag in (("axis",False),("labels",True)):
        before_after = []
        for key,r in data.items():
            if r["value_labels"]==flag:
                for role,q in (("hl","direct"),("hm","hm"),("ml","ml")):
                    if cases[key+"-"+role]["expected"]<r["tick_step"]:
                        before_after.append((r["base"][q],r["mixed"][q]))
        short[label] = transition(before_after)
    return dict(train_questions=len(changed),train_pairs=len(pairs),
                train_series=len({tuple(c["values"]) for c in changed.values()}),
                train_short=sum(c["expected"]<c["tick_step"] for c in changed.values()),
                overlap=duplicates,removed=removed,remaining=reduced,short=short)


def audit(root,mixed,replay):
    decision = judge(root,mixed,True)
    check(not decision["allow_regression"], "only run after a failed transfer")
    cases,ref,_ = inputs()
    scores,outputs,receipts,layouts,original = {},{},{},{},{}
    for arm in ARMS:
        train = mixed if arm=="mixed" else V6
        path = (root/"runs" if arm=="mixed" else root/"post")/arm
        weights = load(train/"train"/arm/"train-receipt.json")["artifact_sha256"]
        parsed,layouts[arm],receipts[arm] = read_run(path,cases,ref,weights,DATA/MANIFEST)
        scores[arm] = {k:compact(v) for k,v in parsed.items()}
        outputs[arm] = read_cases(path/"predictions.jsonl")
        original[arm] = read_cases(train/"dev"/arm/"predictions.jsonl")
    for name in ARMS:
        check(layouts[name]==layouts["mixed"], "input token mismatch")
        check(list(original[name])==list(original["mixed"]) and len(original[name])==48, "development order")
    dev_equal = {name:sum(original[name][k]["output"]==original["mixed"][k]["output"]
                          for k in original[name]) for name in ("full","rehearsed")}
    comparisons = {name+"_to_mixed":compare(cases,outputs,scores,name,"mixed") for name in ("full","rehearsed")}
    records = []
    for k,c in cases.items():
        records.append(dict(case_id=k,expected=c["expected"],unit=c["unit"],
                            predictions={name:scores[name][k]["observed"] for name in ARMS},
                            strict={name:scores[name][k]["correct"] for name in ARMS}))
    result = dict(scope="Post-decision only. Previously seen inputs. No selection.",
                  transfer=sha(root/"transfer/summary.json"),dev_equal=dev_equal,
                  comparisons=comparisons,receipts=receipts,sensitivity=sensitivity(root,mixed))
    archive(root/"post/scores",{"summary.json":encode(result),"paired.jsonl":lines(records)},replay)
    print("Identical development strings",dev_equal)
    print("Post-decision comparisons",comparisons)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--mixed",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    audit(args.root,args.mixed,args.replay)
