"""Check the 32 swapped requests by free generation from the declared candidate."""
import argparse
from pathlib import Path

from build_ratio_v14 import check, encode, lines, load, read, sha
from probe_ratio_v14 import REFERENCE, read_run, score
from sensitivity_v14 import design, scenes
from train_ratio_v14 import archive, development, inputs


def queries(arms,hashes):
    result = []
    for a,b,values in scenes(arms):
        for q in (a,b):
            high,low = q["indices"]
            operands = [values[high],values[low]]
            expected = operands[0]-operands[1]
            check(q["expected"]+expected==19,"wrong swap")
            # Keep the original question ID for joins. Its suffix refers to the original answer.
            result.append(dict(q,values=values,operands=operands,expected=expected,
                               image_sha256=hashes[q["image_path"]]))
    return result


def counts(rows):
    def correct(row,side):
        return row[side]["status"]=="correct"

    pairs = {}
    for i in range(0,len(rows),2):
        a,b = rows[i:i+2]
        check(a["image"]==b["image"] and [a["expected"],b["expected"]]==[10,9],"mismatched questions")
        pairs[a["image"]] = all(correct(q,s) for q in (a,b) for s in ("original","swapped"))
    check(len(pairs)==16,"duplicate group")
    return dict(all_four=[k for k,ok in pairs.items() if ok],
                original_correct=sum(correct(r,"original") for r in rows),
                swapped_correct=sum(correct(r,"swapped") for r in rows),
                both_correct=sum(correct(r,"original") and correct(r,"swapped") for r in rows),
                answer_changed=sum(r["original"]["observed"]!=r["swapped"]["observed"] for r in rows),
                swapped_valid=sum(not r["swapped"]["status"].startswith("invalid_") for r in rows),
                swapped_unit=sum(r["swapped"]["unit_correct"] for r in rows),
                swapped_nine=sum(r["expected"]==9 and correct(r,"swapped") for r in rows),
                swapped_ten=sum(r["expected"]==10 and correct(r,"swapped") for r in rows))


def evaluate(root,prepare,replay):
    dev = development(root,True)
    check(not dev["may_check_transfer"],"diagnostic only")
    _,arms,_ = inputs(root,not replay)
    hashes = load(root/"swap/images.json")
    requests = queries(arms,hashes)
    reference = design(root,arms,hashes)
    stored = read(root/"scores/sensitivity.jsonl")
    check(all(all(y[k]==v for k,v in x.items()) for x,y in zip(reference,stored,strict=True)),
          "different score inputs")
    manifest = root/"swap/combined.jsonl"
    archive(manifest.parent,{manifest.name:lines(requests)},not prepare)
    if prepare:
        return
    score(root,True)
    cases = {q["case_id"]:q for q in requests}
    new,layout,run = read_run(root/"swap/response",cases,load(REFERENCE),dev["adapters"]["balanced"],manifest)
    prior = {r["case_id"]:r["outputs"]["balanced"]["raw"] for r in read(root/"scores/probe.jsonl")}
    rows = []
    for row in stored:
        if not row["swapped"]:
            continue
        key = row["case_id"]
        check(row["input_tokens"]==layout[key] and row["expected"]==cases[key]["expected"],"changed request")
        rows.append(dict(case_id=key,image=key.rsplit("-",1)[0],expected=row["expected"],
                         original=prior[key],swapped=new[key]["raw"]))
    report = dict(scope="Seen scenes. Raw free generation on swapped points. Candidate only.",
                  run=run,manifest=sha(manifest),probe=sha(root/"scores/probe.jsonl"),
                  sensitivity=sha(root/"scores/sensitivity.jsonl"),counts=counts(rows))
    archive(root/"scores",{"swap.json":encode(report),"swap.jsonl":lines(rows)},replay)
    print(report["counts"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    evaluate(args.root,args.prepare,args.replay)
