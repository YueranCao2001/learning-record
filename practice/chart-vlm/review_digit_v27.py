"""Explain the registered v5 veto using the same 80 questions, without selecting a model."""
import argparse
from pathlib import Path

from score_stop_v7 import PANELS, compare
from train_digit_v27 import development
from transfer_layout_v19 import archive, changes, check, encode, load, read_cases, sha

VERDICT = "c8e4d489fdbbe889db178e3f5d3bb1819d68f19b96dd30bec1573205a0ddd35a"
ARMS = ("base", "parent", "plain", "digit")


def collect(root):
    folder = root/"scores"
    check(sha(folder/"regression.json") == VERDICT, "different regression decision")
    verdict = load(folder/"regression.json")
    check(not verdict["may_open_fresh"] and verdict["regression"] ==
          {"v3":True,"v4":True,"v5":False}, "v5 rejection needed")
    dev = development(root, True)
    data, base = PANELS["v5"]
    check(dev["adapters"]["digit"] == verdict["adapter"], "candidate drift")
    ref = read_cases(folder/"v5.jsonl")
    cases = read_cases(data/"manifest.jsonl")
    inputs, results = {}, {}
    for arm in ("digit","parent","plain"):
        path = root/"regression/v5" if arm == "digit" else root/"review-v5"/arm
        report, records, _ = compare(data, base, path, dev["adapters"][arm])
        check(len(records) == len(ref) == 80 and all(
            r["base"] == ref[r["case_id"]]["base"] and r["expected"] == ref[r["case_id"]]["expected"]
            for r in records), "not the same holdout")
        if arm == "digit":
            check(report == load(folder/"v5.json") and
                  all(r == ref[r["case_id"]] for r in records), "original result drift")
            results["base"] = {r["case_id"]:r["base"] for r in records}
        results[arm] = {r["case_id"]:r["candidate"] for r in records}
        inputs[arm] = dict(receipt=sha(path/"run-receipt.json"),answers=sha(path/"predictions.jsonl"))
    return cases, results, inputs


def summarize(cases, results):
    axis = {k:q for k,q in cases.items() if q["task"] == "difference" and not q["value_labels"]}
    check(len(axis) == 8 and set(results) == set(ARMS), "coverage")
    flags = {m:{k:results[m][k]["formatted"]["status"] == "correct" for k in axis}
             for m in ARMS}
    items = {}
    for key,q in axis.items():
        high, low = q["operands"]
        check(high-low == q["expected"], "invalid subtraction")
        entry = {}
        for m in ARMS:
            raw = results[m]
            direct = raw[key]["formatted"]
            reads = [raw[key+"-"+r]["formatted"] for r in ("high","low")]
            check(all(type(i["observed"]) is int and i["unit_correct"] for i in [direct]+reads),
                  "expected integer/unit")
            x, y = [r["observed"] for r in reads]
            entry[m] = dict(answer=direct["observed"],correct=flags[m][key],
                            reads=[x,y],both_correct=[x,y] == [high,low],subtraction=x-y,
                            self_consistent=direct["observed"] == x-y)
        items[key] = dict(operands=q["operands"],expected=q["expected"],
                          pair_kind=q["pair_kind"],color=q["color"],answers=entry)
    return dict(n=len(axis), correct={m:sum(x.values()) for m,x in flags.items()},
                changes={m+"_to_digit":changes(flags[m],flags["digit"]) for m in ARMS[:-1]},
                cases=items)


def run(root, replay):
    cases, results, inputs = collect(root)
    report = dict(scope="Retrospective v5 diagnosis. Endpoints come from separate prompts. "
                        "No selection or revision of regression outcomes.",
                  script=sha(Path(__file__)), regression=VERDICT, inputs=inputs,
                  **summarize(cases,results))
    archive(root/"scores",{"review-v5.json":encode(report)},replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    print(run(args.root,args.replay)["correct"])
