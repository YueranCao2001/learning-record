"""Describe matched equal-gap interventions. This report does not change the v41 decision."""
import argparse
from pathlib import Path

from score_adjacent_v41 import MODELS
from transfer_layout_v19 import archive, check, encode, load, sha


def contrast(truth, delta, values):
    expected = [truth, truth + delta, truth + delta]
    a, b, c = values
    available = b is not None and c is not None
    same = available and b == c
    offset = same and a is not None and b-a == delta
    return dict(same=same, different=available and not same, missing=not available,
                both_correct=same and b==expected[1], same_wrong=same and b!=expected[1],
                flat=same and a==b, follows_both=offset, shifted_bias=offset and a!=truth,
                all_correct=values==expected, correct_count=sum(x==y for x,y in zip(values,expected)))


def analyze(study):
    pairs = []
    for group in study["scenes"]:
        images, delta = group["images"],group["delta"]
        h = images["anchor"]["truth"]["diff"]
        check(delta>0 and images["high"]["truth"]["diff"]==images["low"]["truth"]["diff"]==h+delta,
              "not a matched intervention")
        measures = {}
        for m in MODELS:
            v = [images[k]["models"][m]["values"]["diff"] for k in ("anchor","high","low")]
            measures[m] = dict(values=v, **contrast(h,delta,v))
        pairs.append(dict(scene=group["scene"], step=group["step"], expected=[h,h+delta,h+delta], models=measures))
    summary = {}
    for name, steps in (("primary",(10,20)),("extra",(30,))):
        subset = [q for q in pairs if q["step"] in steps]
        check(len(subset)==(16 if name=="primary" else 8), "coverage")
        summary[name] = {}
        for m in MODELS:
            totals = {k:sum(row["models"][m][k] for row in subset) for k in subset[0]["models"][m] if k!="values"}
            check(totals["correct_count"]==study[name]["overall"][m]["direct"], "direct score mismatch")
            check(totals["different"]+totals["same"]+totals["missing"]==len(subset) and
                  totals["same_wrong"]+totals["both_correct"]==totals["same"] and
                  totals["shifted_bias"]+totals["all_correct"]==totals["follows_both"], "partition")
            summary[name][m] = dict(n=len(subset), **totals)
    return dict(summary=summary,pairs=pairs)


def main(root,replay):
    folder = root/"scores"
    src = folder/"study.json"
    obj = dict(scope="Matched direct answers only. Separate from gates and endpoint accuracy.",
               program=sha(Path(__file__)), study=sha(src), **analyze(load(src)))
    archive(folder,{"equal.json":encode(obj)},replay)
    print(obj["summary"]["primary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    main(args.root,args.replay)
