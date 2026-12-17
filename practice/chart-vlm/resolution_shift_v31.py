"""After-the-fact sensitivity to a half tick. Never a model selection metric."""
import argparse
from pathlib import Path

from score_shift_v31 import MODELS, score
from transfer_layout_v19 import archive, check, encode, read, sha


def summary(rows, model, roles):
    stats = dict(n=0, aligned=0, aligned_correct=0, off_grid=0, off_grid_correct=0,
                 predicted_multiple=0, invalid=0, correct_geometries=[])
    layouts = set()
    for q in rows:
        step = q["tick_step"]
        check(step in (10,20),"unexpected tick step")
        unit = step//2
        expected = dict(zip(("diff","high","low"),[q["expected"],*q["operands"]],strict=True))
        for k in roles:
            truth = expected[k]
            value = q[model]["values"][k]
            hit = q[model]["correct"][k]
            check(type(truth) is int and truth>0 and hit==(type(value) is int and value==truth),
                  "inconsistent target or scoring")
            group = "aligned" if truth%unit==0 else "off_grid"
            stats["n"] += 1
            stats[group] += 1
            stats[group+"_correct"] += int(hit)
            stats["invalid"] += int(type(value) is not int)
            stats["predicted_multiple"] += int(type(value) is int and value>0 and value%unit==0)
            if hit:
                layouts.add(q["geometry"])
    stats["correct_geometries"] = sorted(layouts)
    return stats


def review(root,replay):
    score(root,True)
    src = root/"scores/shift.jsonl"
    rows = read(src)
    report = dict(script=sha(Path(__file__)),input=sha(src),
                  scope="Post hoc. A positive multiple of half a tick is tested separately for readings "
                        "and direct differences. Geometry, source, value and gap are confounded. "
                        "No estimates of causality, model selection, rounding or score adjustment.",groups={})
    for view in ("axis","labels"):
        table = report["groups"][view] = {}
        for step in (None,10,20):
            part = [q for q in rows if q["view"]==view and step in (None,q["tick_step"])]
            check(len(part)==(48 if step is None else 24),"missing records")
            table[str(step or "all")] = {
                task:{m:summary(part,m,roles) for m in MODELS}
                for task,roles in (("read",("high","low")),("diff",("diff",)))}
    archive(root/"scores",{"resolution.json":encode(report)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    result = review(args.root,args.replay)
    for task,models in result["groups"]["axis"]["all"].items():
        print(task,models["margin"])
