"""Measure teacher retention by actual post-training decoding on the training pool."""
import argparse
from pathlib import Path

from train_digit_v27 import development
from transfer_layout_v19 import REFERENCE, archive, changes, check, encode, lines, load, read_cases, read_run, sha

ARMS = ("parent","plain","digit")


def counts(part):
    flags = {m:{q["case_id"]:q["outputs"][m]["formatted"]["status"]=="correct"
                for q in part} for m in ARMS}
    check(len(part)==len(flags["parent"]), "duplicate cases")
    return dict(n=len(part),correct={m:sum(f.values()) for m,f in flags.items()},
                changes={a+"_to_"+b:changes(flags[a],flags[b]) for a,b in
                         (("parent","plain"),("parent","digit"),("plain","digit"))})


def score(root,replay):
    dev = development(root,True)
    profile = load(root/"teacher-margins/profile.json")
    manifest = root/"data/manifest.jsonl"
    cases = read_cases(manifest)
    scores,runs = {},{}
    for arm in ARMS:
        directory = root/"teacher" if arm=="parent" else root/"retain"/arm
        scores[arm],size,runs[arm] = read_run(directory,cases,load(REFERENCE),dev["adapters"].get(arm),manifest)
        if arm=="parent":
            check(runs[arm]==profile["meta"]["run"], "teacher drift")
            ref = size
        check(size==ref,"prompt mismatch")
    protected = set(profile["protected"])
    applied = set(dev["penalized"])
    check(applied<=protected and len(cases)==96 and protected=={k for k,q in scores["parent"].items()
          if q["formatted"]["status"]=="correct"}, "training mask")
    rows = [dict(case_id=k,expected=q["expected"],unit=q["unit"],tick_step=q["tick_step"],
                 high=q["upper"],digit=q["digit"],eligible=k in protected,applied=k in applied,
                 outputs={m:scores[m][k] for m in ARMS}) for k,q in cases.items()]
    classes = {"all":rows,"protected":[q for q in rows if q["eligible"]],
               "not_protected":[q for q in rows if not q["eligible"]],
               "penalized":[q for q in rows if q["applied"]],
               "upper":[q for q in rows if q["high"]],
               "lower":[q for q in rows if not q["high"]],
               "step10":[q for q in rows if q["tick_step"]==10],
               "step20":[q for q in rows if q["tick_step"]==20]}
    report = dict(scope="Training data only. Never a development or transfer result.",
                  script=sha(Path(__file__)),development=sha(root/"scores/dev.json"),runs=runs,
                  groups={name:counts(part) for name,part in classes.items()})
    archive(root/"scores",{"retention.json":encode(report),"retention.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    for key,item in score(args.root,args.replay)["groups"].items():
        print(key,item["n"],item["correct"])
