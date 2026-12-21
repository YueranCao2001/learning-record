"""Post-hoc signed error breakdown against v40's last training pass, not a gate."""
import argparse
from collections import Counter
from pathlib import Path

from transfer_layout_v19 import P, archive, check, encode, load, read, sha

PREVIOUS = P/"results/2026-12-18"
TRAIN = PREVIOUS/"sequence-v39/data/manifest.jsonl"
RECEIPT = PREVIOUS/"vision-v40/train/vision/train-receipt.json"


def breakdown(images, model):
    rows = [q["models"][model] for q in images]
    diffs = [r["values"]["diff"] for r in rows]
    check(all(type(v) is int for v in diffs), "missing direct number")
    errors = [d-q["truth"]["diff"] for d,q in zip(diffs, images, strict=True)]
    per_scene = Counter(q["scene"] for q,e in zip(images, errors) if e>0)
    return dict(n=len(errors), under=sum(e<0 for e in errors), exact=errors.count(0),
                over=sum(e>0 for e in errors), answers=dict(sorted(Counter(diffs).items())),
                signed_error=dict(sorted(Counter(errors).items())), absolute_sum=sum(map(abs,errors)),
                over_despite_both=sum(e>0 and r["both"] for e,r in zip(errors,rows)),
                scenes_all_over=sum(n==3 for n in per_scene.values()))


def analyze(study, training):
    data = [q["expected"] for q in training if q["task"]=="difference"]
    check(len(data)==120 and all(type(v) is int and v>0 for v in data), "training layout")
    subset = [s for s in study["scenes"] if s["step"] in (10,20)]
    images = [img for s in subset for img in s["images"].values()]
    target = Counter(q["truth"]["diff"] for q in images)
    check(len(images)==48 and min(target)==1 and max(target)==8, "main panel drift")
    stats = {m:breakdown(images,m) for m in ("base","parent","vision")}
    for m,d in stats.items():
        check(d["exact"]==study["primary"]["overall"][m]["direct"], "score mismatch")
    return dict(scope="Exploratory. The last visual training pass alone cannot explain model behavior.",
                last_training_gaps=dict(sorted(Counter(data).items())),in_range=sum(1<=v<=8 for v in data),
                primary_gaps=dict(sorted(target.items())), models=stats)


def run(root,replay):
    folder = root/"scores"
    check(sha(TRAIN)==load(RECEIPT)["manifest_sha256"]==load(P/"vision-plan-v40.json")["manifest"],
          "training manifest mismatch")
    result = dict(study=sha(folder/"study.json"), training=sha(TRAIN), receipt=sha(RECEIPT),
                  program=sha(Path(__file__)), **analyze(load(folder/"study.json"),read(TRAIN)))
    archive(folder,{"bias.json":encode(result)},replay)


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    run(args.root,args.replay)
