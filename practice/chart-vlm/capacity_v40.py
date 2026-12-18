"""Count remaining tick vs midpoint targets, without allocating a new diagnostic."""
import argparse
from pathlib import Path

from build_sequence_v39 import (inventory, cooccurrences, historical_pairs,
                                 read, sha, load, archive, encode, check)
from train_vision_v40 import PLAN, SEQ


def bound(blocked, intervals=12, step=20):
    left=[]
    for tick in range(step,intervals*step,step):
        for floor in range(0,intervals*step,step):
            mid=floor+step//2
            pair=(max(tick,mid),min(tick,mid))
            if pair not in blocked:
                left.append(dict(tick=tick,midpoint=mid,floor=floor))
    return dict(total=(intervals-1)*intervals, remaining=len(left), slots=left,
                interior=sum(q["floor"] not in (0,(intervals-1)*step) for q in left))


def run(root,replay):
    visible,targets,protected,*_=inventory()
    plan=load(PLAN)
    files=(SEQ/"data/manifest.jsonl",SEQ/"diagnostic/data/manifest.jsonl",
           root/"diagnostic/data/manifest.jsonl")
    checks=[plan["manifest"],plan["inputs"]["results/2026-12-18/sequence-v39/diagnostic/data/manifest.jsonl"],
            plan["diagnostic"]]
    for path,digest in zip(files,checks,strict=True):
        check(sha(path)==digest,"panel changed")
        data=read(path)
        pairs=cooccurrences(data)
        targets.update(historical_pairs(data))
        protected.update(pairs)
        visible.update(pairs)
    blocked=targets|protected
    info=dict(scope="Upper bound for another 16-scene sweep under the same 12-interval rules. "
                    "Not a transfer gate or a proposed holdout. Ignore clipping and the two outer points.",
              inputs=checks,required=16,protected_count=len(blocked),visible_count=len(visible),
              protected=bound(blocked),all_visible=bound(visible))
    archive(root/"scores",{"capacity.json":encode(info)},replay)
    print("Available midpoints",info["protected"]["remaining"],info["all_visible"]["remaining"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    run(args.root,args.replay)
