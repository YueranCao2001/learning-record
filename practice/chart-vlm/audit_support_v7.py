"""Check support within tick strata, with and without deliberate training repeats."""
import argparse
from collections import Counter
from pathlib import Path

from build_offset import encode
from build_short_contrast import check, read, sha
from score_response_v4 import archive
from train_anchor_v4 import pool
from train_spread_v7 import score


def distribution(rows):
    gaps = [r for r in rows if "scene" in r]
    check(len(gaps)==128 and len({r["case_id"] for r in gaps})==128,"training rows")
    report = {}
    for step in (10,20):
        block = [r for r in gaps if r["tick_step"]==step]
        short = [r for r in block if r["expected"]<step]
        check(len(block)==64 and len(short)==32,"unbalanced step")
        unique = {}
        for r in short:
            gap = r["expected"]
            check(gap==r["operands"][0]-r["operands"][1]>0,"invalid gap")
            check(unique.setdefault(r["image_sha256"],gap)==gap,"one image with two targets")
        check(len(unique)==16,"repetition count")
        counts = Counter(r["expected"] for r in short)
        distinct = Counter(unique.values())
        check(counts==Counter({k:2*v for k,v in distinct.items()}),"unexpected reweighting")
        middle = step//2
        report[str(step)] = dict(step=step,rows=len(short),images=len(unique),
            weighted={str(k):counts[k] for k in sorted(counts)},
            unique_images={str(k):distinct[k] for k in sorted(distinct)},
            odd=sum(n for k,n in counts.items() if k%2), even=sum(n for k,n in counts.items() if not k%2),
            mean=sum(k*n for k,n in counts.items())/len(short),
            around_half={str(k):counts[k] for k in range(middle-1,middle+2)})
    return report


def audit(root,stopped,replay):
    previous = score(root,stopped,True)
    check(not previous["may_check_transfer"],"expected failed development")
    old,new = pool(),read(root/"data/manifest.jsonl")
    support = {name:distribution(rows) for name,rows in (("full",old),("spread",new))}
    changes = []
    for r in read(root/"scores/dev.jsonl"):
        before,after = (r["outputs"][k] for k in ("full","spread"))
        if before==after:
            continue
        was,now = before["strict"]=="correct",after["strict"]=="correct"
        changes.append(dict(case_id=r["case_id"],pair=r["pair_id"],task=r["task"],probe=r["probe"],
                            expected=r["expected"],before=before["answer"],after=after["answer"],
                            outcome="gain" if now and not was else "loss" if was and not now else "other"))
    result = dict(scope="Post-decision analysis. No candidate selection.",support=support,
                  decision=sha(root/"scores/dev.json"),changes=changes)
    archive(root/"scores",{"support.json":encode(result)},replay)
    for name,groups in support.items():
        print(name,[(step,c["mean"],c["odd"],c["even"],c["around_half"]) for step,c in groups.items()])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stopped",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.stopped,args.replay)
