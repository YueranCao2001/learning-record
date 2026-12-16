"""Compare the two complete training/dev runs across the candidate-key repair."""
import argparse
from pathlib import Path

from build_step_v17 import P, ARMS, check, load, read, sha
from train_step_v17 import PLAN

OLD_PLAN = "132ce3943d8e24f245fc598e5f964b54f6accb288423ffa1ccb4dc3b83c9064d"
OLD_SCRIPT = "832badf982fc9ab5242407e9b2caece8ab18173a8b3fa4f4013b9c7ee3f2a48f"


def equal_except(a,b,ignored):
    check(a.keys()==b.keys(),"changed receipt schema")
    check(all(a[k]==b[k] for k in a if k not in ignored),"unexpected replay difference")


def compare(root,prior):
    stats = {}
    timing = {"cuda_peak_allocated_bytes","cuda_peak_reserved_bytes"}
    for arm in ARMS:
        a,b = (load(r/"train"/arm/"train-receipt.json") for r in (prior,root))
        check(a["plan"]==OLD_PLAN and a["wrapper"]==OLD_SCRIPT and b["plan"]==sha(PLAN) and
              b["wrapper"]==sha(P/"train_step_v17.py"),"run identity")
        equal_except(a,b,timing|{"wrapper","plan","load_and_train_seconds"})
        check(len(a["step_logs"])==a["steps"]==48 and
              a["manifest_sha256"]==sha(root/"data"/(arm+".jsonl")),"training order")
        old,new = (r/"dev"/arm for r in (prior,root))
        x,y = (load(d/"run-receipt.json") for d in (old,new))
        equal_except(x,y,timing|{"model_load_seconds"})
        check(a["artifact_sha256"]==x["adapter_sha256"],"wrong adapter")
        raw,now = (read(d/"predictions.jsonl") for d in (old,new))
        check(len(raw)==len({q["case_id"] for q in raw})==48,"missing items")
        for before,after in zip(raw,now,strict=True):
            equal_except(before,after,{"generation_seconds"})
        stats[arm] = dict(identical_steps=a["steps"],model=a["artifact_sha256"]["adapter_model.safetensors"],
                          identical_answers=len(raw))
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--prior",type=Path)
    args = parser.parse_args()
    print(compare(args.root,args.prior or args.root/"first"))
