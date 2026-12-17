"""An endpoint check on late-layer attenuation. No new fitting or scale search."""
import argparse
from pathlib import Path
import re

from layer_v21 import (P, V3, CONFIG, WEIGHTS, KEYS, affected, archive, check,
                       encode, load, screen, sha, tensors)
from transfer_layer_v21 import panel, run_panel

PLAN = P/"depth-plan-v22.json"
NAME = "front"


def inputs(root):
    plan = load(PLAN)
    for key,digest in plan["inputs"].items():
        check(sha(P/key)==digest, "changed source: "+key)
    prev = root.parent/"layer-v21"
    check(sha(prev/"scores/transfer.json")==plan["previous"], "transfer drift")
    status = run_panel(prev,panel(prev),True,"late")
    check(not status["may_check_reload"],"previous assessment passed")
    old = root.parent/"pair-v20"
    source = load(prev/"scores/dev.json")["adapters"]["parent"]
    check(source == load(old/"scores/dev.json")["adapters"]["pair"], "parent mismatch")
    return old, prev, source, status["adapter"]


def receipt(source, digest):
    keys = sorted(k for k in KEYS if affected(k,"late"))
    check(len(keys)==56 and re.fullmatch("[0-9a-f]{64}",digest)
          and digest!=source[WEIGHTS], "weight digest")
    return dict(name=NAME,plan=sha(PLAN),source=source,zeroed=keys,
                checks="CPU reload: 56 late B tensors zero. All other 168 tensors unchanged.",
                artifact_sha256={CONFIG:source[CONFIG],WEIGHTS:digest})


def prepare(root):
    import torch
    from safetensors.torch import save_file

    old,_,source,_ = inputs(root)
    folder = old/"train/pair/adapter"
    state = tensors(folder,8,source)
    dest = root/"adapter"
    dest.mkdir(parents=True,exist_ok=False)
    (dest/CONFIG).write_bytes((folder/CONFIG).read_bytes())
    weights = {k:(torch.zeros_like(v) if affected(k,"late") else v) for k,v in state.items()}
    save_file(weights,str(dest/WEIGHTS),metadata={"format":"pt"})
    info = receipt(source,sha(dest/WEIGHTS))
    saved = tensors(dest,8,info["artifact_sha256"])
    for key,x in state.items():
        if key in info["zeroed"]:
            check(torch.count_nonzero(saved[key])==0 and torch.count_nonzero(x)>0, "zero test")
        else:
            check(torch.equal(x,saved[key]), "unchanged test")
    archive(root,{"receipt.json":encode(info)},False)


def development(root,replay):
    old,prev,source,late = inputs(root)
    path = root/"receipt.json"
    info = receipt(source,load(path)["artifact_sha256"][WEIGHTS])
    check(path.read_bytes()==encode(info),"changed receipt")
    variant = info["artifact_sha256"]
    if not replay:
        check(all(sha(root/"adapter"/k)==v for k,v in variant.items()), "changed adapter")
    settings = load(P/"response-plan-v4.json")
    paths = dict(base=V3/"dev/base",parent=old/"dev/pair",late=prev/"dev/late",front=root/"dev/front")
    adapters = dict(parent=source,late=late,front=variant)
    report, records = screen(paths,adapters,settings)
    solo,_ = screen(dict(base=paths["base"],front=paths["front"]),dict(front=variant),settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    report.update(adapters=adapters,candidate=NAME,may_check_transfer=solo["selected"]==NAME,
                  plan=sha(PLAN),receipt=sha(path))
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":records},replay)
    print("Front",report["original"]["checks"][NAME],report["protection"][NAME])
    print("Transfer allowed",report["may_check_transfer"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare",action="store_true")
    group.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    else:
        development(args.root,args.replay)
