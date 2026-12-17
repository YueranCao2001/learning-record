"""Paired early vs late layer attenuation of the frozen v20 pair LoRA."""
import argparse
from pathlib import Path
import re

from blend_origin_v13 import CONFIG, CONFIG_SHA, WEIGHTS, layout, tensors
from score_response_v4 import P, V3, archive, check, encode, load, screen, sha
from transfer_pair_v20 import panel, run_panel

PLAN = P/"layer-plan-v21.json"
ARMS = ("early","late")


def affected(key, arm):
    check(arm in ARMS and key in KEYS, "unknown arm or tensor")
    layer = int(key.split(".layers.")[1].split(".")[0])
    return key.endswith(".lora_B.weight") and (layer<14) == (arm=="early")


KEYS = layout(8)


def inputs(root):
    old = root.parent/"pair-v20"
    plan = load(PLAN)
    for key, digest in plan["inputs"].items():
        check(sha(P/key)==digest, "changed input "+key)
    check(sha(old/"scores/transfer.json")==plan["transfer"], "transfer digest")
    status = run_panel(old, panel(old, arm="pair"), True, "pair")
    check(not status["may_check_reload"] and status["candidate"]=="pair", "not a failed transfer")
    return old, status["adapter"]


def receipt(arm, source, digest):
    keys = sorted(k for k in KEYS if affected(k,arm))
    check(len(keys)==56 and source[CONFIG]==CONFIG_SHA and
          re.fullmatch("[0-9a-f]{64}",digest) and digest!=source[WEIGHTS], "weights")
    return dict(name=arm,plan=sha(PLAN),source=source,changed=keys,scale=0.5,
                verification="CPU float32. Reload with original config. Check each changed B doubled "
                             "equals input B, all A and remaining B unchanged.",
                artifact_sha256={CONFIG:CONFIG_SHA, WEIGHTS:digest})


def prepare(root):
    from safetensors.torch import save_file
    import torch
    old, source = inputs(root)
    folder = old/"train/pair/adapter"
    state = tensors(folder,8,source)
    for arm in ARMS:
        out = root/"variants"/arm
        dest = out/"adapter"
        dest.mkdir(parents=True,exist_ok=False)
        (dest/CONFIG).write_bytes((folder/CONFIG).read_bytes())
        weights = {k:(x*0.5 if affected(k,arm) else x) for k,x in state.items()}
        save_file(weights,str(dest/WEIGHTS),metadata={"format":"pt"})
        info = receipt(arm,source,sha(dest/WEIGHTS))
        saved = tensors(dest,8,info["artifact_sha256"])
        for key,x in state.items():
            y = saved[key]
            if affected(key,arm):
                check(not torch.equal(y,x), "no change")
                y = y*2
            check(torch.equal(x,y), "unexpected weight drift: "+key)
        archive(out, {"receipt.json":encode(info)},False)
        print(arm,len(info["changed"]),info["artifact_sha256"][WEIGHTS])


def development(root,replay):
    old, source = inputs(root)
    paths = dict(base=V3/"dev/base",parent=old/"dev/pair")
    adapters = dict(parent=source)
    for arm in ARMS:
        folder = root/"variants"/arm
        f = folder/"receipt.json"
        info = receipt(arm, source, load(f)["artifact_sha256"][WEIGHTS])
        check(f.read_bytes()==encode(info), "receipt mismatch")
        adapters[arm] = info["artifact_sha256"]
        if not replay:
            check(all(sha(folder/"adapter"/k)==v for k,v in adapters[arm].items()), "adapter drift")
        paths[arm] = root/"dev"/arm
    check(adapters["early"]!=adapters["late"],"duplicate arm")
    settings = load(P/"response-plan-v4.json")
    report, rows = screen(paths, adapters, settings)
    solo,_ = screen({k:paths[k] for k in ("base","late")}, {"late":adapters["late"]}, settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    report.update(adapters=adapters,candidate="late",may_check_transfer=solo["selected"]=="late",
                  plan=sha(PLAN),receipts={a:sha(root/"variants"/a/"receipt.json") for a in ARMS})
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":rows},replay)
    for arm in ARMS:
        checks = report["original"]["checks"][arm]["changes"]
        print(arm,sum(x["passed"] for x in checks.values()),"/7",report["protection"][arm])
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
