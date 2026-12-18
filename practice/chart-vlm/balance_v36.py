"""Calibrate the strength of Q/K and V/O low-rank updates independently. No gradient updates."""
import argparse
from pathlib import Path
import re
import shutil

from blend_origin_v13 import CONFIG, WEIGHTS, layout, tensors
from score_response_v4 import P, V3, archive, check, encode, load, screen, sha
from train_ruler_v35 import development as previous

PLAN = P/"balance-plan-v36.json"
RULER = P/"results/2026-12-18/ruler-v35"
SCALES = {"qk":[0.5,1.0], "vo":[1.0,0.5], "half":[0.5,0.5], "mild":[0.75,0.75]}
LAYOUT = layout(8)


def factor(key, arm):
    check(key in LAYOUT and arm in SCALES,"unknown tensor or variant")
    if key.endswith(".lora_A.weight"):
        return 1.0
    check(key.endswith(".lora_B.weight"),"unsupported factor")
    projection = key.split(".self_attn.")[1].split(".")[0]
    check(projection in ("q_proj","k_proj","v_proj","o_proj"),"projection")
    return SCALES[arm][0 if projection in ("q_proj","k_proj") else 1]


def inputs():
    plan = load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    check(plan["arms"]==list(SCALES) and plan["scales"]==SCALES and plan["candidate"]=="balance",
          "unregistered search")
    prior = previous(RULER,True)
    source = prior["adapters"]["ruler"]
    check(source==plan["parent"] and prior["checkpoint"]=="s012","parent mismatch")
    frozen = load(RULER/"scores/transfer.json")
    stop = plan["veto"]
    check(frozen["adapter"]==source and sha(RULER/"scores"/(stop+".json"))==plan["prior_decision"],
          "parent evidence mismatch")
    failed = {"transfer":"may_check_reload","reload":"may_check_regression","regression":"may_open_fresh"}
    check(stop in failed and load(RULER/"scores"/(stop+".json"))[failed[stop]] is False,"no prior veto")
    return source


def receipt(arm, source, digest):
    check(re.fullmatch("[0-9a-f]{64}",digest) and digest!=source[WEIGHTS], "weights")
    mods = {k:factor(k,arm) for k in sorted(LAYOUT) if factor(k,arm)!=1}
    check(len(mods)==(56 if arm in ("qk","vo") else 112),"unexpected update count")
    return dict(arm=arm, plan=sha(PLAN), source=source, scaled=mods,
                verification="Reload CPU float32. Verify all saved tensors against the specified multiplication, "
                             "unchanged A factors, unchanged configuration and all 224 keys.",
                artifact_sha256={CONFIG:source[CONFIG], WEIGHTS:digest})


def prepare(root):
    from safetensors.torch import save_file
    import torch
    source = inputs()
    path = root.parent/"ruler-v35/train/ruler/adapter"
    initial = tensors(path,8,source)
    for arm in SCALES:
        folder = root/"train"/arm
        dest = folder/"adapter"
        dest.mkdir(parents=True,exist_ok=False)
        (dest/CONFIG).write_bytes((path/CONFIG).read_bytes())
        weights = {k:x*factor(k,arm) for k,x in initial.items()}
        save_file(weights,str(dest/WEIGHTS),metadata={"format":"pt"})
        entry = receipt(arm,source,sha(dest/WEIGHTS))
        state = tensors(dest,8,entry["artifact_sha256"])
        for k,x in state.items():
            check(torch.equal(x,initial[k]*factor(k,arm)), "roundtrip drift")
            check((k in entry["scaled"]) == (not torch.equal(x,initial[k])), "wrong tensors changed")
        archive(folder,{"receipt.json":encode(entry)},False)
        print(arm,len(entry["scaled"]),flush=True)


def development(root,replay):
    source = inputs()
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths,adapters = dict(base=V3/"dev/base"),{}
    for k in SCALES:
        folder = root/"train"/k
        f = folder/"receipt.json"
        rec = receipt(k,source,load(f)["artifact_sha256"][WEIGHTS])
        check(f.read_bytes()==encode(rec), "variant receipt")
        adapters[k] = rec["artifact_sha256"]
        paths[k] = root/"dev"/k
        if not replay:
            check(all(sha(folder/"adapter"/n)==v for n,v in adapters[k].items()),"local variant drift")
    check(len({a[WEIGHTS] for a in adapters.values()})==len(SCALES), "duplicate variants")
    trial,answers = screen(paths,adapters,settings)
    winner = trial["selected"]
    archive(root/"scores",{"variants.json":encode(trial),"variants.jsonl":answers},replay)
    print("selected",winner,flush=True)
    if winner is None:
        out = dict(plan=sha(PLAN),candidate=None,may_check_transfer=False,
                   selection=sha(root/"scores/variants.json"),adapters=dict(parent=source))
        archive(root/"scores",{"dev.json":encode(out)},replay)
        return out
    src,dst = root/"train"/winner,root/"train/balance"
    if not replay:
        shutil.copytree(src,dst)
        shutil.copytree(paths[winner],root/"dev/balance")
    check(sha(src/"receipt.json")==sha(dst/"receipt.json") and all(
        sha(paths[winner]/k)==sha(root/"dev/balance"/k) for k in ("predictions.jsonl","run-receipt.json")),
        "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()),"selected adapter drift")
    selected = dict(parent=source,balance=adapters[winner])
    result,items = screen(dict(base=V3/"dev/base",parent=RULER/"dev/ruler",balance=root/"dev/balance"),
                          selected,settings)
    check(result["original"]["checks"]["balance"]==trial["original"]["checks"][winner],"dev drift")
    result.pop("selected",None)
    result["original"].pop("selected",None)
    result.update(candidate="balance",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/variants.json"),
                  adapters=selected,receipts={"balance":sha(dst/"receipt.json")},may_check_transfer=True)
    archive(root/"scores",{"dev.json":encode(result),"dev.jsonl":items},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare",action="store_true")
    action.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    else:
        development(args.root,args.replay)
