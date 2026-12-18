"""Transplant entire paired factors by projection family or layer depth. No gradient updates."""
import argparse
from pathlib import Path
import re
import shutil

from blend_origin_v13 import CONFIG, WEIGHTS, layout, tensors
from score_response_v4 import P, V3, archive, check, encode, load, screen, sha
from train_ruler_v35 import development as previous

PLAN = P/"splice-plan-v37.json"
RULER = P/"results/2026-12-18/ruler-v35"
DONOR = P/"results/2026-12-17/layer-v21"
ARMS = ("value","attention","early","late")
LAYOUT = layout(8)


def use_donor(key, arm):
    check(key in LAYOUT and arm in ARMS,"unknown tensor or variant")
    layer = int(key.split(".layers.")[1].split(".")[0])
    projection = key.split(".self_attn.")[1].split(".")[0]
    return {"value":projection in ("v_proj","o_proj"),
            "attention":projection in ("q_proj","k_proj"),
            "early":layer<14,"late":layer>=14}[arm]


def inputs():
    plan = load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    check(plan["arms"]==list(ARMS) and plan["candidate"]=="splice","unregistered search")
    prior = previous(RULER,True)
    source = prior["adapters"]["ruler"]
    check(source==plan["parent"] and prior["checkpoint"]=="s012","parent mismatch")
    other = load(DONOR/"scores/dev.json")["adapters"]["late"]
    check(other==plan["donor"]==load(DONOR/"variants/late/receipt.json")["artifact_sha256"] and
          source[CONFIG]==other[CONFIG] and source[WEIGHTS]!=other[WEIGHTS],"donor drift")
    decision = P/"results/2026-12-18/balance-v36/scores"
    failed = {"transfer":"may_check_reload","reload":"may_check_regression","regression":"may_open_fresh"}
    stop = plan["veto"]
    check(stop in failed and sha(decision/(stop+".json"))==plan["prior_decision"],"missing prior veto")
    for stage, field in failed.items():
        check(load(decision/(stage+".json"))[field] is (stage!=stop), "incorrect first veto")
        if stage==stop:
            break
    return source,other


def receipt(arm, source, donor, digest):
    check(re.fullmatch("[0-9a-f]{64}",digest) and digest not in (source[WEIGHTS],donor[WEIGHTS]), "weights")
    mods = [k for k in sorted(LAYOUT) if use_donor(k,arm)]
    check(len(mods)==112,"unexpected transplant count")
    return dict(arm=arm, plan=sha(PLAN), source=source, donor=donor, copied=mods,
                verification="Reload CPU float32. Compare 224 tensors against the respective frozen sources. "
                             "Both A and B are copied from the same source for each attention projection.",
                artifact_sha256={CONFIG:source[CONFIG], WEIGHTS:digest})


def prepare(root):
    from safetensors.torch import save_file
    import torch
    source,donor = inputs()
    path = root.parent/"ruler-v35/train/ruler/adapter"
    initial = tensors(path,8,source)
    other = tensors(root.parent.parent/"chart-vlm-20261217/layer-v21/variants/late/adapter",8,donor)
    for arm in ARMS:
        folder = root/"train"/arm
        dest = folder/"adapter"
        dest.mkdir(parents=True,exist_ok=False)
        (dest/CONFIG).write_bytes((path/CONFIG).read_bytes())
        weights = {k:(other if use_donor(k,arm) else initial)[k] for k in LAYOUT}
        save_file(weights,str(dest/WEIGHTS),metadata={"format":"pt"})
        entry = receipt(arm,source,donor,sha(dest/WEIGHTS))
        state = tensors(dest,8,entry["artifact_sha256"])
        for k,x in state.items():
            expected = other if k in entry["copied"] else initial
            check(torch.equal(x,expected[k]), "roundtrip drift")
        archive(folder,{"receipt.json":encode(entry)},False)
        print(arm,len(entry["copied"]),flush=True)


def development(root,replay):
    source,donor = inputs()
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths,adapters = dict(base=V3/"dev/base"),{}
    for k in ARMS:
        folder = root/"train"/k
        f = folder/"receipt.json"
        rec = receipt(k,source,donor,load(f)["artifact_sha256"][WEIGHTS])
        check(f.read_bytes()==encode(rec), "variant receipt")
        adapters[k] = rec["artifact_sha256"]
        paths[k] = root/"dev"/k
        if not replay:
            check(all(sha(folder/"adapter"/n)==v for n,v in adapters[k].items()),"local variant drift")
    check(len({a[WEIGHTS] for a in adapters.values()})==len(ARMS), "duplicate variants")
    trial,answers = screen(paths,adapters,settings)
    winner = trial["selected"]
    archive(root/"scores",{"variants.json":encode(trial),"variants.jsonl":answers},replay)
    print("selected",winner,flush=True)
    if winner is None:
        out = dict(plan=sha(PLAN),candidate=None,may_check_transfer=False,
                   selection=sha(root/"scores/variants.json"),adapters=dict(parent=source))
        archive(root/"scores",{"dev.json":encode(out)},replay)
        return out
    src,dst = root/"train"/winner,root/"train/splice"
    if not replay:
        shutil.copytree(src,dst)
        shutil.copytree(paths[winner],root/"dev/splice")
    check(sha(src/"receipt.json")==sha(dst/"receipt.json") and all(
        sha(paths[winner]/k)==sha(root/"dev/splice"/k) for k in ("predictions.jsonl","run-receipt.json")),
        "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()),"selected adapter drift")
    selected = dict(parent=source,splice=adapters[winner])
    result,items = screen(dict(base=V3/"dev/base",parent=RULER/"dev/ruler",splice=root/"dev/splice"),
                          selected,settings)
    check(result["original"]["checks"]["splice"]==trial["original"]["checks"][winner],"dev drift")
    result.pop("selected",None)
    result["original"].pop("selected",None)
    result.update(candidate="splice",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/variants.json"),
                  adapters=selected,receipts={"splice":sha(dst/"receipt.json")},may_check_transfer=True)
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
