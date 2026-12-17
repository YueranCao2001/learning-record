"""Matched cross-chart versus same-chart supervision from the v21 late adapter."""
import argparse
from collections import Counter
from pathlib import Path
import sys

from build_triad_v23 import verify
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild

V21 = P/"results/2026-12-17/layer-v21"
PLAN = P/"triad-plan-v23.json"
ARMS = ("cross", "triad")
SEED, STEPS, LR = 608, 96, 4e-6


def parameter_digest(file):
    import hashlib, json, struct
    raw = file.read_bytes()
    offset = 8 + struct.unpack("<Q", raw[:8])[0]
    meta = json.loads(raw[8:offset])
    digest = hashlib.sha256()
    count = 0
    for layer in range(28):
        for proj in ("q", "k", "v", "o"):
            for part in ("A", "B"):
                key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}_proj.lora_{part}"
                tensor = meta[key + ".weight"]
                start, end = tensor["data_offsets"]
                check(tensor["dtype"] == "F32", "unexpected adapter dtype")
                digest.update((key + ".default.weight").encode())
                digest.update(raw[offset+start:offset+end])
                count += end - start
    check(count == 3211264*4, "partial parameters")
    return digest.hexdigest()


def inputs(root, images=False):
    plan = load(PLAN)
    for path, digest in plan["inputs"].items():
        check(sha(P/path)==digest, "changed input: "+path)
    check(sha(root/"data/audit.json")==plan["audit"], "changed training data")
    check(plan["candidate"]=="triad" and (plan["steps"],plan["seed"],plan["lr"])==(STEPS,SEED,LR),
          "unregistered schedule")
    arms, audit = verify(root, images=images)
    parent = load(V21/"variants/late/receipt.json")
    previous = load(V21/"scores/dev.json")
    check(parent["artifact_sha256"]==previous["adapters"]["late"]==plan["parent"], "parent mismatch")
    check(previous["may_check_transfer"] and not load(V21/"scores/transfer.json")["may_check_reload"],
          "wrong parent stage")
    parent["parameter_sha256_after"] = plan["parent_parameters"]
    return parent, arms, audit


def receipt(root, arm, replay):
    parent,arms,audit = inputs(root,not replay)
    config = dict(seed=SEED,steps=STEPS,lr=LR,manifest_sha256=audit["manifests"])
    ids = [case["case_id"] for case in arms[arm]]
    record = check_training(root,arm,config,ids,{"arms":{}},replay)
    check(record["arm"]==arm and record["plan"]==sha(PLAN) and record["wrapper"]==sha(Path(__file__))
          and record["response"]=="multiline" and record["target"]==sha(P/"train_response_v4.py")
          and record["optimizer_restarted"] is True,"unregistered training")
    settings = load(P/"results/2026-12-17/pair-v20/train/pair/train-receipt.json")
    for field in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(settings[field]==record[field],"training setting changed: "+field)
    check(record["parent"]==parent["artifact_sha256"] and
          record["parameter_sha256_before"]==parent["parameter_sha256_after"],"wrong starting state")
    return record


def train(root, arm, snapshot, start):
    import train_lora
    from peft import PeftModel
    parent,_,_ = inputs(root,True)
    manifest = root/"data"/(arm+".jsonl")
    check(all(sha(start/name)==v for name,v in parent["artifact_sha256"].items()),"wrong parent")
    check(parameter_digest(start/"adapter_model.safetensors")==parent["parameter_sha256_after"],
          "wrong starting parameters")
    dest = root/"train"/arm
    check(not dest.exists(),"expected a new training folder")

    def resume(base, config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(n,x) for n,x in model.named_parameters() if x.requires_grad]
        check(train_lora.parameter_digest(params)==parent["parameter_sha256_after"],"parent load mismatch")
        return model

    orig = train_lora.make_batch,train_lora.get_peft_model,sys.argv
    try:
        train_lora.make_batch = rebuild(orig[0])
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(manifest),
                    "--steps",str(STEPS),"--lr",str(LR),"--seed",str(SEED),"--output",str(dest)]
        train_lora.main()
    finally:
        train_lora.make_batch,train_lora.get_peft_model,sys.argv = orig
    path = dest/"train-receipt.json"
    result = load(path)
    result.update(arm=arm,parent=parent["artifact_sha256"],optimizer_restarted=True,plan=sha(PLAN),
                  wrapper=sha(Path(__file__)),target=sha(P/"train_response_v4.py"),response="multiline")
    path.write_bytes(encode(result))
    receipt(root,arm,False)


def compare(records, arms):
    shared = Counter()
    fixed = ("case_id","scene","role","question","expected","operands","indices",
             "unit","tick_step","value_labels","chart_type","color")
    for x,y in zip(*(arms[k] for k in ARMS), strict=True):
        check(all(x[k]==y[k] for k in fixed), "different supervision")
        if x["image_sha256"]==y["image_sha256"]:
            shared[x["scene"]] += 1
    check(len(shared)==32 and set(shared.values())=={1}, "one shared question per scene")
    for arm,n in zip(ARMS,(96,32)):
        check(len({q["image_sha256"] for q in arms[arm]})==n, "incorrect sharing")
    for x,y in zip(*(records[k]["step_logs"] for k in ARMS), strict=True):
        check(all(x[k]==y[k] for k in ("step","case_id","supervised_tokens")), "order or length mismatch")


def development(root,replay):
    parent,arms,_ = inputs(root,not replay)
    records = {arm:receipt(root,arm,replay) for arm in ARMS}
    compare(records,arms)
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",parent=V21/"dev/late")
    paths.update({arm:root/"dev"/arm for arm in ARMS})
    adapters = dict(parent=parent["artifact_sha256"])
    adapters.update({arm:r["artifact_sha256"] for arm,r in records.items()})
    report,paired = screen(paths,adapters,settings)
    alone,_ = screen({k:paths[k] for k in ("base",ARMS[1])},{ARMS[1]:adapters[ARMS[1]]},settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    report.update(candidate=ARMS[1],plan=sha(PLAN),adapters=adapters,
                  receipts={arm:sha(root/"train"/arm/"train-receipt.json") for arm in ARMS},
                  may_check_transfer=alone["selected"]==ARMS[1])
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    for arm in ARMS:
        change = report["original"]["checks"][arm]["changes"]
        print(arm,sum(x["passed"] for x in change.values()),"/7")
    print("May open fresh panel:",report["may_check_transfer"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.arm and args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.arm,args.model_snapshot,args.parent)
    elif not (args.arm or args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("use --arm --parent --model-snapshot for training, no extra paths for scoring")
