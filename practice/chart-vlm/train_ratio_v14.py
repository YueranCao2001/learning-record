"""Test one predeclared 9-heavy continuation against matched 10-heavy training."""
import argparse
from pathlib import Path
import sys

from build_ratio_v14 import ARMS, P, V8, check, encode, load, sha, verify
from contrasts_v14 import summarize
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild

PLAN = P/"ratio-plan-v14.json"
SEED, STEPS, LR = 608, 48, 1.2e-5


def inputs(root, images=False):
    plan = load(PLAN)
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest, "unregistered change: "+path)
    check(sha(root/"data/audit.json")==plan["audit"],"unregistered inputs")
    parent = load(V8/"train/local/train-receipt.json")
    arms,audit = verify(root/"data",images)
    return parent,arms,audit


def receipt(root, arm, replay):
    parent,arms,audit = inputs(root,not replay)
    config = dict(seed=SEED,steps=STEPS,lr=LR,manifest_sha256=audit["manifests"])
    ids = [case["case_id"] for case in arms[arm]]
    record = check_training(root,arm,config,ids,{"arms":{}},replay)
    check(record["arm"]==arm and record["plan"]==sha(PLAN) and record["wrapper"]==sha(Path(__file__))
          and record["response"]=="multiline" and record["target"]==sha(P/"train_response_v4.py")
          and record["optimizer_restarted"] is True,"unregistered training")
    for field in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(parent[field]==record[field],"training setting changed: "+field)
    check(record["parent"]==parent["artifact_sha256"] and
          record["parameter_sha256_before"]==parent["parameter_sha256_after"],"wrong starting state")
    return record


def train(root, arm, snapshot, start):
    import train_lora
    from peft import PeftModel
    parent,_,_ = inputs(root,True)
    manifest = root/"data"/(arm+".jsonl")
    check(all(sha(start/name)==v for name,v in parent["artifact_sha256"].items()),"wrong parent")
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


def compare(records,arms):
    a,b = (records[k] for k in ARMS)
    switched = {x["case_id"] for x,y in zip(arms["control"],arms["balanced"],strict=True)
                if x["expected"]!=y["expected"]}
    for x,y in zip(a["step_logs"],b["step_logs"],strict=True):
        check(x["case_id"]==y["case_id"] and x["step"]==y["step"],"training order")
        check(x["supervised_tokens"]-y["supervised_tokens"]==int(x["case_id"] in switched),
              "supervision differs beyond changed answer length")
    check(a["supervised_tokens"]-b["supervised_tokens"]==len(switched)==16,"token balance")


def development(root,replay):
    parent,arms,_ = inputs(root,not replay)
    records = {arm:receipt(root,arm,replay) for arm in ARMS}
    compare(records,arms)
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",local=V8/"dev/local")
    paths.update({arm:root/"dev"/arm for arm in ARMS})
    adapters = dict(local=parent["artifact_sha256"])
    adapters.update({arm:r["artifact_sha256"] for arm,r in records.items()})
    report,paired = screen(paths,adapters,settings)
    alone,_ = screen({k:paths[k] for k in ("base","balanced")},dict(balanced=adapters["balanced"]),settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    report.update(candidate="balanced",plan=sha(PLAN),adapters=adapters,contrast=summarize(paired),
                  receipts={arm:sha(root/"train"/arm/"train-receipt.json") for arm in ARMS},
                  may_check_transfer=alone["selected"]=="balanced")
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
