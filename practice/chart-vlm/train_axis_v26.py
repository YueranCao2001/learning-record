"""Matched exposure to a second axis range or a repeated original chart."""
import argparse
from collections import Counter
from pathlib import Path
import sys

from build_axis_v26 import verify
from train_triad_v23 import parameter_digest
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild

V21 = P/"results/2026-12-17/layer-v21"
PLAN = P/"axis-plan-v26.json"
ARMS = ("repeat", "axis")
SEED, STEPS, LR = 608, 96, 1.25e-6


def inputs(root, images=False):
    plan = load(PLAN)
    for path, digest in plan["inputs"].items():
        check(sha(P/path)==digest, "changed input: "+path)
    check(sha(root/"data/audit.json")==plan["audit"], "changed training data")
    check(plan["candidate"]=="axis" and plan["arms"]==list(ARMS) and (plan["steps"],plan["seed"],plan["lr"])==(STEPS,SEED,LR),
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
    if not replay:
        weights = root/"train"/arm/"adapter/adapter_model.safetensors"
        check(parameter_digest(weights)==record["parameter_sha256_after"], "saved weights mismatch")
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
    fixed = ("case_id","scene","copy","question","expected","values","point","read_label",
             "unit","tick_step","value_labels","chart_type","color","source_group")
    counts = Counter()
    control = {}
    for x,y in zip(arms["repeat"],arms["axis"],strict=True):
        check(all(x[k]==y[k] for k in fixed),"different supervision")
        check(x["split"]==y["split"]=="train" and x["task"]==y["task"]=="read" and
              not x["value_labels"] and x["values"][x["point"]]==x["expected"],"read inputs")
        check(x["bins"]==8 and y["bins"]=={1:8,2:10}[x["copy"]],"unexpected axis limits")
        check((x["image_sha256"]==y["image_sha256"])==(x["copy"]==1),"wrong shared image")
        check(control.setdefault(x["scene"],x["image_sha256"])==x["image_sha256"],"control not repeated")
        counts[x["scene"],x["copy"]]+=1
    check(counts=={(i,j):1 for i in range(1,49) for j in (1,2)},"missing matched copy")
    for arm,n in zip(ARMS,(48,96)):
        check(len({q["image_sha256"] for q in arms[arm]})==n,"incorrect sharing")
    for x,y in zip(*(records[k]["step_logs"] for k in ARMS), strict=True):
        check(all(x[k]==y[k] for k in ("step","case_id","supervised_tokens")), "order or length mismatch")


def development(root,replay):
    parent,arms,_ = inputs(root,not replay)
    records = {arm:receipt(root,arm,replay) for arm in ARMS}
    compare(records,arms)
    check(len({r["parameter_sha256_after"] for r in records.values()})==2,"identical arms")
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
