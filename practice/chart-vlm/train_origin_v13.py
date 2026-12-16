"""Replay the v12 both schedule from the v8 local adapter, without changing its data."""
import argparse
from pathlib import Path
import sys

from build_density_v12 import DAY, P, check, encode, load, read, sha
from score_response_v4 import V3, archive, check_training, screen
from train_density_v12 import LR, SEED, STEPS, inputs as data12, receipt as receipt12, rebuild

PLAN = P/"origin-plan-v13.json"
V8, V12 = DAY/"local-gaps-v8", DAY/"density-v12"


def inputs():
    plan = load(PLAN)
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest, "unregistered change: "+path)
    parent = load(V8/"train/local/train-receipt.json")
    other = load(DAY/"mask-v6/train/full/train-receipt.json")
    for key in ("model_id","weight_sha256","parameter_sha256_before","lora","seed","steps","optimizer"):
        check(parent[key]==other[key],"historical checkpoint mismatch: "+key)
    ref = receipt12(V12,"both",True)
    check(ref["parent"]==other["artifact_sha256"] and parent["artifact_sha256"]!=ref["parent"],
          "expected distinct parents")
    return parent,ref


def match(record, parent, ref):
    for key in ("model_id","revision","manifest_sha256","weight_sha256","optimizer","execution","seed",
                "lora","steps","training_cases","trainable_parameters","trainer_sha256","response","target",
                "optimizer_restarted","supervised_tokens"):
        check(record[key]==ref[key],"unmatched v12 setting: "+key)
    check(record["parent"]==parent["artifact_sha256"] and
          record["parameter_sha256_before"]==parent["parameter_sha256_after"],"not the v8 starting state")
    for x,y in zip(record["step_logs"],ref["step_logs"],strict=True):
        check(all(x[k]==y[k] for k in ("case_id","step","supervised_tokens")),"order or mask drift")


def receipt(root, replay):
    parent,ref = inputs()
    rows = read(V12/"data/both.jsonl")
    config = dict(seed=SEED,steps=STEPS,lr=LR,manifest_sha256=dict(restart=ref["manifest_sha256"]))
    record = check_training(root,"restart",config,[r["case_id"] for r in rows],{"arms":{}},replay)
    check(record["arm"]=="restart" and record["plan"]==sha(PLAN) and
          record["wrapper"]==sha(Path(__file__)), "unregistered training")
    match(record,parent,ref)
    return record


def train(root, source, snapshot, start):
    import train_lora
    from peft import PeftModel
    parent,ref = inputs()
    data12(source,True)
    manifest = source/"data/both.jsonl"
    check(sha(manifest)==ref["manifest_sha256"],"wrong training data")
    check(all(sha(start/name)==v for name,v in parent["artifact_sha256"].items()),"wrong parent")
    dest = root/"train/restart"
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
    result.update(arm="restart",parent=parent["artifact_sha256"],optimizer_restarted=True,plan=sha(PLAN),
                  wrapper=sha(Path(__file__)),target=sha(P/"train_response_v4.py"),response="multiline")
    path.write_bytes(encode(result))
    receipt(root,False)


def development(root,replay):
    record = receipt(root,replay)
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",local=V8/"dev/local",both=V12/"dev/both",restart=root/"dev/restart")
    adapters = dict(local=load(V8/"scores/dev.json")["adapter"],both=load(V12/"scores/dev.json")["adapters"]["both"],
                    restart=record["artifact_sha256"])
    report,paired = screen(paths,adapters,settings)
    alone,_ = screen({k:paths[k] for k in ("base","restart")},dict(restart=adapters["restart"]),settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    answers = {k:[r["output"] for r in read(folder/"predictions.jsonl")] for k,folder in paths.items()}
    equal = {k:sum(a==b for a,b in zip(v,answers["restart"],strict=True)) for k,v in answers.items()}
    report.update(candidate="restart",plan=sha(PLAN),adapter=adapters["restart"],equal_strings=equal,
                  receipt=sha(root/"train/restart/train-receipt.json"),may_check_transfer=alone["selected"]=="restart")
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    change = report["original"]["checks"]["restart"]["changes"]
    print("Development",sum(x["passed"] for x in change.values()),"/7. May open fresh panel:",
          report["may_check_transfer"],"Same outputs:",equal)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.source and args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.source,args.model_snapshot,args.parent)
    elif not (args.source or args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("use --source --parent --model-snapshot for training, no extra paths for scoring")
