"""Matched full-response CE and maximal-rival hinge on numeric answer boundaries."""
import argparse
import math
from pathlib import Path
import sys

from build_margin_v30 import DESIGN, PIN, V29, build
from prefix_triad_v23 import PLAIN
from train_triad_v23 import parameter_digest
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild

PLAN = P/"margin-plan-v30.json"
ARMS = ("plain","margin")
TOKENS = list(range(15,25))+[345]  # ten digits, followed by the comma-newline token
PREFIX = [515,220,330,9217,788,220]


def inputs(root,images=False):
    plan = load(PLAN)
    check(sha(DESIGN)==PIN and all(plan[k]==v for k,v in load(DESIGN).items()),"recipe drift")
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"changed dependency: "+name)
    rows,_ = build(root,images=images)
    check(sha(root/"data/manifest.jsonl")==plan["manifest"] and sha(root/"data/pixels.json")==plan["pixels"]
          and sha(root/"data/audit.json")==plan["audit"],"data changed")
    parent = load(V29/"train/align/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"] and parent["parameter_sha256_after"]==plan["parent_parameters"]
          and plan["parent"]==load(V29/"scores/regression.json")["adapter"],"parent drift")
    return plan,rows,parent


def target(number):
    check(type(number) is int and number>0,"positive integer expected")
    return [int(c) for c in str(number)]+[10]


def hinge(scores,correct,threshold):
    import torch
    check(list(scores.shape)==[len(correct),11] and correct[-1]==10
          and all(0<=k<10 for k in correct[:-1]),"wrong candidate set")
    ids = torch.tensor(correct,device=scores.device)
    gold = scores.gather(1,ids[:,None]).flatten()
    mask = torch.arange(11,device=scores.device)[None,:]==ids[:,None]
    rival = scores.masked_fill(mask,-torch.inf).max(dim=1).values
    return (threshold+rival-gold).clamp_min(0).mean()


def reference(values,correct,threshold):
    margins = []
    for row,k in zip(values,correct,strict=True):
        check(len(row)==11 and all(math.isfinite(x) for x in row),"invalid logits")
        margins.append(row[k]-max(row[:k]+row[k+1:]))
    return margins,sum(max(0,threshold-m) for m in margins)/len(margins)


def instrument(plain_batch,arm,plan):
    ctx,logs = {},[]

    def batch(processor,case,image):
        check(not ctx,"unconsumed batch")
        data,n = plain_batch(processor,case,image)
        tok = lambda s:processor.tokenizer.encode(s,add_special_tokens=False)
        number = case["expected"]
        correct = target(number)
        suffix = [TOKENS[k] for k in correct]
        labels = data["labels"][0]
        start = int((labels!=-100).nonzero()[0].item())
        pos = start+len(PREFIX)
        check(tok(PLAIN)==PREFIX and [tok(str(i)) for i in range(10)]==[[k] for k in TOKENS[:-1]]
              and tok(PLAIN+str(number)+",\n")==PREFIX+suffix and tok(",\n")==[TOKENS[-1]]
              and labels[start:pos+len(suffix)].tolist()==PREFIX+suffix,"numeric boundary")
        ctx.update(case_id=case["case_id"],start=start,pos=pos,correct=correct)
        return data,n

    def hook(module,args,out):
        first,correct = ctx["pos"]-1,ctx["correct"]
        scores = out.logits[0,first:first+len(correct),TOKENS].float()
        check(scores.requires_grad,"no gradient on logits")
        penalty = hinge(scores,correct,plan["margin"])
        ce = out.loss
        if arm=="margin":
            out.loss = ce+plan["weight"]*penalty
        logs.append(dict(**ctx,ce=ce.item(),hinge=penalty.item(),values=scores.detach().tolist()))
        ctx.clear()
        return out
    return batch,hook,logs


def validate(step,log,case,arm,plan):
    correct = target(case["expected"])
    check(log["case_id"]==case["case_id"]==step["case_id"] and log["correct"]==correct
          and type(log["start"]) is int and log["start"]>0 and log["pos"]==log["start"]+len(PREFIX),
          "causal token drift")
    _,penalty = reference(log["values"],correct,plan["margin"])
    expected = log["ce"]+(plan["weight"]*penalty if arm=="margin" else 0.)
    check(arm in ARMS and math.isfinite(log["ce"]) and log["ce"]>=0
          and math.isclose(log["hinge"],penalty,abs_tol=1e-6,rel_tol=1e-6)
          and math.isclose(step["loss"],expected,abs_tol=1e-6,rel_tol=1e-6),"objective drift")


def receipt(root,arm,plan,rows,parent,replay):
    index = {q["case_id"]:q for q in rows}
    config = dict(steps=plan["steps"],seed=plan["seed"],lr=plan["lr"],manifest_sha256={arm:plan["manifest"]})
    run = check_training(root,arm,config,list(index),{"arms":{}},replay)
    check(run["arm"]==arm and run["plan"]==sha(PLAN) and run["wrapper"]==sha(Path(__file__))
          and run["optimizer_restarted"] is True and run["parent"]==plan["parent"]
          and run["parameter_sha256_before"]==plan["parent_parameters"] and run["candidates"]==TOKENS,
          "unregistered training")
    for field in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(parent[field]==run[field],"training setting changed: "+field)
    for step,log in zip(run["step_logs"],run["numeric"],strict=True):
        validate(step,log,index[step["case_id"]],arm,plan)
    if not replay:
        check(parameter_digest(root/"train"/arm/"adapter/adapter_model.safetensors")
              ==run["parameter_sha256_after"],"adapter mismatch")
    return run


def train(root,arm,snapshot,start):
    import train_lora
    from peft import PeftModel
    plan,rows,parent = inputs(root,True)
    check(all(sha(start/name)==v for name,v in plan["parent"].items()) and
          parameter_digest(start/"adapter_model.safetensors")==plan["parent_parameters"],"wrong parent")
    dest = root/"train"/arm
    check(not dest.exists(),"new output required")
    orig = train_lora.make_batch,train_lora.get_peft_model,sys.argv
    batch,hook,logs = instrument(rebuild(orig[0]),arm,plan)

    def resume(base,config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(name,x) for name,x in model.named_parameters() if x.requires_grad]
        check(train_lora.parameter_digest(params)==plan["parent_parameters"],"wrong loaded parameters")
        model.register_forward_hook(hook)
        return model

    try:
        train_lora.make_batch,train_lora.get_peft_model = batch,resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(root/"data/manifest.jsonl"),
                    "--output",str(dest),"--steps",str(plan["steps"]),"--lr",str(plan["lr"]),"--seed",str(plan["seed"])]
        train_lora.main()
    finally:
        train_lora.make_batch,train_lora.get_peft_model,sys.argv = orig
    path = dest/"train-receipt.json"
    record = load(path)
    record.update(arm=arm,parent=plan["parent"],optimizer_restarted=True,plan=sha(PLAN),
                  numeric=logs,candidates=TOKENS,wrapper=sha(Path(__file__)))
    path.write_bytes(encode(record))
    receipt(root,arm,plan,rows,parent,False)


def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    records = {arm:receipt(root,arm,plan,rows,parent,replay) for arm in ARMS}
    for x,y in zip(*(records[m]["step_logs"] for m in ARMS),strict=True):
        check(all(x[k]==y[k] for k in ("case_id","step","supervised_tokens")),"unmatched batches")
    for x,y in zip(*(records[m]["numeric"] for m in ARMS),strict=True):
        check(all(x[k]==y[k] for k in ("start","pos","correct")),"different input lengths or targets")
    check(len({r["parameter_sha256_after"] for r in records.values()})==2,"identical arms")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",parent=V29/"dev/align")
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
