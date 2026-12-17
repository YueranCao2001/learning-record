"""One epoch of ordinary visual CE, with or without a frozen arithmetic teacher."""
import argparse
import math
from pathlib import Path
import sys

from build_teacher_v29 import checked_design
from prefix_triad_v23 import PLAIN
from screen_teacher_v29 import screen as precheck
from train_triad_v23 import parameter_digest
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild

V27 = P/"results/2026-12-17/digit-v27"
PLAN = P/"teacher-plan-v29.json"
ARMS = ("plain","align")


def inputs(root):
    from profile_teacher_v29 import profile
    plan = load(PLAN)
    check(all(plan[k]==v for k,v in checked_design().items()),"design drift")
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"changed input: "+name)
    report = precheck(root,True)
    check(report["may_train"] is True and report["parent"]==plan["parent"] and
          sha(root/"scores/screen.json")==plan["screen_sha256"] and report["manifest"]==plan["manifest"],
          "teacher screen did not pass")
    teacher = profile(root,True)
    check(sha(root/"teacher/profile.json")==plan["profile"] and
          set(teacher["eligible"])==set(report["eligible"]), "teacher identity")
    parent = load(V27/"train/digit/train-receipt.json")
    check(parent["parameter_sha256_after"]==plan["parent_parameters"] and
          parent["artifact_sha256"]==plan["parent"], "parent identity")
    return plan,report,parent


def cosine(student,teacher):
    check(student.shape==teacher.shape and student.ndim==1 and student.requires_grad
          and not teacher.requires_grad, "state or gradient mismatch")
    s,t = student.float(),teacher.float()
    dot,ns,nt = s.dot(t),s.norm(),t.norm()
    penalty = (1-dot/(ns*nt)).clamp_min(0.)
    return penalty,dict(dot=dot.item(),student_norm=ns.item(),teacher_norm=nt.item())


def instrument(plain_batch,arm,plan,report,targets):
    check(arm in ARMS and set(targets)==set(report["eligible"]), "unregistered arm or target set")
    lookup = {q["case_id"]:q for q in report["detail"]}
    context,logs = {},[]

    def batch(processor,case,image):
        check(not context,"previous forward incomplete")
        data,n = plain_batch(processor,case,image)
        k = case["case_id"]
        q = lookup[k]
        tokens = lambda s:processor.tokenizer.encode(s,add_special_tokens=False)
        prefix = tokens(PLAIN)
        digit = tokens(str(case["expected"])[0])
        labels = data["labels"][0]
        start = int((labels!=-100).nonzero()[0].item())
        pos = start+len(prefix)-1
        check(start==q["visual_tokens"] and case["expected"]==q["expected"] and
              len(prefix)==6 and len(digit)==1 and labels[start:pos+2].tolist()==prefix+digit,
              "student digit boundary mismatch")
        context.update(key=k,position=pos)
        return data,n

    def capture(module,args):
        hidden = args[0]
        pos = context["position"]
        check("vector" not in context and hidden.ndim==3 and hidden.shape[0]==1 and
              hidden.shape[1]>pos+1 and hidden.shape[2]==2048,"expected full LM head input")
        context["vector"] = hidden[0,pos]

    def combine(module,args,out):
        k,pos = context["key"],context["position"]
        state = context.pop("vector")
        prior = out.loss
        active = arm=="align" and k in targets
        stats = {}
        if k in targets:
            penalty,stats = cosine(state,targets[k].to(state.device))
            stats["distance"] = penalty.item()
            if active:
                out.loss = prior + plan["weight"]*penalty
        logs.append(dict(case_id=k,position=pos,active=active,ce=prior.item(),**stats))
        context.clear()
        return out

    return batch,capture,combine,logs


def validate(log,step,q,eligible,arm,weight):
    k = q["case_id"]
    flag = k in eligible
    active = flag and arm=="align"
    check(log["case_id"]==k==step["case_id"] and log["position"]==q["visual_tokens"]+5 and
          log["active"] is active and math.isfinite(log["ce"]) and log["ce"]>=0, "wrong CE or boundary")
    fields = {"distance","dot","teacher_norm","student_norm"}
    extra = 0.
    if flag:
        check(all(math.isfinite(log[name]) for name in fields) and
              min(log["student_norm"],log["teacher_norm"])>0,"bad state")
        delta = 1-log["dot"]/(log["teacher_norm"]*log["student_norm"])
        check(-1e-5<=delta<=2.00001 and math.isclose(log["distance"],max(delta,0),abs_tol=2e-6),
              "cosine mismatch")
        if active:
            extra = weight*log["distance"]
    else:
        check(not fields.intersection(log),"unexpected teacher")
    check(math.isclose(log["ce"]+extra,step["loss"],rel_tol=2e-6,abs_tol=1e-6),"objective drift")


def receipt(root,arm,plan,report,parent,replay):
    ids = [q["case_id"] for q in report["detail"]]
    config = dict(steps=plan["steps"],seed=plan["seed"],lr=plan["lr"],manifest_sha256={arm:plan["manifest"]})
    run = check_training(root,arm,config,ids,{"arms":{}},replay)
    check(run["arm"]==arm and run["plan"]==sha(PLAN) and run["wrapper"]==sha(Path(__file__))
          and run["optimizer_restarted"] is True and run["parent"]==plan["parent"]
          and run["parameter_sha256_before"]==plan["parent_parameters"],"unregistered training")
    for field in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(parent[field]==run[field],"training setting changed: "+field)
    lookup = {q["case_id"]:q for q in report["detail"]}
    frozen = load(root/"teacher/profile.json")["records"]
    for data,step in zip(run["alignment"],run["step_logs"],strict=True):
        validate(data,step,lookup[step["case_id"]],report["eligible"],arm,plan["weight"])
        if data["case_id"] in frozen:
            check(math.isclose(data["teacher_norm"],frozen[data["case_id"]]["norm"],rel_tol=2e-5),
                  "teacher norm drift")
    if not replay:
        file = root/"train"/arm/"adapter/adapter_model.safetensors"
        check(parameter_digest(file)==run["parameter_sha256_after"],"wrong saved adapter")
    return run


def train(root,arm,snapshot,start):
    import train_lora
    from peft import PeftModel
    from profile_teacher_v29 import load_targets
    plan,report,parent = inputs(root)
    check(all(sha(start/name)==v for name,v in plan["parent"].items()) and
          parameter_digest(start/"adapter_model.safetensors")==plan["parent_parameters"],"wrong parent")
    dest = root/"train"/arm
    check(not dest.exists(),"new output required")
    orig = train_lora.make_batch,train_lora.get_peft_model,sys.argv
    batch,capture,combine,logs = instrument(rebuild(orig[0]),arm,plan,report,load_targets(root))

    def resume(base,config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(name,x) for name,x in model.named_parameters() if x.requires_grad]
        check(train_lora.parameter_digest(params)==plan["parent_parameters"],"wrong loaded parameters")
        model.get_output_embeddings().register_forward_pre_hook(capture)
        model.register_forward_hook(combine)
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
                  alignment=logs,wrapper=sha(Path(__file__)))
    path.write_bytes(encode(record))
    receipt(root,arm,plan,report,parent,False)


def development(root,replay):
    plan,pre,parent = inputs(root)
    records = {arm:receipt(root,arm,plan,pre,parent,replay) for arm in ARMS}
    for x,y in zip(*(records[m]["step_logs"] for m in ARMS),strict=True):
        check(all(x[k]==y[k] for k in ("case_id","step","supervised_tokens")),"unmatched batches")
    for x,y in zip(*(records[m]["alignment"] for m in ARMS),strict=True):
        check(x.get("teacher_norm")==y.get("teacher_norm"),"teacher changed")
    check(len({r["parameter_sha256_after"] for r in records.values()})==2,"identical arms")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",parent=V27/"dev/digit")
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
