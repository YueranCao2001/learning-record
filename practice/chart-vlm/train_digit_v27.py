"""Matched full-JSON LoRA updates with optional training-only last-digit distillation."""
import argparse
import math
from pathlib import Path
import sys

from profile_digit_v27 import P, PLAIN, check, encode, load, profile, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild
from train_triad_v23 import V21, parameter_digest

PLAN = P/"digit-plan-v27.json"
ARMS = ("plain","digit")
STEPS, SEED = 96, 608


def inputs(root):
    plan = load(PLAN)
    check(plan["candidate"]=="digit" and plan["arms"]==list(ARMS) and
          (plan["steps"],plan["seed"])==(STEPS,SEED), "unexpected design")
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest, "source changed: "+name)
    check(all(plan[k]==v for k,v in load(P/"digit-design-v27.json").items()), "recipe drift")
    for name in ("lr","weight","temperature"):
        check(math.isfinite(plan[name]) and plan[name]>0, "invalid hyperparameter")
    report = profile(root,True)
    check(sha(root/"teacher-margins/profile.json")==plan["profile"] and
          plan["manifest"]==report["meta"]["manifest"] and report["meta"]["parent"]==plan["parent"],
          "training profile changed")
    return plan,report


def preserve(scores, teacher, temperature):
    """Scaled KL from teacher to student over digits only, with frozen teacher."""
    check(scores.shape == (10,) and len(teacher) == 10 and temperature > 0, "digit distribution")
    target = scores.new_tensor(teacher).div(temperature).log_softmax(0)
    student = (scores / temperature).log_softmax(0)
    return ((target.exp() * (target - student)).sum() * temperature**2).clamp_min(0)


def reference_penalty(scores, teacher, temperature):
    """Independent double-precision reconstruction, no PyTorch for archive replay."""
    def logs(values):
        normal = [(x - max(values)) / temperature for x in values]
        norm = math.log(sum(math.exp(x) for x in normal))
        return [x - norm for x in normal]
    return temperature**2 * sum(math.exp(t) * (t - s)
                                for t, s in zip(logs(teacher), logs(scores), strict=True))


def instrument(plain_batch,arm,plan,report):
    mask = set(report["protected"])
    context,logs = {},[]
    expected = {q["case_id"]:q for q in report["detail"]}

    def batch(processor,case,image):
        data,n = plain_batch(processor,case,image)
        tok = processor.tokenizer
        ids = lambda x:tok.encode(x,add_special_tokens=False)
        text = PLAIN + str(case["expected"])[:-1]
        prefix = ids(text)
        digits = [ids(str(i))[0] for i in range(10)]
        check(digits==report['digits'] and all(ids(text+str(i))==prefix+[digits[i]] for i in range(10)),
              "digit boundary")
        k = case["case_id"]
        labels = data["labels"][0]
        start = int((labels!=-100).nonzero()[0].item())
        pos = start+len(prefix)
        d = expected[k]["digit"]
        check(labels[start:pos].tolist()==prefix and int(labels[pos])==digits[d] and
              expected[k]["expected"]==case["expected"], "incorrect supervised position")
        if k in mask:
            check(expected[k]["prefix"]==text and expected[k]["input_tokens"]==start,
                  "teacher and training prompt drift")
        context.update(key=k,pos=pos,digit=d,digits=digits)
        return data,n

    def on_forward(module,args,out):
        k,pos,d = context["key"],context["pos"],context["digit"]
        check(out.logits.shape[0]==1 and pos<out.logits.shape[1],"expected full sequence")
        # In causal LM training the preceding position predicts this token.
        scores = out.logits[0,pos-1,context["digits"]].float()
        active = arm=="digit" and k in mask
        original = out.loss
        if active:
            extra = preserve(scores, expected[k]["logits"], plan["temperature"])
            out.loss = original + plan["weight"]*extra
        logs.append(dict(case_id=k,digit=d,position=pos,eligible=k in mask,active=active,
                         logits=scores.detach().tolist(),ce=original.item(),
                         penalty=extra.item() if active else 0.0))
        return out
    return batch,on_forward,logs


def train(root,arm,snapshot,start):
    import train_lora
    from peft import PeftModel

    plan,report = inputs(root)
    check(all(sha(start/f)==v for f,v in plan["parent"].items()) and
          parameter_digest(start/"adapter_model.safetensors")==plan["parent_parameters"],
          "wrong parent files")
    dest = root/"train"/arm
    check(not dest.exists(), "use a new training directory")
    original = train_lora.make_batch,train_lora.get_peft_model,sys.argv
    batch,hook,logs = instrument(rebuild(original[0]),arm,plan,report)

    def resume(base,config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        model.register_forward_hook(hook)
        return model

    try:
        train_lora.make_batch, train_lora.get_peft_model = batch,resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),
                    "--manifest",str(root/"data/manifest.jsonl"),"--output",str(dest),
                    "--lr",str(plan["lr"]),"--steps",str(STEPS),"--seed",str(SEED)]
        train_lora.main()
    finally:
        train_lora.make_batch,train_lora.get_peft_model,sys.argv = original
    file = dest/"train-receipt.json"
    run = load(file)
    run.update(arm=arm,plan=sha(PLAN),parent=plan["parent"],wrapper=sha(Path(__file__)),
               last_digits=logs,optimizer_restarted=True)
    file.write_bytes(encode(run))
    receipt(root,arm,plan,report,False)


def validate(log,step,target,arm,plan):
    k,d = target["case_id"],target["digit"]
    active = arm=="digit" and target["protect"]
    check(log["case_id"]==step["case_id"]==k and log["digit"]==d and
          log["eligible"] is target["protect"] and log["active"] is active,"wrong guard mask")
    x = log["logits"]
    check(len(x)==10 and all(math.isfinite(v) for v in x) and
          type(log["position"]) is int and log["position"]>0, "invalid scores")
    penalty = reference_penalty(x,target["logits"],plan["temperature"]) if active else 0.
    check(math.isfinite(log["penalty"]) and log["penalty"]>=0 and
          math.isclose(log["penalty"],penalty,abs_tol=5e-6 if active else 0.,rel_tol=2e-5)
          and log["ce"]>=0 and math.isfinite(log["ce"]) and
          math.isclose(step["loss"],log["ce"]+plan["weight"]*log["penalty"],
                       rel_tol=1e-6,abs_tol=1e-6), "training objective mismatch")


def receipt(root,arm,plan,report,replay):
    config = dict(steps=STEPS,seed=SEED,lr=plan["lr"],manifest_sha256={arm:plan["manifest"]})
    targets = {q["case_id"]:q for q in report["detail"]}
    run = check_training(root,arm,config,list(targets),{"arms":{}},replay)
    check(run["arm"]==arm and run["plan"]==sha(PLAN) and run["wrapper"]==sha(Path(__file__))
          and run["optimizer_restarted"] is True and run["parent"]==plan["parent"]
          and run["parameter_sha256_before"]==plan["parent_parameters"], "initialization or plan drift")
    ref = load(P/"results/2026-12-17/triad-v23/train/triad/train-receipt.json")
    for key in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(run[key]==ref[key],"changed model settings")
    for log,step in zip(run["last_digits"],run["step_logs"],strict=True):
        validate(log,step,targets[step["case_id"]],arm,plan)
    if not replay:
        weights = root/"train"/arm/"adapter/adapter_model.safetensors"
        check(parameter_digest(weights)==run["parameter_sha256_after"],"saved weights mismatch")
    return run


def development(root,replay):
    plan,report = inputs(root)
    records = {m:receipt(root,m,plan,report,replay) for m in ARMS}
    active = [x["case_id"] for x in records["digit"]["last_digits"] if x["penalty"]>0]
    check(active and records["plain"]["parameter_sha256_after"]!=records["digit"]["parameter_sha256_after"],
          "no effective treatment")
    for left,right in zip(*(records[m]["step_logs"] for m in ARMS),strict=True):
        check(all(left[k]==right[k] for k in ("case_id","step","supervised_tokens")), "unmatched batch")
    for left,right in zip(*(records[m]["last_digits"] for m in ARMS),strict=True):
        check(left["position"]==right["position"],"answer boundary drift")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"changed evaluation dependency")
    paths = dict(base=V3/"dev/base",parent=V21/"dev/late")
    paths.update({arm:root/"dev"/arm for arm in ARMS})
    adapters = {"parent":plan["parent"],**{m:q["artifact_sha256"] for m,q in records.items()}}
    result,paired = screen(paths,adapters,settings)
    only,_ = screen({k:paths[k] for k in ("base","digit")},{"digit":adapters["digit"]},settings)
    result.pop("selected")
    result["original"].pop("selected",None)
    result.update(candidate="digit",adapters=adapters,plan=sha(PLAN),penalized=active,
                  receipts={arm:sha(root/"train"/arm/"train-receipt.json") for arm in ARMS},
                  may_check_transfer=only["selected"]=="digit")
    archive(root/"scores",{"dev.json":encode(result),"dev.jsonl":paired},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.parent and args.model_snapshot and args.arm and not args.replay:
        train(args.root,args.arm,args.model_snapshot.resolve(),args.parent)
    elif not (args.parent or args.model_snapshot or args.arm):
        result = development(args.root,args.replay)
        for arm in ARMS:
            tests = result["original"]["checks"][arm]["changes"]
            print(arm,sum(q["passed"] for q in tests.values()),"/7")
        print("Effective penalties",len(result["penalized"]),"transfer",result["may_check_transfer"])
    else:
        parser.error("provide all training paths and an arm, or none")
