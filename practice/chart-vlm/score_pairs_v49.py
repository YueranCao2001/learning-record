"""Train from the unadapted model on matched palettes and translated pairs."""
import argparse
import math
from pathlib import Path
import random
import shutil
import time

from transfer_layout_v19 import P, check, encode, load, sha
from score_response_v4 import V3, archive, screen
from train_response_v4 import rebuild
from train_triad_v23 import parameter_digest

PARENT = P/"results/2026-12-21/contrast-v48"
REFERENCE = P/"results/2026-12-16/response-v4/train/pretty/train-receipt.json"
PLAN = P/"pairs-plan-v49.json"
STOPS = {"s512":512, "s256":256, "s128":128, "s064":64}


def inputs(root, images=False):
    from build_pairs_v49 import build
    plan = load(PLAN)
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest, "changed dependency: "+path)
    rows = build(root, images=images)
    parent = load(PARENT/"train/contrast/train-receipt.json")
    check(plan["parent"]==parent["artifact_sha256"] and not load(PARENT/"scores/regression.json")["may_open_fresh"],
          "expected a frozen v48 comparison only")
    check(sha(root/"data/manifest.jsonl")==plan["manifest"] and sha(root/"data/audit.json")==plan["audit"],
          "changed training data")
    check(plan["arms"]==list(STOPS) and STOPS==plan["stops"] and plan["candidate"]=="pairs" and
          plan["seed"]==608 and plan["lr"]==3.5e-5 and plan["js_weight"]==0.12 and
          len(rows)==plan["training_cases"]==1024 and plan["steps"]==512 and plan["epochs"]==1,
          "unexpected plan")
    return plan,rows,parent


def schedule(rows,seed):
    """Mix scenes. Within one step change only the palette, never the label."""
    pairs=[]
    for offset in range(0,len(rows),8):
        for i in range(offset,offset+4):
            a,b = rows[i],rows[i+4]
            check([a["view"],b["view"]]==["a","b"] and a["color"]!=b["color"] and
                  a["image_sha256"]!=b["image_sha256"] and a["split"]=="train" and
                  all(a[k]==b[k] for k in ("scene","role","question","values","unit","split","task","expected")),
                  "unmatched views")
            pairs.append((a,b))
    random.Random(seed).shuffle(pairs)
    return pairs


def receipt(root,arm,plan,rows,parent,replay):
    dest = root/"train"/arm
    run = load(dest/"train-receipt.json")
    ref = load(REFERENCE)
    for field in ("model_id","revision","weight_sha256","trainable_parameters","lora","parameter_sha256_before"):
        check(run[field]==ref[field],"initialization drift: "+field)
    check(run["execution"]==dict(ref["execution"],batch_size=2) and run["arm"]==arm and
          run["plan"]==sha(PLAN) and run["trainer_sha256"]==sha(Path(__file__)) and
          run["manifest_sha256"]==plan["manifest"] and run["parent"] is None and
          run["seed"]==plan["seed"] and run["training_cases"]==2*STOPS[arm] and
          run["steps"]==STOPS[arm] and run["parameter_sha256_before"]!=run["parameter_sha256_after"] and
          run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0) and
          run["artifact_sha256"]["adapter_config.json"]==ref["artifact_sha256"]["adapter_config.json"] and
          set(run["artifact_sha256"])==set(parent["artifact_sha256"]), "training drift")
    count=0
    for n,(pair,step) in enumerate(zip(schedule(rows,plan["seed"])[:STOPS[arm]],run["step_logs"],strict=True),1):
        check(step["step"]==n and step["ids"]==[q["case_id"] for q in pair] and
              0<step["tokens"]<64 and -1e-5<=step["js"]<=math.log(2)+1e-5 and
              all(math.isfinite(step[k]) and step[k]>=0 for k in ("ce","gradient_norm_before_clip")) and
              abs(step["loss"]-(step["ce"]+plan["js_weight"]*step["js"]))<1e-5,"training step drift")
        count+=step["tokens"]*2
    check(run["supervised_tokens"]==count,"token count")
    if not replay:
        verify_saved(dest/"adapter",run)
    return run


def verify_saved(folder,run):
    check(all(sha(folder/k)==v for k,v in run["artifact_sha256"].items()) and
          parameter_digest(folder/"adapter_model.safetensors")==run["parameter_sha256_after"],
          "saved weight mismatch")


def objective(logits,labels,weight):
    """Full-response cross entropy plus mean Jensen-Shannon divergence across aligned positions."""
    import torch
    check(logits.shape[:2]==labels.shape and logits.shape[0]==2 and
          torch.equal(labels[0],labels[1]) and (labels>=0).all().item(),"unaligned targets")
    logp=logits.float().log_softmax(dim=-1)
    ce=-logp.gather(-1,labels.unsqueeze(-1)).mean()
    mid=torch.logaddexp(logp[0],logp[1])-math.log(2)
    js=(logp.exp()*(logp-mid)).sum(-1).mean()
    return ce+weight*js,ce,js


def train(root,snapshot):
    import peft
    import torch
    import train_lora as core
    plan,rows,parent=inputs(root,True)
    check(not (root/"train").exists(), "use a new training directory")
    check(snapshot.name==core.MODEL_REVISION and core.sha256(snapshot/"model.safetensors")==core.WEIGHTS_SHA256 and
          torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"snapshot or device")
    processor=core.AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    torch.manual_seed(plan["seed"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    base=core.Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                                             attn_implementation="sdpa",device_map={"":"cuda:0"})
    base.config.use_cache=False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model=core.get_peft_model(base,core.LoraConfig(task_type=core.TaskType.CAUSAL_LM,target_modules=core.TARGET_MODULES,
                                                  r=8,lora_alpha=16,lora_dropout=0,bias="none"))
    config=model.peft_config["default"]
    config.base_model_name_or_path=core.MODEL_ID
    config.revision=core.MODEL_REVISION
    model.train()
    params=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
    before=core.parameter_digest(params)
    check(len(params)==224 and before==load(REFERENCE)["parameter_sha256_before"],"not the fresh adapter")
    opt=torch.optim.AdamW([v for _,v in params],lr=plan["lr"],weight_decay=0)
    pack=rebuild(core.make_batch)
    paths={q["case_id"]:path for q,path in core.read_cases(root/"data/manifest.jsonl")}
    logs=[]
    for num,pair in enumerate(schedule(rows,plan["seed"]),1):
        opt.zero_grad(set_to_none=True)
        (a,n),(b,m)=[pack(processor,q,paths[q["case_id"]]) for q in pair]
        check(n==m and torch.equal(a["input_ids"],b["input_ids"]) and
              torch.equal(a["image_grid_thw"],b["image_grid_thw"]), "unmatched token prefix")
        batch={k:torch.cat((a[k],b[k])).to("cuda:0") for k in a}
        target=batch.pop("labels")[:,-n:]
        # The final n+1 hidden states predict the n response tokens and the unused token after EOS.
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=model(**batch,use_cache=False,logits_to_keep=n+1)
        loss,ce,js=objective(out.logits[:,:-1],target,plan["js_weight"])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,ids=[q["case_id"] for q in pair],tokens=n,ce=ce.item(),js=js.item(),
                         loss=loss.item(),gradient_norm_before_clip=norm))
        del loss,ce,js,out,batch,target
        if num==1 or num%32==0:
            print("paired step",num,round(logs[-1]["loss"],5),flush=True)
        if num not in STOPS.values():
            continue
        arm=next(k for k,v in STOPS.items() if v==num)
        dest=root/"train"/arm
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        after=core.parameter_digest(params)
        dest.mkdir(parents=True)
        model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
        info=dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                  trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=None,
                  seed=plan["seed"],training_cases=num*2,steps=len(logs),supervised_tokens=sum(2*r["tokens"] for r in logs),
                  optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0),
                  trainable_parameters=sum(v.numel() for k,v in params),
                  lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                  execution=dict(dtype="bfloat16",attention="sdpa",batch_size=2,gradient_checkpointing="non-reentrant",
                                 peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                  parameter_sha256_before=before,parameter_sha256_after=after,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                  artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
        (dest/"train-receipt.json").write_bytes(encode(info))
        receipt(root,arm,plan,rows,parent,False)


def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    runs = {k:receipt(root,k,plan,rows,parent,replay) for k in STOPS}
    check(all(r["step_logs"]==runs["s512"]["step_logs"][:n] for k,n in STOPS.items()
              for r in [runs[k]]),"unmatched checkpoint prefix")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base")
    paths.update({k:root/"dev"/k for k in STOPS})
    adapters = {k:r["artifact_sha256"] for k,r in runs.items()}
    trial,details = screen(paths,adapters,settings)
    winner = trial["selected"]
    archive(root/"scores",{"checkpoints.json":encode(trial),"checkpoints.jsonl":details},replay)
    print("selected",winner,flush=True)
    if winner is None:
        out = dict(plan=sha(PLAN),candidate=None,may_check_transfer=False,
                   selection=sha(root/"scores/checkpoints.json"),adapters=dict(parent=plan["parent"]))
        archive(root/"scores",{"dev.json":encode(out)},replay)
        return out
    src = root/"train"/winner
    dst = root/"train/pairs"
    if not replay:
        dst.mkdir(parents=True)
        shutil.copyfile(src/"train-receipt.json",dst/"train-receipt.json")
        shutil.copytree(src/"adapter",dst/"adapter")
        shutil.copytree(root/"dev"/winner,root/"dev/pairs")
    check(sha(src/"train-receipt.json")==sha(dst/"train-receipt.json")
          and all(sha(root/"dev"/winner/k)==sha(root/"dev/pairs"/k) for k in ("predictions.jsonl","run-receipt.json")),
          "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()), "copied adapter drift")
    report,paired = screen(dict(base=V3/"dev/base",parent=PARENT/"dev/contrast",pairs=root/"dev/pairs"),
                           dict(parent=plan["parent"],pairs=adapters[winner]),settings)
    check(report["original"]["checks"]["parent"]==load(PARENT/"scores/dev.json")["original"]["checks"]["contrast"],
          "parent development drift")
    check(report["original"]["checks"]["pairs"]==trial["original"]["checks"][winner],"winner drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    report.update(candidate="pairs",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/checkpoints.json"),
                  adapters=dict(parent=plan["parent"],pairs=adapters[winner]),
                  receipts={"pairs":sha(dst/"train-receipt.json")},may_check_transfer=True)
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--model-snapshot",type=Path)
    action.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.model_snapshot:
        train(args.root,args.model_snapshot.resolve())
    else:
        development(args.root,args.replay)
