"""v48. Paired visual reading with the frozen v43 language adapter."""
import argparse
import math
from pathlib import Path
import shutil
import time

from transfer_layout_v19 import P, check, encode, load, sha, read
from score_response_v4 import V3, archive, screen
from train_mixed_v11 import rebuild
from score_dense_v44 import schedule
import vision_v48 as vision

PARENT=P/"results/2026-12-21/gap-v43"
DENSE=PARENT.parent/"dense-v44"
PRIOR=PARENT.parent/"anchor-v47"
PLAN=P/"contrast-plan-v48.json"
STOPS={"s064":64,"s016":16}


def inputs(root,images=False):
    from score_anchor_v47 import development as previous
    from build_dense_v44 import build
    plan=load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    check(not previous(PRIOR,True)["may_check_transfer"] and
          sha(PRIOR/"scores/checkpoints.json")==plan["evidence"],"missing v47 veto")
    source=root.parent/"dense-v44" if images else DENSE
    rows=build(source,images=images)
    for name,src in (("gap",PARENT),("dense",source)):
        check(plan["manifest"][name]==sha(src/"data/manifest.jsonl") and
              plan["audit"][name]==sha(src/"data/audit.json"),"source drift")
    parent=load(PARENT/"train/gap/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"]==vision.PARENT_FILES and
          parent["parameter_sha256_after"]==plan["parent_parameters"]==vision.PARENT_PARAMETERS,"parent drift")
    check(plan["candidate"]=="contrast" and plan["arms"]==list(STOPS) and plan["stops"]==STOPS and
          plan["training_cases"]==len(rows)==128 and plan["steps"]==64 and plan["epochs"]==1 and
          plan["lr"]==5e-5 and plan["seed"]==608 and plan["pair_weight"]==0.15,"invalid plan")
    return plan,rows,parent


def first_change(a,b):
    """Compare only the first differing token, where both answer prefixes coincide."""
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            check(i>0,"no common JSON prefix")
            return i,x,y
    raise ValueError("missing distinct responses")


def receipt(root,arm,plan,rows,parent,replay):
    dest=root/"train"/arm
    run=load(dest/"train-receipt.json")
    check(run["arm"]==arm and run["plan"]==sha(PLAN) and run["trainer_sha256"]==sha(Path(__file__))
          and run["manifest_sha256"]==plan["manifest"]["dense"] and run["parent"]==plan["parent"]
          and run["seed"]==plan["seed"] and run["training_cases"]==2*STOPS[arm]
          and run["steps"]==STOPS[arm] and run["first_step_visual_gradient_check"]
          and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True)
          and run["artifact_sha256"]["adapter_config.json"]==vision.CONFIG_SHA
          and set(run["artifact_sha256"])==set(plan["parent"]),"training drift")
    before,after=run["factors_before"],run["factors_after"]
    check(before["language"]==after["language"]==plan["parent_parameters"] and
          before["vision"]!=after["vision"] and before["all"]!=after["all"] and
          before["all"]==run["parameter_sha256_before"] and after["all"]==run["parameter_sha256_after"],
          "frozen factors changed")
    for field in ("model_id","revision","weight_sha256"):
        check(parent[field]==run[field],"unexpected setting: "+field)
    check(run["lora"]==vision.LORA and run["trainable_parameters"]==vision.TRAINABLE and
          run["execution"]==dict(parent["execution"],batch_size=1,accumulation=2),"runtime drift")
    count=0
    expected=list(schedule(rows,plan))[:STOPS[arm]]
    for n,((epoch,group),step) in enumerate(zip(expected,run["step_logs"],strict=True),1):
        check(step["step"]==n and step["epoch"]==epoch and step["ids"]==[q["case_id"] for q in group],
              "order drift")
        check(len(step["tokens"])==len(step["ce"])==len(step["logit_gap"])==2 and
              all(math.isfinite(v) and v>=0 for v in step["ce"]+[step["gradient_norm_before_clip"]]),
              "invalid training log")
        check(0<step["token_index"]<min(step["tokens"]) and len(set(step["choices"]))==2 and
              all(math.isfinite(x) for x in step["logit_gap"]),"bad contrast")
        penalty=sum(max(0.,-v)+math.log1p(math.exp(-abs(v))) for v in step["logit_gap"])/2
        check(abs(step["loss"]-(sum(step["ce"])/2+plan["pair_weight"]*penalty))<1e-5,"objective changed")
        count+=sum(step["tokens"])
    check(count==run["supervised_tokens"],"token count")
    if not replay:
        check(all(sha(dest/"adapter"/k)==v for k,v in run["artifact_sha256"].items()) and
              vision.saved_hashes(dest/"adapter")==after,"saved weight drift")
    return run


def train(root,snapshot,start):
    import peft
    import torch
    import train_lora as core
    plan,rows,parent = inputs(root,True)
    dest = root/"train"
    check(not dest.exists() and all(sha(start/k)==v for k,v in plan["parent"].items()),"path or parent")
    check(snapshot.name==core.MODEL_REVISION and sha(snapshot/"model.safetensors")==core.WEIGHTS_SHA256 and
          torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"snapshot or device")
    processor = core.AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    torch.manual_seed(plan["seed"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    then = time.perf_counter()
    base = core.Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                                               attn_implementation="sdpa",device_map={"":"cuda:0"})
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model = vision.prepare(base,start)
    before=vision.model_hashes(model,initial=True)
    config = model.peft_config["default"]
    config.base_model_name_or_path = core.MODEL_ID
    config.revision = core.MODEL_REVISION
    params = [(k,v) for k,v in model.named_parameters() if v.requires_grad]
    check(len(params)==8 and sum(v.numel() for k,v in params)==vision.TRAINABLE,"wrong trainable weights")
    opt = torch.optim.AdamW([v for _,v in params],lr=plan["lr"],weight_decay=0)
    pack = rebuild(core.make_batch)
    cache = {}
    for q,path in core.read_cases(root.parent/"dense-v44/data/manifest.jsonl"):
        cache[q["case_id"]] = pack(processor,q,path)
    logs = []
    for num,(epoch,pair) in enumerate(schedule(rows,plan),1):
        opt.zero_grad(set_to_none=True)
        ids,tokens,losses,gaps,total=[],[],[],[],0.
        answers=[]
        for q in pair:
            labels=cache[q["case_id"]][0]["labels"][0]
            answers.append(labels[labels!=-100].tolist())
        pos,a,b=first_change(*answers)
        for q,target,other in zip(pair,(a,b),(b,a),strict=True):
            batch,n=cache[q["case_id"]]
            inp={k:v.to("cuda:0") for k,v in batch.items()}
            # The shared prefix is teacher-forced. Each view prefers its own next token.
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model(**inp,use_cache=False)
            location=(batch["labels"][0]!=-100).nonzero()[pos,0].item()
            check(location>0 and batch["labels"][0,location].item()==target,"token index")
            logits=out.logits[0,location-1]
            gap=logits[target].float()-logits[other].float()
            loss=0.5*(out.loss+plan["pair_weight"]*torch.nn.functional.softplus(-gap))
            loss.backward()
            ids.append(q["case_id"])
            tokens.append(n)
            losses.append(out.loss.item())
            total+=loss.item()
            gaps.append(gap.item())
            del out,loss,inp,logits,gap
        if num==1:
            vision.check_gradients(model)
        grad=torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,ids=ids,tokens=tokens,ce=losses,gradient_norm_before_clip=grad,
                         token_index=pos,choices=[a,b],logit_gap=gaps,loss=total))
        if num not in STOPS.values():
            continue
        arm=next(k for k,n in STOPS.items() if n==num)
        dest=root/"train"/arm
        print("saved step",num,flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-then
        after=vision.model_hashes(model)
        dest.mkdir(parents=True)
        model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
        info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                    trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"]["dense"],parent=plan["parent"],
                    seed=plan["seed"],training_cases=num*2,steps=len(logs),supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                    optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                    trainable_parameters=sum(v.numel() for k,v in params),
                    lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                    execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,accumulation=2,gradient_checkpointing="non-reentrant",
                                   peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                    parameter_sha256_before=before["all"],parameter_sha256_after=after["all"],
                    factors_before=before,factors_after=after,first_step_visual_gradient_check=True,
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                    artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
        (dest/"train-receipt.json").write_bytes(encode(info))
        receipt(root,arm,plan,rows,parent,False)


def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    runs = {k:receipt(root,k,plan,rows,parent,replay) for k in STOPS}
    check(all(r["step_logs"]==runs["s064"]["step_logs"][:n] for k,n in STOPS.items()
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
    dst = root/"train/contrast"
    if not replay:
        dst.mkdir(parents=True)
        shutil.copyfile(src/"train-receipt.json",dst/"train-receipt.json")
        shutil.copytree(src/"adapter",dst/"adapter")
        shutil.copytree(root/"dev"/winner,root/"dev/contrast")
    check(sha(src/"train-receipt.json")==sha(dst/"train-receipt.json")
          and all(sha(root/"dev"/winner/k)==sha(root/"dev/contrast"/k) for k in ("predictions.jsonl","run-receipt.json")),
          "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()), "copied adapter drift")
    report,paired = screen(dict(base=V3/"dev/base",parent=PARENT/"dev/gap",contrast=root/"dev/contrast"),
                           dict(parent=plan["parent"],contrast=adapters[winner]),settings)
    check(report["original"]["checks"]["parent"]==load(PARENT/"scores/dev.json")["original"]["checks"]["gap"],
          "parent development drift")
    check(report["original"]["checks"]["contrast"]==trial["original"]["checks"][winner],"winner drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    report.update(candidate="contrast",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/checkpoints.json"),
                  adapters=dict(parent=plan["parent"],contrast=adapters[winner]),
                  receipts={"contrast":sha(dst/"train-receipt.json")},may_check_transfer=True)
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.model_snapshot.resolve(),args.parent.resolve())
    elif not (args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("use --parent --model-snapshot for training, no extra paths for scoring")
