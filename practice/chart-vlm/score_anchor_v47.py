"""v47 parent distribution anchoring for paired reads and differences. Select one prefix of a single optimizer trajectory on development only."""
import argparse
import math
from pathlib import Path
from random import Random
import shutil
import time


from transfer_layout_v19 import P, check, encode, load, sha
from score_response_v4 import V3, archive, screen
from train_mixed_v11 import rebuild
from train_triad_v23 import parameter_digest

PARENT = P/"results/2026-12-21/gap-v43"
DENSE = P/"results/2026-12-21/dense-v44"
PLAN = P/"anchor-plan-v47.json"
STOPS = {"s048":48,"s024":24,"s008":8}


def check_inputs(root,images=False):
    from build_gap_v43 import build as build_gap
    from build_dense_v44 import build as build_dense
    from score_project_v45 import development as screen_previous
    previous=P/"results/2026-12-21/project-v45"
    plan=load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    check(screen_previous(previous,True)["may_check_transfer"] is False and
          plan["evidence"]==sha(previous/"scores/checkpoints.json"),"projection trial changed")
    sources = [PARENT,DENSE]
    if images:
        sources=[root.parent/s.name for s in sources]
    direct=[q for q in build_gap(sources[0],images=images) if q["task"]=="difference"]
    points=build_dense(sources[1],images=images)
    check(len(direct)==len(points)==128,"must include both sides of every pair")
    for name,src in zip(("gap","dense"),sources,strict=True):
        check(plan["manifest"][name]==sha(src/"data/manifest.jsonl") and
              plan["audit"][name]==sha(src/"data/audit.json"),"source drift")
    parent=load(PARENT/"train/gap/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"]==load(PARENT/"scores/transfer.json")["adapter"]
          and parent["parameter_sha256_after"]==plan["parent_parameters"] and parent["steps"]==64,"parent drift")
    check(plan["candidate"]=="anchor" and plan["arms"]==list(STOPS) and plan["stops"]==STOPS
          and plan["training_cases"]==256 and plan["steps"]==48 and plan["epochs"]==1
          and plan["lr"]==3e-6 and plan["weights"]==[0.25,0.75] and plan["seed"]==2047,"invalid plan")
    return plan,direct+points,parent


def schedule(rows,plan):
    from score_project_v45 import schedule as paired
    from itertools import islice
    yield from islice(paired(rows,plan),plan["steps"])


def validate_anchor(step):
    kl=step["anchor_kl"]
    check(len(kl)==2 and all(math.isfinite(v) and v>=0 for v in kl),"invalid KL")
    check(len(step["teacher_sha256"])==2 and all(len(v)==64 and
          all(ch in "0123456789abcdef" for ch in v) for v in step["teacher_sha256"]),"missing teacher")
    check(abs(step["loss"]-objective(step["ce"],kl))<1e-6,"wrong objective")


def objective(ce,kl):
    # Half of the objective goes to each task. Distill only on difference views.
    return 0.25*(sum(ce[2:])+0.25*sum(ce[:2])+0.75*sum(kl))


def response_logits(out,batch):
    # Left shift aligns next-token logits with the supervised JSON response only.
    return out.logits[0,:-1][batch["labels"][0,1:]!=-100].float()


def receipt(root,arm,plan,rows,parent,replay):
    dest = root/"train"/arm
    run = load(dest/"train-receipt.json")
    check(arm in STOPS and run["arm"]==arm and run["plan"]==sha(PLAN)
          and run["trainer_sha256"]==sha(Path(__file__)) and run["manifest_sha256"]==plan["manifest"]
          and run["parent"]==plan["parent"] and run["parameter_sha256_before"]==plan["parent_parameters"]
          and run["parameter_sha256_after"]!=plan["parent_parameters"] and run["seed"]==plan["seed"]
          and run["training_cases"]==min(len(rows),4*STOPS[arm]) and run["steps"]==STOPS[arm]
          and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True)
          and set(run["artifact_sha256"])=={"adapter_config.json","adapter_model.safetensors"},"training drift")
    for field in ("model_id","revision","weight_sha256","lora","trainable_parameters"):
        check(parent[field]==run[field],"unexpected setting: "+field)
    check(run["execution"]==dict(parent["execution"],batch_size=1,accumulation=4),"runtime drift")
    count = 0
    expected = list(schedule(rows,plan))[:STOPS[arm]]
    for n,((epoch,pair),step) in enumerate(zip(expected,run["step_logs"],strict=True),1):
        check(step["step"]==n and step["epoch"]==epoch and step["ids"]==[q["case_id"] for q in pair],
              "order drift")
        check(len(step["tokens"])==len(step["ce"])==4 and all(type(t) is int and t>0 for t in step["tokens"])
              and all(math.isfinite(v) and v>=0 for v in step["ce"]+[step["gradient_norm_before_clip"]]),
              "invalid training log")
        validate_anchor(step)
        count += sum(step["tokens"])
    check(count==run["supervised_tokens"],"token count")
    if not replay:
        check(all(sha(dest/"adapter"/k)==v for k,v in run["artifact_sha256"].items()) and
              parameter_digest(dest/"adapter/adapter_model.safetensors")==run["parameter_sha256_after"],"saved weights")
    return run


def train(root,snapshot,start):
    import peft
    import torch
    import train_lora as core
    plan,rows,parent = check_inputs(root,True)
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
    model = peft.PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True).train()
    config = model.peft_config["default"]
    config.base_model_name_or_path = core.MODEL_ID
    config.revision = core.MODEL_REVISION
    params = [(k,v) for k,v in model.named_parameters() if v.requires_grad]
    check(all(".language_model.layers." in k and ".lora_" in k for k,_ in params)
          and core.parameter_digest(params)==plan["parent_parameters"],"wrong trainable weights")
    opt = torch.optim.AdamW([v for _,v in params],lr=plan["lr"],weight_decay=0)
    pack = rebuild(core.make_batch)
    cache = {}
    ids_needed={q["case_id"] for q in rows}
    for src in (PARENT,DENSE):
        for q,path in core.read_cases(root.parent/src.name/"data/manifest.jsonl"):
            if q["case_id"] in ids_needed:
                cache[q["case_id"]] = pack(processor,q,path)
    check(set(cache)==ids_needed,"training input mismatch")
    from hashlib import sha256
    from torch.nn import functional as F
    updates=list(schedule(rows,plan))
    teachers={}
    model.eval()
    with torch.no_grad():
        for j,(_,pair) in enumerate(updates):
            for q in pair[:2]:
                batch,n=cache[q["case_id"]]
                inputs={k:v.to("cuda:0") for k,v in batch.items()}
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    out=model(**inputs,use_cache=False)
                logits=response_logits(out,inputs).contiguous().cpu()
                check(len(logits)==n,"shifted teacher")
                teachers[q["case_id"]]=(logits,sha256(logits.numpy().tobytes()).hexdigest())
                del inputs,out
            if (j+1)%8==0:
                print("anchored pairs",j+1,flush=True)
    check(len(teachers)==96 and core.parameter_digest(params)==plan["parent_parameters"],"teacher drift")
    model.train()
    logs = []
    for num,(epoch,pair) in enumerate(updates,1):
        opt.zero_grad(set_to_none=True)
        ids,tokens,losses,kls,digests=[],[],[],[],[]
        for i,q in enumerate(pair):
            batch,n = cache[q["case_id"]]
            inputs={k:v.to("cuda:0") for k,v in batch.items()}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model(**inputs,use_cache=False)
            ce=out.loss
            if i<2:
                teacher,digest=teachers[q["case_id"]]
                student=response_logits(out,inputs)
                kl=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher.to(student.device),dim=-1),
                            reduction="batchmean").clamp_min(0)
                loss=0.25*ce+0.75*kl
                kls.append(kl.item())
                digests.append(digest)
                del student,kl
            else:
                loss=ce
            (0.25*loss).backward()
            ids.append(q["case_id"])
            tokens.append(n)
            losses.append(ce.item())
            del out,ce,loss,inputs
        grad=torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,ids=ids,tokens=tokens,ce=losses,gradient_norm_before_clip=grad,
                         anchor_kl=kls,teacher_sha256=digests,loss=objective(losses,kls)))
        if num not in STOPS.values():
            continue
        arm = next(k for k,n in STOPS.items() if n==num)
        dest = root/"train"/arm
        print("saved step",num,flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-then
        dest.mkdir(parents=True)
        model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
        info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                    trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["parent"],
                    seed=plan["seed"],training_cases=min(len(cache),num*4),steps=len(logs),supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                    optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                    trainable_parameters=sum(v.numel() for k,v in params),
                    lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                    execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,accumulation=4,gradient_checkpointing="non-reentrant",
                                   peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                    parameter_sha256_before=plan["parent_parameters"],parameter_sha256_after=core.parameter_digest(params),
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                    artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
        (dest/"train-receipt.json").write_bytes(encode(info))
        receipt(root,arm,plan,rows,parent,False)


def development(root,replay):
    plan,rows,parent = check_inputs(root,not replay)
    runs = {k:receipt(root,k,plan,rows,parent,replay) for k in STOPS}
    check(all(r["step_logs"]==runs["s048"]["step_logs"][:n] for k,n in STOPS.items()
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
    dst = root/"train/anchor"
    if not replay:
        dst.mkdir(parents=True)
        shutil.copyfile(src/"train-receipt.json",dst/"train-receipt.json")
        shutil.copytree(src/"adapter",dst/"adapter")
        shutil.copytree(root/"dev"/winner,root/"dev/anchor")
    check(sha(src/"train-receipt.json")==sha(dst/"train-receipt.json")
          and all(sha(root/"dev"/winner/k)==sha(root/"dev/anchor"/k) for k in ("predictions.jsonl","run-receipt.json")),
          "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()), "copied adapter drift")
    report,paired = screen(dict(base=V3/"dev/base",parent=PARENT/"dev/gap",anchor=root/"dev/anchor"),
                           dict(parent=plan["parent"],anchor=adapters[winner]),settings)
    check(report["original"]["checks"]["parent"]==load(PARENT/"scores/dev.json")["original"]["checks"]["gap"],
          "parent development drift")
    check(report["original"]["checks"]["anchor"]==trial["original"]["checks"][winner],"winner drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    report.update(candidate="anchor",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/checkpoints.json"),
                  adapters=dict(parent=plan["parent"],anchor=adapters[winner]),
                  receipts={"anchor":sha(dst/"train-receipt.json")},may_check_transfer=True)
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
