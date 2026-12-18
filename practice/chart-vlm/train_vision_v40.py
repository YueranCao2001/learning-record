"""Single visual adapter trial. Reuse v39 train images and sequence order, freeze v35 language weights."""
import argparse
import math
from pathlib import Path
import time

import vision_v40 as vision
from order_v39 import schedule
from train_sequence_v39 import REF
from build_vision_v40 import build
from transfer_layout_v19 import P, check, encode, load, sha, read
from train_mixed_v11 import rebuild

PLAN=P/"vision-plan-v40.json"
ARM="vision"
SEQ=REF.parent/"sequence-v39"


def inputs(root, images=False):
    plan=load(PLAN)
    check(plan["candidate"]==ARM and plan["steps"]==120 and plan["lr"]==1e-4 and plan["seed"]==608,
          "bad plan")
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency changed: "+name)
    build(root)
    check(sha(SEQ/"data/manifest.jsonl")==plan["manifest"]==load(P/"sequence-plan-v39.json")["manifests"]["train"]
          and sha(root/"diagnostic/data/manifest.jsonl")==plan["diagnostic"]
          and sha(root/"diagnostic/data/audit.json")==plan["audit"],"data drift")
    rows=read(SEQ/"data/manifest.jsonl")
    if images:
        data=root.parent/"sequence-v39/data"
        check(sha(data/"manifest.jsonl")==plan["manifest"], "local training manifest changed")
        for q in rows[::3]:
            check(sha(data/q["image_path"])==q["image_sha256"],"training image drift")
    parent=load(REF/"train/ruler/train-receipt.json")
    check(parent["arm"]=="s012" and parent["artifact_sha256"]==plan["parent"]==vision.PARENT_FILES and
          parent["parameter_sha256_after"]==plan["parent_parameters"]==vision.PARENT_PARAMETERS,"parent drift")
    return plan,rows,parent


def verify(root,replay):
    plan,rows,parent=inputs(root,not replay)
    dest=root/"train"/ARM
    run=load(dest/"train-receipt.json")
    check(run["arm"]==ARM and run["plan"]==sha(PLAN) and run["trainer_sha256"]==sha(Path(__file__))
          and run["manifest_sha256"]==plan["manifest"] and run["parent"]==plan["parent"]
          and run["seed"]==plan["seed"] and run["training_cases"]==len(rows)==360
          and run["steps"]==plan["steps"] and run["first_step_visual_gradient_check"]
          and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True)
          and run["artifact_sha256"]["adapter_config.json"]==vision.CONFIG_SHA
          and set(run["artifact_sha256"])==set(plan["parent"]),"training drift")
    before,after=run["factors_before"],run["factors_after"]
    check(before["language"]==after["language"]==plan["parent_parameters"] and
          before["vision"]!=after["vision"] and before["all"]!=after["all"] and
          before["all"]==run["parameter_sha256_before"] and after["all"]==run["parameter_sha256_after"],
          "unexpected changes")
    for field in ("model_id","revision","weight_sha256"):
        check(parent[field]==run[field],"unexpected setting: "+field)
    check(run["lora"]==vision.LORA and run["trainable_parameters"]==vision.TRAINABLE and
          run["execution"]==dict(parent["execution"],batch_size=1,accumulation=3),"runtime drift")
    old=load(SEQ/"train/sequence/train-receipt.json")
    count=0
    expected=schedule(rows,plan,"sequence")
    for n,((epoch,group),step,ref) in enumerate(zip(expected,run["step_logs"],old["step_logs"],strict=True),1):
        check(step["step"]==n and step["epoch"]==epoch and step["ids"]==ref["ids"]==[q["case_id"] for q in group]
              and step["tokens"]==ref["tokens"],"order or token mismatch")
        check(len(step["tokens"])==len(step["ce"])==3 and
              all(math.isfinite(v) and v>=0 for v in step["ce"]+[step["gradient_norm_before_clip"]]),
              "invalid training log")
        count+=sum(step["tokens"])
    check(count==run["supervised_tokens"]==old["supervised_tokens"],"token count")
    if not replay:
        check(all(sha(dest/"adapter"/k)==v for k,v in run["artifact_sha256"].items()) and
              vision.saved_hashes(dest/"adapter")==after,"saved weight drift")
    return run


def train(root,snapshot,start):
    import peft
    import torch
    import train_lora as core
    plan,rows,parent = inputs(root,True)
    arm=ARM
    dest = root/"train"/arm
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
    for q,path in core.read_cases(root.parent/"sequence-v39/data/manifest.jsonl"):
        cache[q["case_id"]] = pack(processor,q,path)
    logs = []
    for num,(epoch,pair) in enumerate(schedule(rows,plan,"sequence"),1):
        opt.zero_grad(set_to_none=True)
        ids,tokens,losses = [],[],[]
        for q in pair:
            batch,n = cache[q["case_id"]]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                ce = model(**{k:v.to("cuda:0") for k,v in batch.items()},use_cache=False).loss
            (ce/3).backward()
            ids.append(q["case_id"])
            tokens.append(n)
            losses.append(ce.item())
            del ce
        if num==1:
            vision.check_gradients(model)
        grad = torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,ids=ids,tokens=tokens,ce=losses,gradient_norm_before_clip=grad))
        if num % 24 == 0:
            print(arm, num, flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-then
    after=vision.model_hashes(model)
    dest.mkdir(parents=True)
    model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
    info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["parent"],
                seed=plan["seed"],training_cases=len(cache),steps=len(logs),supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                trainable_parameters=sum(v.numel() for k,v in params),
                lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,accumulation=3,gradient_checkpointing="non-reentrant",
                               peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                parameter_sha256_before=before["all"],parameter_sha256_after=after["all"],
                factors_before=before,factors_after=after,first_step_visual_gradient_check=True,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
    (dest/"train-receipt.json").write_bytes(encode(info))
    verify(root,False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--parent",type=Path)
    cli.add_argument("--model-snapshot",type=Path)
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    if args.replay and not (args.parent or args.model_snapshot):
        verify(args.root,True)
    elif args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.model_snapshot.resolve(),args.parent.resolve())
    else:
        cli.error("provide either --replay or both input directories")
