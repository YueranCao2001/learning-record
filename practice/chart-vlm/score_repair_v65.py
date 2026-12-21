"""Rehearse unlabelled endpoint reads from the terminal v50 weights, independently of v48."""
import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import shutil
import time

from score_pairs_v49 import (P, V3, PARENT, archive, check, encode, load,
                             rebuild, screen, sha, verify_saved)
from transfer_layout_v19 import read, lines

PLAN=P/"repair-plan-v65.json"
DAY=PARENT.parent
START=DAY/"mid-v50/train/s264/train-receipt.json"
SOURCE=DAY/"pairs-v49/data/manifest.jsonl"
CONTROL=DAY/"center-v64"
STOPS={"repair-v65":{"s032":32,"s008":8}}


def plan_file(root):
    check(root.name in STOPS,"unknown trial")
    return PLAN


def inputs(root,images=False):
    plan=load(plan_file(root))
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest,"changed dependency: "+path)
    rows=build(root)
    ref=load(START)
    check(plan["initial"]==ref["artifact_sha256"] and ref["steps"]==264 and
          plan["parent"]==load(PARENT/"train/contrast/train-receipt.json")["artifact_sha256"],
          "wrong starting adapter or reference")
    screen50=load(DAY/"mid-v50/scores/checkpoints.json")
    check(screen50["selected"]=="s132" and screen50["original"]["checks"]["s264"]["rank"][:3]==[6,11,5]
          and not screen50["original"]["checks"]["s264"]["eligible"],"v50 selection changed")
    veto=CONTROL/"scores/transfer.json"
    check(load(CONTROL/"scores/dev.json")["may_check_transfer"] and
          load(veto)["transfer_checks"]==dict(axis=True,labels=True,probes=False)
          and not load(veto)["may_check_reload"] and plan["previous_stop"]=="transfer.json"
          and plan["previous_gate"]=="may_check_reload" and plan["previous_digest"]==sha(veto),"v64 veto")
    stops=STOPS[root.name]
    check(sha(root/"data/manifest.jsonl")==plan["manifest"] and sha(root/"data/audit.json")==plan["audit"] and
          plan["candidate"]=="repair" and plan["stops"]==stops and plan["arms"]==list(stops) and
          plan["lr"]==8e-6 and plan["seed"]==ref["seed"] and plan["weights"]==[0.5,0.5] and
          plan["training_cases"]==len(rows)==2*plan["steps"]==64 and plan["epochs"]==1
          and plan["trainable_parameters"]==ref["trainable_parameters"]==3211264,"training plan drift")
    if images:
        check(sha(root.parent/"pairs-v49/data/manifest.jsonl")==sha(SOURCE),"local source drift")
    return plan,rows,ref


def build(root,create=False):
    check(root.name in STOPS and sha(SOURCE)==load(P/"pairs-plan-v49.json")["manifest"],"wrong source")
    pool=defaultdict(list)
    for r in read(SOURCE):
        if (r["split"]=="train" and r["task"]=="read" and not r["value_labels"]
                and r["view"]=="a" and r["role"]=="original"):
            pool[r["chart_type"],r["tick_step"]].append(r)
    check(len(pool)==4 and all(len(v)==24 for v in pool.values()),"incomplete strata")
    rows=[q for i in range(8) for key in sorted(pool) for q in pool[key][2*i:2*i+2]]
    check(len(rows)==len({q["case_id"] for q in rows})==64 and
          len({q["image_sha256"] for q in rows})==len({q["scene"] for q in rows})==32,"duplicate image")
    for high,low in zip(rows[::2],rows[1::2],strict=True):
        check(high["image_sha256"]==low["image_sha256"] and high["expected"]>low["expected"]
              and all(q["values"][q["point"]]==q["expected"] and q["labels"][q["point"]]==q["read_label"]
                      for q in (high,low)),"mismatched endpoints")
    data=lines(rows)
    audit=dict(source=sha(SOURCE),manifest=hashlib.sha256(data).hexdigest(),images=32,questions=64,
               selection="First eight original unlabelled charts per chart and tick, view a, high then low.",
               order=[list(key) for key in sorted(pool)])
    archive(root/"data",{"manifest.jsonl":data,"audit.json":encode(audit)},not create)
    return rows


def batches(rows):
    return list(zip(rows[::2],rows[1::2],strict=True))


def receipt(root,arm,plan,rows,ref,replay):
    dest=root/"train"/arm
    run=load(dest/"train-receipt.json")
    for field in ("model_id","revision","weight_sha256","trainable_parameters","lora",
                  "seed"):
        check(run[field]==ref[field],"changed control: "+field)
    check(run["execution"]==dict(ref["execution"],accumulation=2) and run["parameter_sha256_before"]==ref["parameter_sha256_after"] and
          run["parent"]==ref["artifact_sha256"] and run["optimizer"]==dict(ref["optimizer"],lr=plan["lr"]),
          "rehearsal lineage drift")
    check(run["arm"]==arm and run["plan"]==sha(PLAN) and run["trainer_sha256"]==sha(Path(__file__)) and
          run["manifest_sha256"]==plan["manifest"] and run["training_cases"]==2*run["steps"]==2*STOPS[root.name][arm] and
          run["parameter_sha256_after"]!=run["parameter_sha256_before"] and
          run["artifact_sha256"]["adapter_config.json"]==ref["artifact_sha256"]["adapter_config.json"] and
          set(run["artifact_sha256"])==set(ref["artifact_sha256"]),"changed run")
    count=0
    for n,(pair,step) in enumerate(zip(batches(rows)[:run["steps"]],run["step_logs"],strict=True),1):
        check(step["step"]==n and step["ids"]==[q["case_id"] for q in pair] and
              len(step["ce"])==len(step["tokens"])==2 and all(0<t<64 for t in step["tokens"]) and
              all(math.isfinite(x) and x>=0 for x in step["ce"]+[step["gradient_norm_before_clip"]]) and
              abs(sum(step["ce"])/2-step["loss"])<1e-6,"step drift")
        count+=sum(step["tokens"])
    check(run["supervised_tokens"]==count,"token count")
    if not replay:
        verify_saved(dest/"adapter",run)
    return run


def train(root,snapshot,start):
    import peft
    import torch
    import train_lora as core
    plan,rows,ref=inputs(root,True)
    check(not (root/"train").exists(),"use a new directory")
    verify_saved(start,load(START))
    check(snapshot.name==core.MODEL_REVISION and core.sha256(snapshot/"model.safetensors")==core.WEIGHTS_SHA256 and
          torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"snapshot or device")
    processor=core.AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    torch.manual_seed(plan["seed"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    then=time.perf_counter()
    base=core.Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                                             attn_implementation="sdpa",device_map={"":"cuda:0"})
    base.config.use_cache=False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model=peft.PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
    config=model.peft_config["default"]
    config.base_model_name_or_path=core.MODEL_ID
    config.revision=core.MODEL_REVISION
    model.train()
    params=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
    before=core.parameter_digest(params)
    check(before==ref["parameter_sha256_after"] and len(params)==224,"wrong starting factors")
    opt=torch.optim.AdamW([v for _,v in params],lr=plan["lr"],weight_decay=0)
    pack=rebuild(core.make_batch)
    directory=root.parent/"pairs-v49/data"
    images={q["image_sha256"]:path for q,path in core.read_cases(directory/"manifest.jsonl")}
    paths={q["case_id"]:images[q["image_sha256"]] for q in rows}
    logs=[]
    stops=STOPS[root.name]
    for num,pair in enumerate(batches(rows),1):
        opt.zero_grad(set_to_none=True)
        ce,tokens=[],[]
        for q in pair:
            batch,n=pack(processor,q,paths[q["case_id"]])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(**batch.to("cuda:0"),use_cache=False).loss
            (loss/2).backward()
            ce.append(loss.item())
            tokens.append(n)
            del batch,loss
        norm=torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,ids=[q["case_id"] for q in pair],ce=ce,tokens=tokens,
                         loss=sum(ce)/2,gradient_norm_before_clip=norm))
        if num%8==0:
            print("step",num,round(logs[-1]["loss"],5),flush=True)
        if num not in stops.values():
            continue
        arm=next(k for k,v in stops.items() if v==num)
        dest=root/"train"/arm
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-then
        after=core.parameter_digest(params)
        dest.mkdir(parents=True)
        model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
        info=dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                  trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["initial"],
                  seed=plan["seed"],training_cases=2*num,steps=num,supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                  optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0),
                  trainable_parameters=sum(v.numel() for k,v in params),
                  lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                  execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,accumulation=2,gradient_checkpointing="non-reentrant",
                                 peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                  parameter_sha256_before=before,parameter_sha256_after=after,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                  artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
        (dest/"train-receipt.json").write_bytes(encode(info))
        receipt(root,arm,plan,rows,ref,False)


def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    arm=plan["candidate"]
    stops=STOPS[root.name]
    runs = {k:receipt(root,k,plan,rows,parent,replay) for k in stops}
    check(all(r["step_logs"]==runs[next(iter(stops))]["step_logs"][:n] for k,n in stops.items()
              for r in [runs[k]]),"unmatched checkpoint prefix")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base")
    paths.update({k:root/"dev"/k for k in stops})
    adapters = {k:r["artifact_sha256"] for k,r in runs.items()}
    trial,details = screen(paths,adapters,settings)
    winner = trial["selected"]
    archive(root/"scores",{"checkpoints.json":encode(trial),"checkpoints.jsonl":details},replay)
    print("selected",winner,flush=True)
    if winner is None:
        out = dict(plan=sha(plan_file(root)),candidate=None,may_check_transfer=False,
                   selection=sha(root/"scores/checkpoints.json"),adapters=dict(parent=plan["parent"]))
        archive(root/"scores",{"dev.json":encode(out)},replay)
        return out
    src = root/"train"/winner
    dst = root/"train"/arm
    if not replay:
        dst.mkdir(parents=True)
        shutil.copyfile(src/"train-receipt.json",dst/"train-receipt.json")
        shutil.copytree(src/"adapter",dst/"adapter")
        shutil.copytree(root/"dev"/winner,root/"dev"/arm)
    check(sha(src/"train-receipt.json")==sha(dst/"train-receipt.json")
          and all(sha(root/"dev"/winner/k)==sha(root/"dev"/arm/k) for k in ("predictions.jsonl","run-receipt.json")),
          "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()), "copied adapter drift")
    report,paired = screen(dict(base=V3/"dev/base",parent=PARENT/"dev/contrast",**{arm:root/"dev"/arm}),
                           dict(parent=plan["parent"],**{arm:adapters[winner]}),settings)
    check(report["original"]["checks"]["parent"]==load(PARENT/"scores/dev.json")["original"]["checks"]["contrast"],
          "parent development drift")
    check(report["original"]["checks"][arm]==trial["original"]["checks"][winner],"winner drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    report.update(candidate=arm,checkpoint=winner,plan=sha(plan_file(root)),selection=sha(root/"scores/checkpoints.json"),
                  adapters=dict(parent=plan["parent"],**{arm:adapters[winner]}),
                  receipts={arm:sha(dst/"train-receipt.json")},may_check_transfer=True)
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--parent",type=Path)
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--build",action="store_true")
    action.add_argument("--model-snapshot",type=Path)
    action.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if bool(args.parent)!=bool(args.model_snapshot):
        parser.error("training needs both --model-snapshot and --parent")
    if args.build:
        build(args.root,create=True)
    elif args.model_snapshot:
        train(args.root,args.model_snapshot.resolve(),args.parent.resolve())
    else:
        development(args.root,args.replay)
