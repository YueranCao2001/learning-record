"""Mixed updates and matched coarse/dense training. Only frozen development gates select."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import shutil
import time

from score_pairs_v49 import (P, V3, PARENT, archive, check, encode, load,
                             rebuild, screen, sha, verify_saved)
from transfer_layout_v19 import read, lines

DAY=PARENT.parent
START=DAY/"mid-v50/train/mid/train-receipt.json"
STOPS={"mix-v52":{"s032":32,"s008":8},"scale-v53":{"s064":64,"s016":16},
       "final-v54":{"s032":32,"s008":8}}
ORDER=list(STOPS)
SOURCES=("pairs-v49","mid-v50","recall-v51")
CONFIG={"mix-v52":(8e-6,(.40,.35,.25)), "scale-v53":(5e-6,(.4,.4,.2)),
        "final-v54":(5e-6,(.25,.25,.25,.25))}


def plan_file(root):
    check(root.name in STOPS,"unknown trial")
    return P/(root.name.replace("-v","-plan-v")+".json")


def training_sequence(root,create=False):
    name=root.name
    if name=="scale-v53":
        from build_scale_v53 import build
        check(not create,"render v53 with build_scale_v53.py")
        rows=build(root)
        check(len(rows)==192 and all([q["task"] for q in rows[i:i+3]]==["read","read","difference"]
                                     for i in range(0,192,3)), "inconsistent scene order")
        return rows
    rng=random.Random(608)
    inputs=[DAY/src/"data/manifest.jsonl" for src in SOURCES]
    if name=="final-v54":
        inputs.append(DAY/"scale-v53/data/manifest.jsonl")
    pools=[]
    for i,path in enumerate(inputs):
        data=read(path)
        if i==0:
            data=[r for r in data if r["task"]=="read" and not r["value_labels"]]
        elif i==1:
            data=[r for r in data[:128] if r["expected"]==r["tick_step"]//2-1]
        elif i==2:
            check(all(r["value_labels"] and r["task"]=="difference" for r in data),"wrong marked pool")
        else:
            data=[r for r in data if r["view"]=="dense" and r["task"]=="read"]
        pool=[]
        for kind in ("bar","line"):
            for tick in (10,20):
                group=[r for r in data if r["chart_type"]==kind and r["tick_step"]==tick]
                rng.shuffle(group)
                unique={}
                for q in group:
                    unique.setdefault(q["image_sha256"],q)
                check(len(unique)>=8,"insufficient training coverage")
                pool.append(list(unique.values())[:8])
        pools.append([dict(q) for block in zip(*pool,strict=True) for q in block])
    # Keep the four chart/scale strata balanced even at an early checkpoint.
    rows=[]
    for k in range(32):
        group=[pools[0][k],pools[2][k],pools[1][k]]
        if len(pools)==4:
            group.append(pools[3][k])
        rows.extend(group)
    check(len({r["case_id"] for r in rows})==len(rows) and all(r["split"]=="train" for r in rows),"leak or duplicate")
    payload=lines(rows)
    audit=dict(scope="Training only. Old images and targets are copied without changes.",
               manifest=hashlib.sha256(payload).hexdigest(),questions=len(rows),steps=32,
               unique_images=len({r["image_sha256"] for r in rows}),
               sources={path.relative_to(P).as_posix():sha(path) for path in inputs},
               categories=dict(Counter(r["task"]+("-marked" if r["value_labels"] else "-plain") for r in rows)))
    archive(root/"data",{"manifest.jsonl":payload,"audit.json":encode(audit)},not create)
    return rows


def groups(rows,name):
    width=len(CONFIG[name][1])
    check(len(rows)==width*max(STOPS[name].values()) and all(q["split"]=="train" for q in rows),
          "non-training row or invalid batch count")
    ordered=[rows[i:i+width] for i in range(0,len(rows),width)]
    if name=="scale-v53":
        rng=random.Random(608)
        blocks=list(zip(ordered[::2],ordered[1::2],strict=True))
        rng.shuffle(blocks)
        ordered=[]
        for a,b in blocks:
            check(a[0]["scene"]==b[0]["scene"] and a[0]["view"]!=b[0]["view"],"unpaired scale")
            ordered.extend((a,b) if rng.randrange(2) else (b,a))
    return ordered


def inputs(root,images=False):
    plan=load(plan_file(root))
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest,"changed dependency: "+path)
    name=root.name
    rows=training_sequence(root)
    ref=load(START)
    check(plan["initial"]==ref["artifact_sha256"] and ref["arm"]=="s132" and
          plan["parent"]==load(PARENT/"train/contrast/train-receipt.json")["artifact_sha256"],
          "wrong initialization or reference")
    prior=DAY/("recall-v51" if name==ORDER[0] else ORDER[ORDER.index(name)-1])
    stop=prior/"scores"/plan["previous_stop"]
    check(sha(stop)==plan["previous_digest"] and not load(stop)[plan["previous_gate"]],"expected prior veto")
    lr,weights=CONFIG[name]
    check(sha(root/"data/manifest.jsonl")==plan["manifest"] and sha(root/"data/audit.json")==plan["audit"] and
          plan["candidate"]==name.split("-")[0] and plan["stops"]==STOPS[name] and plan["arms"]==list(STOPS[name])
          and plan["lr"]==lr and tuple(plan["weights"])==weights and plan["seed"]==ref["seed"] and
          plan["training_cases"]==len(rows) and plan["steps"]==len(groups(rows,name)) and plan["epochs"]==1,
          "training plan drift")
    return plan,rows,ref


def receipt(root,arm,plan,rows,ref,replay):
    dest=root/"train"/arm
    run=load(dest/"train-receipt.json")
    n=STOPS[root.name][arm]
    weights=plan["weights"]
    for field in ("model_id","revision","weight_sha256","trainable_parameters","lora","seed"):
        check(run[field]==ref[field],"changed control: "+field)
    check(run["execution"]==dict(ref["execution"],accumulation=len(weights)) and
          run["parameter_sha256_before"]==ref["parameter_sha256_after"] and
          run["parent"]==ref["artifact_sha256"] and run["optimizer"]==dict(ref["optimizer"],lr=plan["lr"]),
          "wrong optimizer or lineage")
    check(run["arm"]==arm and run["plan"]==sha(plan_file(root)) and run["trainer_sha256"]==sha(Path(__file__)) and
          run["manifest_sha256"]==plan["manifest"] and run["training_cases"]==n*len(weights) and run["steps"]==n and
          run["parameter_sha256_after"]!=run["parameter_sha256_before"] and
          run["artifact_sha256"]["adapter_config.json"]==ref["artifact_sha256"]["adapter_config.json"] and
          set(run["artifact_sha256"])==set(ref["artifact_sha256"]),"changed run")
    count=0
    for i,(batch,step) in enumerate(zip(groups(rows,root.name)[:n],run["step_logs"],strict=True),1):
        check(step["step"]==i and step["ids"]==[r["case_id"] for r in batch] and
              len(step["tokens"])==len(step["ce"])==len(weights) and all(0<t<64 for t in step["tokens"]) and
              all(math.isfinite(t) and t>=0 for t in step["ce"]+[step["gradient_norm_before_clip"]]) and
              abs(step["loss"]-sum(x*w for x,w in zip(step["ce"],weights,strict=True)))<1e-5,"update drift")
        count+=sum(step["tokens"])
    check(run["supervised_tokens"]==count,"token count")
    if not replay:
        verify_saved(dest/"adapter",run)
    return run


def image_map(root,rows,reader):
    dirs={"mix-v52":["pairs-v49","mid-v50"],"scale-v53":["scale-v53"],
          "final-v54":["pairs-v49","mid-v50","scale-v53"]}[root.name]
    images={}
    for folder in dirs:
        for q,path in reader(root.parent/folder/"data/manifest.jsonl"):
            images[q["image_sha256"]]=path
    return {r["case_id"]:images[r["image_sha256"]] for r in rows}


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
    paths=image_map(root,rows,core.read_cases)
    weights=plan["weights"]
    stops=STOPS[root.name]
    logs=[]
    for num,batch_rows in enumerate(groups(rows,root.name),1):
        opt.zero_grad(set_to_none=True)
        ce,tokens=[],[]
        for q,weight in zip(batch_rows,weights,strict=True):
            batch,n=pack(processor,q,paths[q["case_id"]])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(**batch.to("cuda:0"),use_cache=False).loss
            (loss*weight).backward()
            ce.append(loss.item())
            tokens.append(n)
            del batch,loss
        norm=torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,ids=[r["case_id"] for r in batch_rows],tokens=tokens,ce=ce,
                         loss=sum(v*w for v,w in zip(ce,weights,strict=True)),gradient_norm_before_clip=norm))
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
                  trainer_sha256=sha(Path(__file__)),plan=sha(plan_file(root)),manifest_sha256=plan["manifest"],parent=plan["initial"],
                  seed=plan["seed"],training_cases=num*len(weights),steps=num,supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                  optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0),
                  trainable_parameters=sum(v.numel() for k,v in params),
                  lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                  execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,accumulation=len(weights),gradient_checkpointing="non-reentrant",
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
        training_sequence(args.root,create=True)
    elif args.model_snapshot:
        train(args.root,args.model_snapshot.resolve(),args.parent.resolve())
    else:
        development(args.root,args.replay)
