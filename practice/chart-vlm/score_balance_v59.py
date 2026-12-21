"""Keep category and numeric questions alongside both direct difference strata."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import shutil
import time

from score_binding_v55 import (P, PARENT, DAY, SOURCE, V3, archive, check, encode, lines, load, model_digest,
                               read, rebuild, screen, sha, source_order, verify_saved)
from score_replay_v57 import image, scene_labels

START = DAY/"unit-v58/train/unit/train-receipt.json"
ORDER = ["balance-v59"]
STOPS = {"balance-v59":{"s032":32,"s008":8}}
CONFIG = {"balance-v59":(4e-6,(.25,.25,.25,.25))}
SOURCES = ("pairs-v49","pairs-v49","mid-v50","recall-v51")


def plan_file(root):
    check(root.name in ORDER,"unknown run")
    return P/"balance-plan-v59.json"


def training_sequence(root,create=False):
    check(root.name in ORDER,"unknown trial")
    pool={q["case_id"]:q for q in read(SOURCE)}
    first=list(source_order())[16:48]
    mid=read(DAY/"mid-v50/data/manifest.jsonl")[:128]
    marked=read(DAY/"recall-v51/data/manifest.jsonl")
    rng=random.Random(608)
    blocks=[[] for _ in range(8)]
    for kind in ("bar","line"):
        for tick in (10,20):
            cat=[q for q in first if q["chart_type"]==kind and q["tick_step"]==tick]
            plain=[mid[i:i+4]for i in range(0,128,4) if mid[i]["chart_type"]==kind and mid[i]["tick_step"]==tick]
            labelled=[r for r in marked if r["tick_step"]==tick and r["chart_type"]==kind]
            rng.shuffle(plain)
            rng.shuffle(labelled)
            # Distinct labelled images, preferring sub-tick gaps before longer ones.
            labelled.sort(key=lambda r:r["expected"]>=tick)
            used=set()
            for n in range(8):
                pre=cat[n]["case_id"].removesuffix("-diff")
                a=pool[pre+"-highest"]
                b=pool[pre+("-high" if n%2==0 else "-low")]
                c=image(plain[n][0 if n%2==0 else 2+(n//2)%2])
                d=next(q for q in labelled if q["image_sha256"] not in used and q["image_sha256"]!=a["image_sha256"])
                used.add(d["image_sha256"])
                blocks[n].append([dict(q,modality="image",source_case=q["case_id"],source_trial=src)
                                  for q,src in zip((a,b,c,d),SOURCES,strict=True)])
    rows=[]
    for block in blocks:
        rng.shuffle(block)
        rows.extend(q for step in block for q in step)
    groups(rows,root.name)
    raw=lines(rows)
    audit=dict(scope="Training only. All sources frozen before v55.",manifest=hashlib.sha256(raw).hexdigest(),
               sources={k:sha(DAY/k/"data/manifest.jsonl")for k in sorted(set(SOURCES))},steps=32,questions=len(rows),
               unique_images=len({q["image_sha256"] for q in rows}),source_cases=len(rows),
               categories=dict(Counter(q["task"]+("-marked" if q["value_labels"] else "-plain")for q in rows)),
               gaps={src:dict(sorted(Counter(r["expected"] for r in rows if r["source_trial"]==src).items()))
                     for src in SOURCES[2:]})
    archive(root/"data",{"manifest.jsonl":raw,"audit.json":encode(audit)},not create)
    return rows


def groups(rows,name):
    check(name in ORDER and len(rows)==len({r["case_id"] for r in rows})==128,"wrong question count")
    chunks=[rows[i:i+4] for i in range(0,len(rows),4)]
    for batch in chunks:
        a,b,c,d=batch
        check(all(q["case_id"]==q["source_case"] and q["split"]=="train" and q["source_trial"]==src and
                  q["modality"]=="image" for q,src in zip(batch,SOURCES,strict=True)) and
              len({(q["chart_type"],q["tick_step"])for q in batch})==1,"source or stratum")
        check(a["task"]=="highest" and a["unit"] is None and b["task"]=="read" and b["unit"] and
              a["image_sha256"]==b["image_sha256"] and d["image_sha256"]!=a["image_sha256"],"category pair")
        check(not c["value_labels"] and d["value_labels"] and
              all(q["task"]=="difference" and q["operands"][0]-q["operands"][1]==q["expected"]>0
                  for q in (c,d)),"direct comparison mismatch")
    return chunks


def inputs(root,images=False):
    plan=load(plan_file(root))
    for path,value in plan["inputs"].items():
        check(sha(P/path)==value,"changed dependency: "+path)
    ref=load(START)
    trial=root.name
    prior=DAY/"unit-v58"
    valid={"dev.json":"may_check_transfer","transfer.json":"may_check_reload",
           "reload.json":"may_check_regression","regression.json":"may_open_fresh"}
    for file,flag in valid.items():
        path=prior/"scores"/file
        if not load(path)[flag]:
            check((file,flag,sha(path))==(plan["previous_stop"],plan["previous_gate"],plan["previous_digest"]),
                  "invalid prior evidence")
            break
    else:
        raise ValueError("previous trial still eligible")
    rows=training_sequence(root)
    lr,weights=CONFIG[trial]
    check(plan["parent"]==load(PARENT/"train/contrast/train-receipt.json")["artifact_sha256"] and plan["initial"]==ref["artifact_sha256"] and
          plan["candidate"]==trial.split("-")[0] and plan["stops"]==STOPS[trial] and plan["arms"]==list(STOPS[trial])
          and plan["lr"]==lr and tuple(plan["weights"])==weights and plan["seed"]==ref["seed"] and
          plan["training_cases"]==len(rows) and plan["steps"]==len(groups(rows,trial)) and plan["epochs"]==1 and
          plan["manifest"]==sha(root/"data/manifest.jsonl") and plan["audit"]==sha(root/"data/audit.json"),
          "plan drift")
    if images:
        check(sha(root.parent/"pairs-v49/data/manifest.jsonl")==sha(SOURCE),"v49 data drift")
    return plan,rows,ref


def receipt(root,arm,plan,rows,ref,replay):
    dest=root/"train"/arm
    run=load(dest/"train-receipt.json")
    n=STOPS[root.name][arm]
    weights=plan["weights"]
    for field in ("model_id","revision","weight_sha256","lora","seed"):
        check(run[field]==ref[field],"changed control: "+field)
    check(run["execution"]==dict(ref["execution"],accumulation=len(weights)) and
          run["parameter_sha256_before"]==ref["parameter_sha256_after"] and
          run["parent"]==ref["artifact_sha256"] and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0) and run["trainable_parameters"]==3407872,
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
    before=model_digest(params)
    check(before==ref["parameter_sha256_after"] and len(params)==232,"wrong starting factors")
    opt=torch.optim.AdamW([v for _,v in params],lr=plan["lr"],weight_decay=0)
    pack=rebuild(core.make_batch)
    paths={q["image_sha256"]:path for folder in ("pairs-v49","mid-v50")
           for q,path in core.read_cases(root.parent/folder/"data/manifest.jsonl")}
    weights=plan["weights"]
    stops=STOPS[root.name]
    logs=[]
    for num,batch_rows in enumerate(groups(rows,root.name),1):
        opt.zero_grad(set_to_none=True)
        ce,tokens=[],[]
        for q,weight in zip(batch_rows,weights,strict=True):
            batch,n=pack(processor,q,paths[q["image_sha256"]])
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
        after=model_digest(params)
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
