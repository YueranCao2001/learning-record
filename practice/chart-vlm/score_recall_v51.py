"""Rehearse both endpoints from each training scene on labelled training charts."""
import argparse
import math
from pathlib import Path
import random
import shutil
import time

from score_pairs_v49 import (P, V3, PARENT, archive, check, encode, load,
                             rebuild, screen, sha, verify_saved)
from transfer_layout_v19 import read, lines

PLAN=P/"recall-plan-v51.json"
NAMES=PARENT.parent/"mid-v50/train/mid/train-receipt.json"
STOPS={"s128":128,"s064":64,"s032":32,"s016":16}


def inputs(root,images=False):
    plan=load(PLAN)
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest,"changed dependency: "+path)
    rows=build(root)
    ref=load(NAMES)
    check(plan["initial"]==ref["artifact_sha256"] and
          plan["parent"]==load(PARENT/"train/contrast/train-receipt.json")["artifact_sha256"],
          "wrong starting adapter or reference")
    check(not load(PARENT.parent/"mid-v50/scores/transfer.json")["may_check_reload"],"unexpected v50 outcome")
    check(sha(root/"data/manifest.jsonl")==plan["manifest"] and sha(root/"data/audit.json")==plan["audit"] and
          plan["candidate"]=="recall" and plan["stops"]==STOPS and plan["arms"]==list(STOPS) and
          plan["lr"]==1.2e-5 and plan["seed"]==ref["seed"] and
          plan["training_cases"]==len(rows)==plan["steps"]==128 and plan["epochs"]==1,"training plan drift")
    return plan,rows,ref


def build(root,create=False):
    from itertools import combinations
    from build_mid_v50 import exclusions
    import hashlib
    source=PARENT.parent/"pairs-v49/data/manifest.jsonl"
    check(sha(source)==load(P/"pairs-plan-v49.json")["manifest"],"wrong source")
    originals=[r for r in read(source) if r["value_labels"] and r["task"]=="difference"]
    blocked=exclusions()
    used={tuple(q["operands"]) for q in originals}
    check(not used & blocked and len(used)==32,"source overlap")
    extra=[]
    for a,b in zip(originals[::2],originals[1::2],strict=True):
        check(a["pair_id"]==b["pair_id"] and a["values"]==b["values"] and
              a["view"]=="a" and b["view"]=="b","palette mismatch")
        values=a["values"]
        options=[]
        for i,j in combinations(sorted(range(5),key=values.__getitem__,reverse=True),2):
            pair=(values[i],values[j])
            if pair in used or pair in blocked:
                continue
            # Prefer a new short difference sharing one endpoint, with a different answer.
            key=(pair[0]-pair[1]==a["expected"], len(set((i,j))&set(a["indices"]))!=1,pair[0]-pair[1],i,j)
            options.append((key,i,j))
        check(options,"no distinct difference")
        _,i,j=min(options)
        used.add((values[i],values[j]))
        for r in (a,b):
            high,low=r["labels"][i],r["labels"][j]
            extra.append(dict(r,case_id=r["case_id"]+"-other",indices=[i,j],
                              operand_labels=[high,low],operands=[values[i],values[j]],
                              question=f"读图计算，{high}比{low}多多少{r['unit']}？", expected=values[i]-values[j]))
    rows=originals+extra
    check(len(rows)==len({q["case_id"] for q in rows})==128 and len(used)==64 and
          len({q["image_sha256"] for q in rows})==64 and
          all(r["split"]=="train" and r["expected"]==r["operands"][0]-r["operands"][1] for r in rows),
          "rehearsal drift")
    data=lines(rows)
    audit=dict(source=sha(source),manifest=hashlib.sha256(data).hexdigest(),images=64,questions=128,
               changed_answers=sum(a["expected"]!=b["expected"] for a,b in zip(originals,extra,strict=True)),
               shared_one_endpoint=sum(len(set(a["indices"])&set(b["indices"]))==1
                                       for a,b in zip(originals,extra,strict=True)),
               target_overlap_v3_to_v5=len(used & blocked),
               description="Two direct questions per labelled v49 training chart. No new images.")
    archive(root/"data",{"manifest.jsonl":data,"audit.json":encode(audit)},not create)
    return rows


def schedule(rows,seed):
    result=rows.copy()
    random.Random(seed).shuffle(result)
    return result


def receipt(root,arm,plan,rows,ref,replay):
    dest=root/"train"/arm
    run=load(dest/"train-receipt.json")
    for field in ("model_id","revision","weight_sha256","trainable_parameters","lora","execution",
                  "seed"):
        check(run[field]==ref[field],"changed control: "+field)
    check(run["parameter_sha256_before"]==ref["parameter_sha256_after"] and
          run["parent"]==ref["artifact_sha256"] and run["optimizer"]==dict(ref["optimizer"],lr=plan["lr"]),
          "rehearsal lineage drift")
    check(run["arm"]==arm and run["plan"]==sha(PLAN) and run["trainer_sha256"]==sha(Path(__file__)) and
          run["manifest_sha256"]==plan["manifest"] and run["training_cases"]==run["steps"]==STOPS[arm] and
          run["parameter_sha256_after"]!=run["parameter_sha256_before"] and
          run["artifact_sha256"]["adapter_config.json"]==ref["artifact_sha256"]["adapter_config.json"] and
          set(run["artifact_sha256"])==set(ref["artifact_sha256"]),"changed run")
    count=0
    for n,(q,step) in enumerate(zip(schedule(rows,plan["seed"])[:STOPS[arm]],run["step_logs"],strict=True),1):
        check(step["step"]==n and step["case_id"]==q["case_id"] and 0<step["supervised_tokens"]<64 and
              all(math.isfinite(step[k]) and step[k]>=0 for k in ("loss","gradient_norm_before_clip")),"step drift")
        count+=step["supervised_tokens"]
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
    verify_saved(start,load(NAMES))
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
    for num,q in enumerate(schedule(rows,plan["seed"]),1):
        batch,n=pack(processor,q,paths[q["case_id"]])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model(**batch.to("cuda:0"),use_cache=False).loss
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,case_id=q["case_id"],loss=loss.item(),supervised_tokens=n,
                         gradient_norm_before_clip=norm))
        del batch,loss
        if num%16==0:
            print("step",num,round(logs[-1]["loss"],5),flush=True)
        if num not in STOPS.values():
            continue
        arm=next(k for k,v in STOPS.items() if v==num)
        dest=root/"train"/arm
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-then
        after=core.parameter_digest(params)
        dest.mkdir(parents=True)
        model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
        info=dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                  trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["initial"],
                  seed=plan["seed"],training_cases=num,steps=num,supervised_tokens=sum(r["supervised_tokens"] for r in logs),
                  optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0),
                  trainable_parameters=sum(v.numel() for k,v in params),
                  lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                  execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,gradient_checkpointing="non-reentrant",
                                 peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                  parameter_sha256_before=before,parameter_sha256_after=after,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                  artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
        (dest/"train-receipt.json").write_bytes(encode(info))
        receipt(root,arm,plan,rows,ref,False)


def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    runs = {k:receipt(root,k,plan,rows,parent,replay) for k in STOPS}
    check(all(r["step_logs"]==runs["s128"]["step_logs"][:n] for k,n in STOPS.items()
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
    dst = root/"train/recall"
    if not replay:
        dst.mkdir(parents=True)
        shutil.copyfile(src/"train-receipt.json",dst/"train-receipt.json")
        shutil.copytree(src/"adapter",dst/"adapter")
        shutil.copytree(root/"dev"/winner,root/"dev/recall")
    check(sha(src/"train-receipt.json")==sha(dst/"train-receipt.json")
          and all(sha(root/"dev"/winner/k)==sha(root/"dev/recall"/k) for k in ("predictions.jsonl","run-receipt.json")),
          "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()), "copied adapter drift")
    report,paired = screen(dict(base=V3/"dev/base",parent=PARENT/"dev/contrast",recall=root/"dev/recall"),
                           dict(parent=plan["parent"],recall=adapters[winner]),settings)
    check(report["original"]["checks"]["parent"]==load(PARENT/"scores/dev.json")["original"]["checks"]["contrast"],
          "parent development drift")
    check(report["original"]["checks"]["recall"]==trial["original"]["checks"][winner],"winner drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    report.update(candidate="recall",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/checkpoints.json"),
                  adapters=dict(parent=plan["parent"],recall=adapters[winner]),
                  receipts={"recall":sha(dst/"train-receipt.json")},may_check_transfer=True)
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
