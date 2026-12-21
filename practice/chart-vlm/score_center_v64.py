"""Train on midpoint charts from v35, matching the eight whole-tick gap targets in v63."""
import argparse
import math
from pathlib import Path
import shutil
import time

import score_range_v63 as control
import vision_v48 as vision
from score_binding_v55 import (P, PARENT, DAY, SOURCE, V3, archive, check, encode, load,
                               rebuild, screen, sha)

START = PARENT/"train/contrast/train-receipt.json"
ORDER = ["center-v64"]
STOPS = {"center-v64":{"s032":32,"s008":8}}
CONFIG = {"center-v64":(5e-5,(.2,.2,.2,.2,.1,.1))}
HALF = P/"results/2026-12-17/half-v32/data/manifest.jsonl"
MID = DAY/"mid-v50/data/manifest.jsonl"
BASE = DAY/"balance-v59/data/manifest.jsonl"


def plan_file(root):
    check(root.name in ORDER,"unknown run")
    return P/"center-plan-v64.json"


CONTROL = DAY/"range-v63"
RULER = P/"results/2026-12-18/ruler-v35/data/manifest.jsonl"
BLOCKS = (3,7,0,1,2,4,5,6)


def sequence():
    from score_binding_v55 import read
    import score_endpoints_v61 as endpoints
    frozen=control.training_sequence(CONTROL)
    seen={q["image_sha256"] for q in frozen}
    pool=[q for q in read(RULER) if q["task"]=="difference" and q["split"]=="train"
          and not q["value_labels"] and q["position"]=="midpoint"]
    for i in (*range(12,16),*range(28,32)):
        pos=i*6
        orig=frozen[pos+2]
        role="near" if i<16 else "far"
        chosen=next(q for q in pool if q["role"]==role and q["image_sha256"] not in seen
                    and all(q[k]==orig[k] for k in ("chart_type","tick_step","expected")))
        seen.add(chosen["image_sha256"])
        values=chosen["values"]
        check(len(set(values))==len(values)==5 and
              all(2*(v%chosen["tick_step"])==chosen["tick_step"] for v in values),"not midpoint")
        q=dict(chosen,indices=[values.index(v) for v in chosen["operands"]],modality="image",
               source_trial="ruler-v35",source_case=chosen["case_id"])
        frozen[pos+2]=q
        frozen[pos+4:pos+6]=[endpoints.extend(q,j) for j in (0,1)]
    return [q for block in BLOCKS for q in frozen[24*block:24*(block+1)]]


def groups(rows,name):
    check(name in ORDER and len(rows)==len({q["case_id"] for q in rows})==192,"duplicate or missing task")
    check(rows==sequence(),"schedule or source changed")
    return [rows[j:j+6] for j in range(0,len(rows),6)]


def training_sequence(root,create=False):
    from collections import Counter
    from score_binding_v55 import lines
    from hashlib import sha256
    rows=sequence()
    batches=groups(rows,root.name)
    counts=Counter()
    for _,_,q,_,hi,lo in batches:
        gap,tick=q["expected"],q["tick_step"]
        check(hi["expected"]-lo["expected"]==gap and
              hi["image_sha256"]==lo["image_sha256"]==q["image_sha256"],"endpoints changed")
        counts["short" if gap<tick else "whole" if gap%tick==0 else "long_fraction"]+=1
    check(counts=={"short":12,"whole":8,"long_fraction":12},"bad coverage")
    raw=lines(rows)
    audit=dict(scope="Move the eight whole-tick groups to the front. Match chart type, tick and gap using v35 midpoint training charts.",
               manifest=sha256(raw).hexdigest(),questions=len(rows),steps=len(batches),plain=dict(counts),
               unique_images=len({q["image_sha256"] for q in rows}),source=sha(RULER),blocks=list(BLOCKS),
               source_cases=dict(Counter(q["source_trial"] for q in rows)),
               control=sha(CONTROL/"data/manifest.jsonl"),replaced=[q["case_id"]for q in rows[2:48:6]])
    archive(root/"data",{"manifest.jsonl":raw,"audit.json":encode(audit)},not create)
    return rows


def verify_saved(folder,run):
    control.verify_saved(folder,run)
    check(vision.saved_hashes(folder)==run["factors_after"],"frozen or trainable factor mismatch")


def inputs(root,images=False):
    plan=load(plan_file(root))
    for path,value in plan["inputs"].items():
        check(sha(P/path)==value,"changed dependency: "+path)
    ref=load(START)
    trial=root.name
    prior=CONTROL
    valid={"dev.json":"may_check_transfer","transfer.json":"may_check_reload",
           "reload.json":"may_check_regression","regression.json":"may_open_fresh"}
    for file,flag in valid.items():
        path=prior/"scores"/file
        if not load(path)[flag]:
            check(file=='regression.json' and load(path)['regression']=={'v3':True,'v4':True,'v5':False},'missing v63 veto')
            check((file,flag,sha(path))==(plan["previous_stop"],plan["previous_gate"],plan["previous_digest"]),
                  "invalid prior evidence")
            break
    else:
        raise ValueError("previous trial still eligible")
    rows=training_sequence(root)
    previous = load(CONTROL/"train/s032/train-receipt.json")
    check(previous["parent"] == ref["artifact_sha256"] and previous["steps"] == 32
          and previous["optimizer"]["lr"] == plan["lr"] and plan["trainable_parameters"] == vision.TRAINABLE and previous["seed"] == plan["seed"]
          and previous["parameter_sha256_before"] == ref["parameter_sha256_after"], "control mismatch")
    lr,weights=CONFIG[trial]
    check(plan["parent"]==load(PARENT/"train/contrast/train-receipt.json")["artifact_sha256"] and plan["initial"]==ref["artifact_sha256"] and
          plan["candidate"]==trial.split("-")[0] and plan["stops"]==STOPS[trial] and plan["arms"]==list(STOPS[trial])
          and plan["lr"]==lr and tuple(plan["weights"])==weights and plan["seed"]==ref["seed"] and
          plan["training_cases"]==len(rows) and plan["steps"]==len(groups(rows,trial)) and plan["epochs"]==1 and
          plan["manifest"]==sha(root/"data/manifest.jsonl") and plan["audit"]==sha(root/"data/audit.json"),
          "plan drift")
    if images:
        for folder,source in (("../chart-vlm-20261218/ruler-v35",RULER),("pairs-v49",SOURCE),("mid-v50",MID),("../chart-vlm-20261217/half-v32",HALF)):
            check(sha(root.parent/folder/"data/manifest.jsonl")==sha(source),"training source drift")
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
          run["parent"]==ref["artifact_sha256"] and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0) and run["trainable_parameters"]==vision.TRAINABLE,
          "wrong optimizer or lineage")
    check(run["arm"]==arm and run["plan"]==sha(plan_file(root)) and run["trainer_sha256"]==sha(Path(__file__)) and
          run["manifest_sha256"]==plan["manifest"] and run["training_cases"]==n*len(weights) and run["steps"]==n and
          run["parameter_sha256_after"]!=run["parameter_sha256_before"] and
          run["artifact_sha256"]["adapter_config.json"]==ref["artifact_sha256"]["adapter_config.json"] and
          set(run["artifact_sha256"])==set(ref["artifact_sha256"]),"changed run")
    before,after=run["factors_before"],run["factors_after"]
    check(before==ref["factors_after"] and before["language"]==after["language"]==vision.PARENT_PARAMETERS
          and before["vision"]!=after["vision"] and run["first_step_visual_gradient_check"] is True
          and before["all"]==run["parameter_sha256_before"] and after["all"]==run["parameter_sha256_after"],
          "unexpected change to the frozen language adapter or missing visual update")
    ref_run=load(CONTROL/"train/s032/train-receipt.json")
    check(len(ref_run["step_logs"])==32 and run["optimizer"]==ref_run["optimizer"],"optimizer mismatch")
    for i,step in enumerate(run["step_logs"]):
        original=ref_run["step_logs"][4*BLOCKS[i//4]+i%4]
        for j in range(6):
            if i<8 and j in (2,4,5):
                check(original["ids"][j]!=step["ids"][j],"missing replacement")
            else:
                check(original["ids"][j]==step["ids"][j] and original["tokens"][j]==step["tokens"][j],
                      "control drift")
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
    for name,param in model.named_parameters():
        param.requires_grad_(name in vision.VISION)
    params=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
    start_factors=vision.model_hashes(model)
    before=start_factors["all"]
    check(start_factors==ref["factors_after"] and len(params)==8 and
          sum(v.numel() for _,v in params)==vision.TRAINABLE, "wrong starting factors")
    opt=torch.optim.AdamW([v for _,v in params],lr=plan["lr"],weight_decay=0)
    pack=rebuild(core.make_batch)
    paths={q["image_sha256"]:path for folder in ("../chart-vlm-20261218/ruler-v35","pairs-v49","mid-v50","../chart-vlm-20261217/half-v32")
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
        if num == 1:
            vision.check_gradients(model)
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
        end_factors=vision.model_hashes(model)
        after=end_factors["all"]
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
                  factors_before=start_factors,factors_after=end_factors,first_step_visual_gradient_check=True,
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
