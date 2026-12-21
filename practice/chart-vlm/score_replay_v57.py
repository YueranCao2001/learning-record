"""Replay matched short/whole visual gaps, with named single-point supervision."""
import argparse
import ast
from collections import Counter
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import random
import shutil
import time

from score_binding_v55 import (P, PARENT, START, DAY, V3, archive, check, encode, lines, load,
                               model_digest, read, rebuild, screen, sha, text_batch, verify_saved)

SOURCE = DAY/"mid-v50/data/manifest.jsonl"
ORDER = ["replay-v57"]
STOPS = {"replay-v57":{"s032":32,"s008":8}}
CONFIG = {"replay-v57":(5e-6,(.25,.25,.25,.25))}


def plan_file(root):
    check(root.name in ORDER,"unexpected trial")
    return P/"replay-plan-v57.json"


@lru_cache(maxsize=1)
def sources():
    # Extract literal training labels without importing Pillow into the replay process.
    tree=ast.parse((P/"build_difference_v3.py").read_text(encoding="utf8"))
    groups, = (s.value for s in tree.body if isinstance(s,ast.Assign) and
               any(getattr(k,"id",None)=="SOURCES" for k in s.targets))
    train, = (v for k,v in zip(groups.keys,groups.values,strict=True) if ast.literal_eval(k)=="train")
    data={}
    for node in ast.walk(train):
        if isinstance(node,ast.Call) and getattr(node.func,"id",None)=="Source":
            key,_,unit,labels=map(ast.literal_eval,node.args)
            check(key not in data and len(set(labels))==5,"ambiguous labels")
            data[key]=(unit,labels)
    check(len(data)==6,"unexpected training categories")
    return data


def scene_labels(src):
    unit,labels=sources()[src["source_group"]]
    check(unit==src["unit"],"unit drift")
    return list(labels)


def image(q):
    labels=scene_labels(q)
    idx=[labels.index(label) for label in q["operand_labels"]]
    check([q["values"][i] for i in idx]==q["operands"] and q["operands"][0]-q["operands"][1]==q["expected"]
          and q["split"]=="train" and q["task"]=="difference" and not q["value_labels"],"invalid source")
    return dict(q,source_case=q["case_id"],labels=labels,indices=idx,modality="image")


def named(q,which):
    index=q["indices"][which]
    unit=q["unit"]
    stem="，".join(f"{a}有{b}{unit}" for a,b in zip(q["labels"],q["values"],strict=True))
    name=q["labels"][index]
    out=dict(q,modality="text",task="read",point=index,read_label=name,expected=q["values"][index],
             case_id=q["case_id"]+"-read",order=list(range(5)),question=f"{stem}。{name}有多少{unit}？")
    out.pop("operands")
    out.pop("operand_labels")
    return out


def training_sequence(root,create=False):
    check(root.name=="replay-v57","unregistered trial")
    refs=read(SOURCE)[:128]
    rng=random.Random(608)
    blocks=[[] for _ in range(4)]
    for kind in ("bar","line"):
        for tick in (10,20):
            groups=[[image(q) for q in refs[i:i+4]]for i in range(0,128,4)
                    if refs[i]["chart_type"]==kind and refs[i]["tick_step"]==tick]
            check(len(groups)==8,"unbalanced training set")
            rng.shuffle(groups)
            for i,scene in enumerate(groups):
                a,b=scene[0],scene[2+i%2]
                changed=[j for j,(x,y) in enumerate(zip(a["values"],b["values"],strict=True)) if x!=y]
                check(a["scene"]==b["scene"] and a["question"]==b["question"] and
                      a["indices"]==b["indices"] and len(changed)==1 and changed[0] in a["indices"] and
                      a["expected"]==tick//2-1 and b["expected"]==tick*(1+i%2),"not a matched pair")
                side=(i//2+i%2)%2
                blocks[i//2].append([a,b,named(a,side),named(b,1-side)])
    chunks=[]
    for block in blocks:
        rng.shuffle(block)
        chunks.extend(block)
    rows=[q for batch in chunks for q in batch]
    raw=lines(rows)
    report=dict(scope="Training replay. Matched gaps from the frozen v50 training data only.",
                manifest=hashlib.sha256(raw).hexdigest(),source=sha(SOURCE),steps=32,questions=len(rows),
                unique_images=len({r["image_sha256"] for r in rows}),source_cases=len({r["source_case"] for r in rows}),
                categories=dict(Counter(r["modality"]+"-"+r["task"] for r in rows)),
                gaps=dict(sorted(Counter(q["expected"]for q in rows if q["task"]=="difference").items())))
    archive(root/"data",{"manifest.jsonl":raw,"audit.json":encode(report)},not create)
    return rows


def groups(rows,name):
    check(name in ORDER and len(rows)==128 and len({q["case_id"] for q in rows})==128,"invalid manifest")
    chunks=[rows[i:i+4] for i in range(0,len(rows),4)]
    for batch in chunks:
        a,b,c,d=batch
        check(all(q["split"]=="train" and q["scene"]==a["scene"] for q in batch)
              and [q["modality"] for q in batch]==["image","image","text","text"]
              and [q["task"] for q in batch]==["difference","difference","read","read"]
              and c["source_case"]==a["case_id"] and d["source_case"]==b["case_id"]
              and {c["point"],d["point"]}==set(a["indices"]),"training stream drift")
    return chunks


def inputs(root,images=False):
    plan=load(plan_file(root))
    for path,value in plan["inputs"].items():
        check(sha(P/path)==value,"changed dependency: "+path)
    ref=load(START)
    trial=root.name
    prior=DAY/"joint-v56"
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
    check(plan["parent"]==plan["initial"]==ref["artifact_sha256"] and
          plan["candidate"]==trial.split("-")[0] and plan["stops"]==STOPS[trial] and plan["arms"]==list(STOPS[trial])
          and plan["lr"]==lr and tuple(plan["weights"])==weights and plan["seed"]==ref["seed"] and
          plan["training_cases"]==len(rows) and plan["steps"]==len(groups(rows,trial)) and plan["epochs"]==1 and
          plan["manifest"]==sha(root/"data/manifest.jsonl") and plan["audit"]==sha(root/"data/audit.json"),
          "plan drift")
    if images:
        check(sha(root.parent/"mid-v50/data/manifest.jsonl")==sha(SOURCE),"v50 data drift")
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
    paths={q["case_id"]:path for q,path in core.read_cases(root.parent/"mid-v50/data/manifest.jsonl")}
    weights=plan["weights"]
    stops=STOPS[root.name]
    logs=[]
    for num,batch_rows in enumerate(groups(rows,root.name),1):
        opt.zero_grad(set_to_none=True)
        ce,tokens=[],[]
        for q,weight in zip(batch_rows,weights,strict=True):
            if q["modality"]=="image":
                batch,n=pack(processor,q,paths[q["source_case"]])
            else:
                batch,n=text_batch(processor,q,core.SYSTEM_PROMPT)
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
