"""Train two matched controls on v49 training scenes. The gate remains a direct chart answer."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import time

from score_pairs_v49 import P, V3, PARENT, archive, check, encode, load, rebuild, screen, sha
from transfer_layout_v19 import read, lines
from train_response_v4 import target
from text_scale_v53 import messages
from vision_v48 import SHAPES

DAY = PARENT.parent
START = PARENT/"train/contrast/train-receipt.json"
SOURCE = DAY/"pairs-v49/data/manifest.jsonl"
ORDER = ["bind-v55","joint-v56"]
STOPS = {name:{"s064":64,"s016":16} for name in ORDER}
CONFIG = {name:(1.5e-5,(.25,.25,.25,.25)) for name in ORDER}


def plan_file(root):
    check(root.name in ORDER,"unregistered run")
    return P/(root.name.replace("-v","-plan-v")+".json")


def digest(items):
    out = hashlib.sha256()
    for name, shape in SHAPES.items():
        data = items(name,shape)
        check(len(data) == 4*math.prod(shape),"tensor size")
        out.update(name.encode())
        out.update(data)
    return out.hexdigest()


def model_digest(params):
    import torch
    table = dict(params)
    check(len(table)==len(params) and set(table)==set(SHAPES),"trainable parameter set")
    def tensor(name,shape):
        x = table[name].detach().to("cpu").contiguous()
        check(tuple(x.shape)==shape and x.dtype==torch.float32 and torch.isfinite(x).all().item(),"invalid factor")
        return x.numpy().tobytes()
    return digest(tensor)


def verify_saved(folder,run):
    check(all(sha(folder/k)==v for k,v in run["artifact_sha256"].items()),"adapter mismatch")
    raw = (folder/"adapter_model.safetensors").read_bytes()
    offset = 8 + struct.unpack("<Q",raw[:8])[0]
    header = json.loads(raw[8:offset])
    header.pop("__metadata__",None)
    check(len(header)==len(SHAPES),"unexpected weights")
    spans = []
    def tensor(name,shape):
        entry = header[name.replace(".default.weight",".weight")]
        a,b = entry["data_offsets"]
        check(entry["dtype"]=="F32" and tuple(entry["shape"])==shape and 0<=a<b<=len(raw)-offset,"invalid storage")
        spans.append((a,b))
        return raw[offset+a:offset+b]
    check(digest(tensor)==run["parameter_sha256_after"],"wrong factors")
    cursor=0
    for a,b in sorted(spans):
        check(a==cursor,"safetensors gap or overlap")
        cursor=b
    check(offset+cursor==len(raw),"trailing data")


def source_order():
    # Use exactly one original train view per scene. Balance each 16-step block.
    pool = [r for r in read(SOURCE) if r["role"]=="original" and r["view"]=="a" and r["task"]=="difference"]
    check(len(pool)==len({r["scene"] for r in pool})==64 and all(r["split"]=="train" for r in pool),"not v49 training")
    rng = random.Random(608)
    slots = [[] for _ in range(4)]
    for kind in ("bar","line"):
        for tick in (10,20):
            for labelled,n in ((False,3),(True,1)):
                subset = [q for q in pool if (q["chart_type"],q["tick_step"],q["value_labels"])==(kind,tick,labelled)]
                rng.shuffle(subset)
                check(len(subset)==4*n,"uneven strata")
                for i,block in enumerate(slots):
                    block.extend(subset[i*n:(i+1)*n])
    for block in slots:
        rng.shuffle(block)
        yield from block


def training_sequence(root,create=False):
    check(root.name in ORDER,"unexpected trial")
    rows=[]
    for src in source_order():
        names,values=src["labels"],src["values"]
        hi,lo=src["indices"]
        unit=src["unit"]
        check(len(set(names))==5 and [values[hi],values[lo]]==src["operands"]
              and values[hi]-values[lo]==src["expected"]>0,"invalid source question")
        prefix=dict(src,source_case=src["case_id"],modality="image")
        rows.append(prefix)
        # Both controls see the same five named values in the same order at every position.
        for turn,offset in enumerate((0,2,4)):
            order=list(range(offset,5))+list(range(offset))
            stem="，".join(f"{names[j]}有{values[j]}{unit}" for j in order)+"。"
            q=dict(prefix,modality="text",case_id=src["case_id"]+f"-list-{turn}",order=order)
            if root.name==ORDER[0] or turn==0:
                q["question"]=stem+f"{names[hi]}比{names[lo]}多多少{unit}？"
            else:
                point=(hi,lo)[turn-1]
                q.pop("operands")
                q.pop("operand_labels")
                q.update(task="read",expected=values[point],point=point,read_label=names[point],
                         question=stem+f"{names[point]}有多少{unit}？")
            rows.append(q)
    raw=lines(rows)
    report=dict(scope="Training-only v49 originals. No v53 diagnostic, transfer, dev or holdout cases.",
                manifest=hashlib.sha256(raw).hexdigest(),source=sha(SOURCE),steps=64,questions=len(rows),
                unique_images=len({r["image_sha256"] for r in rows}),source_cases=len({r["source_case"] for r in rows}),
                categories=dict(Counter(q["modality"]+"-"+q["task"] for q in rows)),
                endpoint_slots=dict(sorted(Counter(str(q["order"].index(i)) for q in rows if q["modality"]=="text"
                                                  for i in q["indices"]).items())))
    archive(root/"data",{"manifest.jsonl":raw,"audit.json":encode(report)},not create)
    return rows


def groups(rows,name):
    check(name in ORDER and len(rows)==256 and len({r["case_id"]for r in rows})==256,"batch count or duplicate")
    chunks=[rows[i:i+4] for i in range(0,len(rows),4)]
    tasks=["difference"]*2+(["read"]*2 if name==ORDER[1] else ["difference"]*2)
    for chunk in chunks:
        check(all(q["split"]=="train" and q["source_case"]==chunk[0]["case_id"] for q in chunk)
              and [q["modality"] for q in chunk]==["image","text","text","text"]
              and [q["task"] for q in chunk]==tasks,"training stream drift")
    return chunks


def inputs(root,images=False):
    plan=load(plan_file(root))
    for path,value in plan["inputs"].items():
        check(sha(P/path)==value,"changed dependency: "+path)
    ref=load(START)
    trial=root.name
    prior=DAY/("final-v54" if trial==ORDER[0] else ORDER[0])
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
        check(sha(root.parent/"pairs-v49/data/manifest.jsonl")==sha(SOURCE),"v49 data drift")
    return plan,rows,ref


def text_batch(processor,case,system):
    import torch
    prompt=processor.apply_chat_template(messages(case["question"],system),tokenize=False,add_generation_prompt=True)
    batch=processor(text=[prompt],return_tensors="pt")
    check(not {"pixel_values","image_grid_thw"}.intersection(batch),"text included image")
    tok=processor.tokenizer
    reply=target(case)
    ids=tok.encode(reply,add_special_tokens=False)+[tok.eos_token_id]
    check(tok.decode(ids[:-1],clean_up_tokenization_spaces=False)==reply and ids.count(tok.eos_token_id)==1,
          "target boundary")
    batch["labels"]=torch.full_like(batch["input_ids"],-100)
    for tag in ("input_ids","labels","attention_mask"):
        x=batch[tag]
        suffix=[1]*len(ids) if tag=="attention_mask" else ids
        batch[tag]=torch.cat([x,x.new_tensor([suffix])],dim=1)
    return batch,len(ids)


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
    paths={q["case_id"]:path for q,path in core.read_cases(root.parent/"pairs-v49/data/manifest.jsonl")}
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
