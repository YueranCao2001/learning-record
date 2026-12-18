"""Train on paired colors. Only the joint arm adds independent endpoint supervision."""
import argparse
import math
from pathlib import Path
from random import Random
import time

from build_paired_v34 import build
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, screen
from train_mixed_v11 import rebuild
from train_triad_v23 import parameter_digest


V33 = P/"results/2026-12-17/borrow-v33"
PLAN = P/"paired-plan-v34.json"
ARMS = ("direct","joint")


def inputs(root,images=False):
    plan = load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    train,probe,meta = build(root,images=images)
    for key,name in [("manifest","manifest.jsonl"),("probe","probe.jsonl"),("audit","audit.json")]:
        check(sha(root/"data"/name)==plan[key],"dataset changed")
    parent = load(V33/"train/equation/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"]==load(V33/"scores/transfer.json")["adapter"]
          and parent["parameter_sha256_after"]==plan["parent_parameters"],"parent drift")
    check(plan["candidate"]==ARMS[1] and plan["arms"]==list(ARMS)
          and len(train)==plan["training_cases"] and len(train)==192 and len(probe)==96 and all(q["split"]=="train" for q in train)
          and not {q["image_sha256"] for q in train}&{q["image_sha256"] for q in probe},"training scope")
    check(len(scenes(train))==32 and len(scenes(probe))==16 and plan["steps"]==96 and
          plan["epochs"]==3 and plan["weight"]==0.5,"invalid plan")
    return plan,train,parent


def scenes(rows):
    check(len(rows)%6==0 and len({r["case_id"] for r in rows})==len(rows),"incomplete scenes")
    pairs = []
    for i in range(0,len(rows),6):
        group = rows[i:i+6]
        check(len({q["scene"] for q in group})==1 and all(not q["value_labels"] for q in group),
              "scene mismatch")
        for trio in (group[:3],group[3:]):
            d,h,l = trio
            check([q["role"] for q in trio]==["diff","high","low"] and
                  [q["task"] for q in trio]==["difference","read","read"] and
                  all(q["image_id"]==d["image_id"] and q["image_sha256"]==d["image_sha256"] and
                      q["unit"]==d["unit"] and q["values"]==d["values"] for q in trio),
                  "unmatched read")
            a,b = d["operands"]
            check(a==h["expected"] and b==l["expected"] and d["expected"]==a-b>0 and
                  [d["values"][k] for k in d["indices"]]==[a,b],"bad subtraction")
        for q,r in zip(group[:3],group[3:],strict=True):
            check(all(q[k]==r[k] for k in ("question","values","unit","expected","chart_type","tick_step","top_tick"))
                  and q["image_sha256"]!=r["image_sha256"] and q["color"]!=r["color"],"palette mismatch")
        pairs.append(tuple(group))
    check(len({g[0]["scene"] for g in pairs})==len(pairs),"scene reuse")
    return pairs


def schedule(rows,plan):
    pairs = scenes(rows)
    rng = Random(plan["seed"])
    check(len(pairs)*plan["epochs"]==plan["steps"],"step count")
    for epoch in range(plan["epochs"]):
        order = pairs.copy()
        rng.shuffle(order)
        for group in order:
            yield epoch+1,group


def active(group,arm):
    check(arm in ARMS,"unknown arm")
    return [group[::3]] if arm=="direct" else [group[i::3] for i in range(3)]


def validate(row,group,arm,plan):
    batches = active(group,arm)
    check(row["scene"]==group[0]["scene"] and
          row["ids"]==[[q["case_id"] for q in pair] for pair in batches] and
          len(row["tokens"])==len(row["ce"])==len(batches) and
          all(type(x) is int and x>0 and x%2==0 for x in row["tokens"]),"training sample drift")
    check(all(math.isfinite(x) and x>=0 for x in row["ce"]+[row["gradient_norm_before_clip"]])
          and math.isclose(row["loss"],row["ce"][0]+plan["weight"]*sum(row["ce"][1:]),
                           rel_tol=1e-6,abs_tol=1e-6),"objective drift")


def collate(pair,cache):
    import torch
    (a,n),(b,m) = (cache[q["case_id"]] for q in pair)
    check(n==m and set(a)==set(b) and torch.equal(a["input_ids"],b["input_ids"]) and
          torch.equal(a["labels"],b["labels"]) and not torch.equal(a["pixel_values"],b["pixel_values"]),
          "nonvisual variation or identical images")
    batch = {k:torch.cat((a[k],b[k]),dim=0).to("cuda:0") for k in a}
    check(batch["image_grid_thw"].tolist()==[[1,30,48]]*2 and
          (batch["labels"]!=-100).sum().item()==n+m,"grid or token count")
    return batch,n+m


def receipt(root,arm,plan,rows,parent,replay):
    dest = root/"train"/arm
    run = load(dest/"train-receipt.json")
    check(arm in ARMS and run["arm"]==arm and run["plan"]==sha(PLAN)
          and run["trainer_sha256"]==sha(Path(__file__)) and run["manifest_sha256"]==plan["manifest"]
          and run["parent"]==plan["parent"] and run["parameter_sha256_before"]==plan["parent_parameters"]
          and run["parameter_sha256_after"]!=plan["parent_parameters"] and run["seed"]==plan["seed"]
          and run["training_cases"]==(64 if arm=="direct" else len(rows)) and run["steps"]==plan["steps"]
          and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True)
          and set(run["artifact_sha256"])=={"adapter_config.json","adapter_model.safetensors"},"training drift")
    for field in ("model_id","revision","weight_sha256","lora","trainable_parameters"):
        check(parent[field]==run[field],"unexpected setting: "+field)
    check(run["execution"]==dict(parent["execution"],batch_size=2),"runtime drift")
    count = 0
    for num,((epoch,case),step) in enumerate(zip(schedule(rows,plan),run["step_logs"],strict=True),1):
        check(step["step"]==num and step["epoch"]==epoch,"order drift")
        validate(step,case,arm,plan)
        count += sum(step["tokens"])
    check(count==run["supervised_tokens"],"token count")
    if not replay:
        check(all(sha(dest/"adapter"/k)==v for k,v in run["artifact_sha256"].items()) and
              parameter_digest(dest/"adapter/adapter_model.safetensors")==run["parameter_sha256_after"],"saved weights")
    return run


def train(root,arm,snapshot,start):
    import peft
    import torch
    import train_lora as core
    plan,rows,parent = inputs(root,True)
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
    for q,path in core.read_cases(root/"data/manifest.jsonl"):
        if arm=="joint" or q["role"]=="diff":
            cache[q["case_id"]] = pack(processor,q,path)
    logs = []
    for num,(epoch,group) in enumerate(schedule(rows,plan),1):
        opt.zero_grad(set_to_none=True)
        ids,tokens,losses = [],[],[]
        for idx,pair in enumerate(active(group,arm)):
            batch,n = collate(pair,cache)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                ce = model(**batch,use_cache=False).loss
            (ce if not idx else ce*plan["weight"]).backward()
            ids.append([q["case_id"] for q in pair])
            tokens.append(n)
            losses.append(ce.item())
            del batch,ce
        grad = torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,scene=group[0]["scene"],ids=ids,tokens=tokens,ce=losses,
                         loss=losses[0]+plan["weight"]*sum(losses[1:]),gradient_norm_before_clip=grad))
        if num%16==0:
            print(arm,num,losses,flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-then
    dest.mkdir(parents=True)
    model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
    info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["parent"],
                seed=plan["seed"],training_cases=len(cache),steps=len(logs),supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                trainable_parameters=sum(v.numel() for k,v in params),
                lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                execution=dict(dtype="bfloat16",attention="sdpa",batch_size=2,gradient_checkpointing="non-reentrant",
                               peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                parameter_sha256_before=plan["parent_parameters"],parameter_sha256_after=core.parameter_digest(params),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
    (dest/"train-receipt.json").write_bytes(encode(info))
    receipt(root,arm,plan,rows,parent,False)

def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    records = {arm:receipt(root,arm,plan,rows,parent,replay) for arm in ARMS}
    for x,y in zip(*(records[m]["step_logs"] for m in ARMS),strict=True):
        check(all(x[k]==y[k] for k in ("scene","step","epoch")) and x["ids"][0]==y["ids"][0]
              and x["tokens"][0]==y["tokens"][0],"unmatched batches")
    check(len({r["parameter_sha256_after"] for r in records.values()})==2,"identical arms")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",parent=V33/"dev/equation")
    paths.update({arm:root/"dev"/arm for arm in ARMS})
    adapters = dict(parent=parent["artifact_sha256"])
    adapters.update({arm:r["artifact_sha256"] for arm,r in records.items()})
    report,paired = screen(paths,adapters,settings)
    alone,_ = screen({k:paths[k] for k in ("base",ARMS[1])},{ARMS[1]:adapters[ARMS[1]]},settings)
    report.pop("selected")
    report["original"].pop("selected",None)
    report.update(candidate=ARMS[1],plan=sha(PLAN),adapters=adapters,
                  receipts={arm:sha(root/"train"/arm/"train-receipt.json") for arm in ARMS},
                  may_check_transfer=alone["selected"]==ARMS[1])
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    for arm in ARMS:
        change = report["original"]["checks"][arm]["changes"]
        print(arm,sum(x["passed"] for x in change.values()),"/7")
    print("May open fresh panel:",report["may_check_transfer"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.arm and args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.arm,args.model_snapshot.resolve(),args.parent.resolve())
    elif not (args.arm or args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("use --arm --parent --model-snapshot for training, no extra paths for scoring")
