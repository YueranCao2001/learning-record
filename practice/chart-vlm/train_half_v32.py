"""Compare ordinary SFT with a matched, image-swap log-odds objective."""
import argparse
import math
from pathlib import Path
from random import Random
import time

from build_half_v32 import build
from build_margin_v30 import V29
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, screen
from train_margin_v30 import PREFIX, TOKENS, target
from train_mixed_v11 import rebuild
from train_triad_v23 import parameter_digest


PLAN = P/"half-plan-v32.json"
ARMS = ("plain","contrast")
ORDER = ("below","half","above")


def inputs(root,images=False):
    plan = load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    train,probe,meta = build(root,images=images)
    for key,name in [("manifest","manifest.jsonl"),("probe","probe.jsonl"),("audit","audit.json")]:
        check(sha(root/"data"/name)==plan[key],"dataset changed")
    parent = load(V29/"train/align/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"]==load(V29/"scores/regression.json")["adapter"]
          and parent["parameter_sha256_after"]==plan["parent_parameters"],"parent drift")
    check(plan["candidate"]==ARMS[1] and plan["arms"]==list(ARMS)
          and len(train)==48 and len(probe)>=36 and all(q["split"]=="train" for q in train)
          and not {q["image_sha256"] for q in train}&{q["image_sha256"] for q in probe},"training scope")
    return plan,train,parent


def schedule(rows,plan):
    groups = {}
    for q in rows:
        groups.setdefault(q["scene"],{})[q["regime"]] = q
    rng = Random(plan["seed"])
    check(len(rows)==len(groups)*3 and len(groups)*plan["epochs"]==plan["steps"],"step count")
    for epoch in range(plan["epochs"]):
        ids = sorted(groups)
        rng.shuffle(ids)
        for i in ids:
            data = [groups[i][k] for k in ORDER]
            half = data[0]["tick_step"]//2
            check([q["expected"] for q in data]==[half-1,half,half+1] and
                  len({q["question"] for q in data})==1 and
                  len({q["image_sha256"] for q in data})==3,"unmatched triple")
            yield epoch+1,data


def locations(nums):
    # Only compare logits after identical answer prefixes. 10 vs 11 shares 1.
    digits = [target(n) for n in nums]
    for i,j in ((0,1),(0,2),(1,2)):
        k = next(k for k,(a,b) in enumerate(zip(digits[i],digits[j])) if a!=b)
        yield i,j,k,digits[i][k],digits[j][k]


def swaps(slices,nums):
    return [(slices[i][k][a]-slices[i][k][b])-(slices[j][k][a]-slices[j][k][b])
            for i,j,k,a,b in locations(nums)]


def reference(values,nums):
    check(len(values)==len(nums)==3 and all(len(v)==len(target(n)) for v,n in zip(values,nums)) and
          all(len(row)==11 and all(map(math.isfinite,row)) for v in values for row in v),"bad logits")
    odds = swaps(values,nums)
    loss = sum(max(0.,1.-x)+math.log1p(math.exp(-abs(1.-x))) for x in odds)/3
    return odds,loss


def receipt(root,arm,plan,rows,parent,replay):
    dest = root/"train"/arm
    run = load(dest/"train-receipt.json")
    check(arm in ARMS and run["arm"]==arm and run["plan"]==sha(PLAN)
          and run["trainer_sha256"]==sha(Path(__file__)) and run["manifest_sha256"]==plan["manifest"]
          and run["parent"]==plan["parent"] and run["parameter_sha256_before"]==plan["parent_parameters"]
          and run["parameter_sha256_after"]!=plan["parent_parameters"] and run["seed"]==plan["seed"]
          and run["training_cases"]==len(rows) and run["steps"]==plan["steps"]
          and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True)
          and set(run["artifact_sha256"])=={"adapter_config.json","adapter_model.safetensors"},"training drift")
    for field in ("model_id","revision","weight_sha256","lora","trainable_parameters"):
        check(parent[field]==run[field],"unexpected setting: "+field)
    check(run["execution"]==dict(parent["execution"],batch_size=3),"runtime drift")
    count = 0
    for num,((epoch,trio),step) in enumerate(zip(schedule(rows,plan),run["step_logs"],strict=True),1):
        nums = [q["expected"] for q in trio]
        odds,penalty = reference(step["logits"],nums)
        ce = step["ce"]
        expected = ce+(plan["weight"]*penalty if arm=="contrast" else 0)
        check(step["step"]==num and step["epoch"]==epoch and step["case_ids"]==[q["case_id"] for q in trio]
              and step["odds"]==odds and math.isclose(step["penalty"],penalty,abs_tol=2e-6,rel_tol=1e-6)
              and math.isclose(step["loss"],expected,abs_tol=2e-6,rel_tol=1e-6)
              and len(step["tokens"])==3 and all(type(x) is int and x>0 for x in step["tokens"])
              and all(math.isfinite(x) and x>=0 for x in (ce,step["gradient_norm_before_clip"])), "loss replay")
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
    cached = {}
    for q,path in core.read_cases(root/"data/manifest.jsonl"):
        data,n = pack(processor,q,path)
        labels = data["labels"][0]
        start_token = int((labels!=-100).nonzero()[0].item())
        pos = start_token+len(PREFIX)
        tokens = [TOKENS[k] for k in target(q["expected"])]
        check(labels[start_token:pos+len(tokens)].tolist()==PREFIX+tokens and
              data["image_grid_thw"].tolist()==[[1,30,48]],"numeric boundary or grid")
        cached[q["case_id"]] = (data,n,pos)
    logs = []
    for num,(epoch,trio) in enumerate(schedule(rows,plan),1):
        opt.zero_grad(set_to_none=True)
        ids = [q["case_id"] for q in trio]
        nums = [q["expected"] for q in trio]
        pieces = [cached[k] for k in ids]
        # Right-pad only the JSON suffix (9 versus 10,11). Never pad supervised labels with tokens.
        longest = max(d["input_ids"].size(1) for d,_,_ in pieces)
        batch = {}
        fill = {"attention_mask":0,"input_ids":processor.tokenizer.pad_token_id,"labels":-100,
                "mm_token_type_ids":0,"token_type_ids":0}
        for name in pieces[0][0]:
            seqs = [d[name] for d,_,_ in pieces]
            if name in fill:
                seqs = [torch.nn.functional.pad(x,(0,longest-x.size(1)),value=fill[name]) for x in seqs]
            else:
                check(name in ("pixel_values","image_grid_thw"),"unexpected processor field "+name)
            batch[name] = torch.cat(seqs,dim=0).to("cuda:0")
        check(len({pos for _,_,pos in pieces})==1 and
              all(torch.equal(batch["input_ids"][0,:pos],batch["input_ids"][j,:pos])
                  for j,(_,_,pos) in enumerate(pieces)),"input prefix mismatch")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out = model(**batch,use_cache=False)
            values = [out.logits[j,pos-1:pos-1+len(target(nums[j])),TOKENS].float()
                      for j,(_,_,pos) in enumerate(pieces)]
            odds = torch.stack(swaps(values,nums))
            penalty = torch.nn.functional.softplus(1.-odds).mean()
            loss = out.loss+plan["weight"]*penalty if arm=="contrast" else out.loss
        check(torch.isfinite(loss).item(),"nonfinite objective")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,case_ids=ids,tokens=[n for _,n,_ in pieces],
                         logits=[v.detach().tolist() for v in values],odds=odds.detach().tolist(),
                         ce=out.loss.item(),loss=loss.item(),penalty=penalty.item(),gradient_norm_before_clip=grad))
        if num%8==0:
            print(arm,num,logs[-1]["loss"],logs[-1]["odds"],flush=True)
        del out,values,odds,penalty,loss,batch
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-then
    dest.mkdir(parents=True)
    model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
    info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["parent"],
                seed=plan["seed"],training_cases=len(rows),steps=len(logs),supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                trainable_parameters=sum(v.numel() for k,v in params),
                lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                execution=dict(dtype="bfloat16",attention="sdpa",batch_size=3,gradient_checkpointing="non-reentrant",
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
        check(all(x[k]==y[k] for k in ("case_ids","step","tokens")),"unmatched batches")
    check(len({r["parameter_sha256_after"] for r in records.values()})==2,"identical arms")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",parent=V29/"dev/align")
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
