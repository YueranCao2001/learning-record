"""Full JSON SFT and a matched branch with auxiliary equation supervision."""
import argparse
import math
from pathlib import Path
from random import Random
import time

from build_borrow_v33 import build
from build_point_v18 import P, check, encode, load, sha
from score_response_v4 import V3, archive, screen
from train_mixed_v11 import rebuild
from train_triad_v23 import parameter_digest


V32 = P/"results/2026-12-17/half-v32"
PLAN = P/"borrow-plan-v33.json"
ARMS = ("plain","equation")
AUX = "根据图表中指定的两个项目，按问题中的顺序列出减法算式并计算。只输出整数算式，格式为被减数-减数=差值。"


def inputs(root,images=False):
    plan = load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    train,probe,meta = build(root,images=images)
    for key,name in [("manifest","manifest.jsonl"),("probe","probe.jsonl"),("audit","audit.json")]:
        check(sha(root/"data"/name)==plan[key],"dataset changed")
    parent = load(V32/"train/contrast/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"]==load(V32/"scores/transfer.json")["adapter"]
          and parent["parameter_sha256_after"]==plan["parent_parameters"],"parent drift")
    check(plan["candidate"]==ARMS[1] and plan["arms"]==list(ARMS)
          and len(train)==plan["training_cases"] and len(probe)==48 and all(q["split"]=="train" for q in train)
          and not {q["image_sha256"] for q in train}&{q["image_sha256"] for q in probe},"training scope")
    return plan,train,parent


def expression(q):
    a,b = q["operands"]
    check(q["task"]=="difference" and q["value_labels"] is True and type(a) is type(b) is int
          and a>b>0 and a-b==q["expected"] and [q["values"][i] for i in q["indices"]]==[a,b],
          "invalid equation")
    return f"{a}-{b}={a-b}"


def auxiliary(processor,q,path):
    from PIL import Image
    import torch
    messages = [{"role":"system","content":[{"type":"text","text":AUX}]},
                {"role":"user","content":[{"type":"image"},{"type":"text","text":q["question"]}]}]
    prompt = processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    with Image.open(path) as image:
        inputs = processor(text=[prompt],images=[image.convert("RGB")],return_tensors="pt")
    tokens = processor.tokenizer
    label = expression(q)
    suffix = tokens.encode(label,add_special_tokens=False)+[tokens.eos_token_id]
    check(tokens.decode(suffix[:-1],clean_up_tokenization_spaces=False)==label and
          suffix.count(tokens.eos_token_id)==1,"equation boundary")
    ids = inputs["input_ids"]
    y = ids.new_tensor([suffix])
    inputs["labels"] = torch.cat([torch.full_like(ids,-100),y],dim=1)
    inputs["input_ids"] = torch.cat([ids,y],dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"],torch.ones_like(y)],dim=1)
    for name in ("token_type_ids","mm_token_type_ids"):
        if name in inputs:
            inputs[name] = torch.cat([inputs[name],torch.zeros_like(y)],dim=1)
    return inputs,len(suffix)


def schedule(rows,plan):
    rng = Random(plan["seed"])
    check(len(rows)*plan["epochs"]==plan["steps"],"step count")
    for epoch in range(plan["epochs"]):
        cases = list(rows)
        rng.shuffle(cases)
        for q in cases:
            yield epoch+1,q


def validate(row,case,arm,plan):
    check(arm in ARMS and row["case_id"]==case["case_id"] and type(row["tokens"]) is int
          and row["tokens"]>0 and type(row["aux_tokens"]) is int,"wrong sample")
    if arm=="equation":
        check(row["aux_label"]==expression(case) and row["aux_tokens"]>0,"aux mismatch")
    else:
        check(row["aux_label"] is None and row["aux_tokens"]==0 and row["aux_ce"]==0,"control changed")
    check(all(math.isfinite(row[k]) and row[k]>=0 for k in ("ce","aux_ce","gradient_norm_before_clip"))
          and math.isclose(row["loss"],row["ce"]+plan["weight"]*row["aux_ce"],abs_tol=1e-6,rel_tol=1e-6),
          "objective drift")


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
    check(run["execution"]==dict(parent["execution"],batch_size=1),"runtime drift")
    count = 0
    for num,((epoch,case),step) in enumerate(zip(schedule(rows,plan),run["step_logs"],strict=True),1):
        check(step["step"]==num and step["epoch"]==epoch,"order drift")
        validate(step,case,arm,plan)
        count += step["tokens"]+step["aux_tokens"]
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
    samples = {q["case_id"]:(q,path) for q,path in core.read_cases(root/"data/manifest.jsonl")}
    logs = []
    for num,(epoch,case) in enumerate(schedule(rows,plan),1):
        opt.zero_grad(set_to_none=True)
        q,path = samples[case["case_id"]]
        check(q==case,"sample drift")
        data,n = pack(processor,case,path)
        check(data["image_grid_thw"].tolist()==[[1,30,48]],"grid")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            ce = model(**data.to("cuda:0"),use_cache=False).loss
        ce.backward()
        ce_value = ce.item()
        del data,ce
        aux_value,k,label = 0.,0,None
        if arm=="equation":
            data,k = auxiliary(processor,case,path)
            label = expression(case)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                aux = model(**data.to("cuda:0"),use_cache=False).loss
            (plan["weight"]*aux).backward()
            aux_value = aux.item()
            del data,aux
        grad = torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,case_id=case["case_id"],tokens=n,aux_tokens=k,aux_label=label,
                         ce=ce_value,aux_ce=aux_value,loss=ce_value+plan["weight"]*aux_value,
                         gradient_norm_before_clip=grad))
        if num%16==0:
            print(arm,num,ce_value,aux_value,flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-then
    dest.mkdir(parents=True)
    model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
    info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["parent"],
                seed=plan["seed"],training_cases=len(rows),steps=len(logs),supervised_tokens=sum(r["tokens"]+r["aux_tokens"] for r in logs),
                optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                trainable_parameters=sum(v.numel() for k,v in params),
                lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,gradient_checkpointing="non-reentrant",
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
        check(all(x[k]==y[k] for k in ("case_id","step","tokens")),"unmatched batches")
    check(len({r["parameter_sha256_after"] for r in records.values()})==2,"identical arms")
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"screen dependency changed")
    paths = dict(base=V3/"dev/base",parent=V32/"dev/contrast")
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
