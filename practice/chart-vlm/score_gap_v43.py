"""v43 paired gap supervision. Select one prefix of a single optimizer trajectory on development only."""
import argparse
import math
from pathlib import Path
from random import Random
import shutil
import time

from build_gap_v43 import build
from transfer_layout_v19 import P, check, encode, load, sha
from score_response_v4 import V3, archive, screen
from train_mixed_v11 import rebuild
from train_triad_v23 import parameter_digest

PARENT = P/"results/2026-12-18/ruler-v35"
PLAN = P/"gap-plan-v43.json"
STOPS = {"s128":128,"s064":64,"s016":16,"s256":256}


def inputs(root,images=False):
    plan = load(PLAN)
    for name,digest in plan["inputs"].items():
        check(sha(P/name)==digest,"dependency drift: "+name)
    train = build(root,images=images)
    for key,name in [("manifest","manifest.jsonl"),("audit","audit.json")]:
        check(sha(root/"data"/name)==plan[key],"dataset changed")
    check(sha(P/"results/2026-12-21/evidence-v42/scores/study.json")==plan["evidence"],"evidence changed")
    check(load(P/"results/2026-12-21/evidence-v42/scores/study.json")["stable_improvement"]["marked"],
          "marked intervention not supported")
    parent = load(PARENT/"train/ruler/train-receipt.json")
    check(parent["artifact_sha256"]==plan["parent"]==load(PARENT/"scores/transfer.json")["adapter"]
          and parent["parameter_sha256_after"]==plan["parent_parameters"],"parent drift")
    check(plan["candidate"]=="gap" and plan["arms"]==list(STOPS) and plan["stops"]==STOPS
          and len(train)==plan["training_cases"]==256 and plan["steps"]==256 and plan["epochs"]==2
          and plan["lr"]==4e-6 and plan["seed"]==608,"invalid plan")
    return plan,train,parent


def schedule(rows,plan):
    """One update per direct-answer pair, one per pair of single-point questions."""
    rng = Random(plan["seed"])
    blocks = [rows[k:k+4] for k in range(0,len(rows),4)]
    for epoch in range(1,plan["epochs"]+1):
        # Rotate inside 8 strata. Even the first 16 updates cover all strata.
        grouped = {}
        for block in blocks:
            check([q["role"] for q in block]==["plain","marked","high","low"] and
                  len({q["scene"] for q in block})==1,"role or scene changed")
            q = block[0]
            grouped.setdefault((q["band"],q["tick_step"],q["chart_type"]),[]).append(block)
        check(len(grouped)==8 and all(len(v)==8 for v in grouped.values()),"stratum count")
        for subset in grouped.values():
            rng.shuffle(subset)
        order=list(grouped)
        for j in range(8):
            rng.shuffle(order)
            for key in order:
                block=grouped[key][j]
                yield epoch,(block[0],block[1])
                yield epoch,(block[2],block[3])


def receipt(root,arm,plan,rows,parent,replay):
    dest = root/"train"/arm
    run = load(dest/"train-receipt.json")
    check(arm in STOPS and run["arm"]==arm and run["plan"]==sha(PLAN)
          and run["trainer_sha256"]==sha(Path(__file__)) and run["manifest_sha256"]==plan["manifest"]
          and run["parent"]==plan["parent"] and run["parameter_sha256_before"]==plan["parent_parameters"]
          and run["parameter_sha256_after"]!=plan["parent_parameters"] and run["seed"]==plan["seed"]
          and run["training_cases"]==min(len(rows),2*STOPS[arm]) and run["steps"]==STOPS[arm]
          and run["optimizer"]==dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True)
          and set(run["artifact_sha256"])=={"adapter_config.json","adapter_model.safetensors"},"training drift")
    for field in ("model_id","revision","weight_sha256","lora","trainable_parameters"):
        check(parent[field]==run[field],"unexpected setting: "+field)
    check(run["execution"]==dict(parent["execution"],batch_size=1,accumulation=2),"runtime drift")
    count = 0
    expected = list(schedule(rows,plan))[:STOPS[arm]]
    for n,((epoch,pair),step) in enumerate(zip(expected,run["step_logs"],strict=True),1):
        check(step["step"]==n and step["epoch"]==epoch and step["ids"]==[q["case_id"] for q in pair],
              "order drift")
        check(len(step["tokens"])==len(step["ce"])==2 and all(type(t) is int and t>0 for t in step["tokens"])
              and all(math.isfinite(v) and v>=0 for v in step["ce"]+[step["gradient_norm_before_clip"]]),
              "invalid training log")
        count += sum(step["tokens"])
    check(count==run["supervised_tokens"],"token count")
    if not replay:
        check(all(sha(dest/"adapter"/k)==v for k,v in run["artifact_sha256"].items()) and
              parameter_digest(dest/"adapter/adapter_model.safetensors")==run["parameter_sha256_after"],"saved weights")
    return run


def train(root,snapshot,start):
    import peft
    import torch
    import train_lora as core
    plan,rows,parent = inputs(root,True)
    dest = root/"train"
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
        cache[q["case_id"]] = pack(processor,q,path)
    logs = []
    for num,(epoch,pair) in enumerate(schedule(rows,plan),1):
        opt.zero_grad(set_to_none=True)
        ids,tokens,losses = [],[],[]
        for q in pair:
            batch,n = cache[q["case_id"]]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                ce = model(**{k:v.to("cuda:0") for k,v in batch.items()},use_cache=False).loss
            (ce*0.5).backward()
            ids.append(q["case_id"])
            tokens.append(n)
            losses.append(ce.item())
            del ce
        grad = torch.nn.utils.clip_grad_norm_([v for _,v in params],1.,error_if_nonfinite=True).item()
        opt.step()
        logs.append(dict(step=num,epoch=epoch,ids=ids,tokens=tokens,ce=losses,gradient_norm_before_clip=grad))
        if num not in STOPS.values():
            continue
        arm = next(k for k,n in STOPS.items() if n==num)
        dest = root/"train"/arm
        print("saved step",num,flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-then
        dest.mkdir(parents=True)
        model.save_pretrained(dest/"adapter",safe_serialization=True,save_embedding_layers=False)
        info = dict(arm=arm,model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=core.WEIGHTS_SHA256,
                    trainer_sha256=sha(Path(__file__)),plan=sha(PLAN),manifest_sha256=plan["manifest"],parent=plan["parent"],
                    seed=plan["seed"],training_cases=min(len(cache),num*2),steps=len(logs),supervised_tokens=sum(sum(r["tokens"]) for r in logs),
                    optimizer=dict(name="AdamW",lr=plan["lr"],weight_decay=0,clip_grad_norm=1.0,restarted=True),
                    trainable_parameters=sum(v.numel() for k,v in params),
                    lora=dict(r=config.r,alpha=config.lora_alpha,dropout=config.lora_dropout,target_modules=config.target_modules),
                    execution=dict(dtype="bfloat16",attention="sdpa",batch_size=1,accumulation=2,gradient_checkpointing="non-reentrant",
                                   peft=peft.__version__,gpu=torch.cuda.get_device_name()),
                    parameter_sha256_before=plan["parent_parameters"],parameter_sha256_after=core.parameter_digest(params),
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_and_train_seconds=round(elapsed,3),
                    artifact_sha256={k:sha(dest/"adapter"/k) for k in plan["parent"]},step_logs=logs)
        (dest/"train-receipt.json").write_bytes(encode(info))
        receipt(root,arm,plan,rows,parent,False)


def development(root,replay):
    plan,rows,parent = inputs(root,not replay)
    runs = {k:receipt(root,k,plan,rows,parent,replay) for k in STOPS}
    check(all(r["step_logs"]==runs["s256"]["step_logs"][:n] for k,n in STOPS.items()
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
    dst = root/"train/gap"
    if not replay:
        dst.mkdir(parents=True)
        shutil.copyfile(src/"train-receipt.json",dst/"train-receipt.json")
        shutil.copytree(src/"adapter",dst/"adapter")
        shutil.copytree(root/"dev"/winner,root/"dev/gap")
    check(sha(src/"train-receipt.json")==sha(dst/"train-receipt.json")
          and all(sha(root/"dev"/winner/k)==sha(root/"dev/gap"/k) for k in ("predictions.jsonl","run-receipt.json")),
          "selection drift")
    if not replay:
        check(all(sha(dst/"adapter"/k)==v for k,v in adapters[winner].items()), "copied adapter drift")
    report,paired = screen(dict(base=V3/"dev/base",parent=PARENT/"dev/ruler",gap=root/"dev/gap"),
                           dict(parent=plan["parent"],gap=adapters[winner]),settings)
    check(report["original"]["checks"]["parent"]==load(PARENT/"scores/dev.json")["original"]["checks"]["ruler"],
          "parent development drift")
    check(report["original"]["checks"]["gap"]==trial["original"]["checks"][winner],"winner drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    report.update(candidate="gap",checkpoint=winner,plan=sha(PLAN),selection=sha(root/"scores/checkpoints.json"),
                  adapters=dict(parent=plan["parent"],gap=adapters[winner]),
                  receipts={"gap":sha(dst/"train-receipt.json")},may_check_transfer=True)
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.model_snapshot.resolve(),args.parent.resolve())
    elif not (args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("use --parent --model-snapshot for training, no extra paths for scoring")
