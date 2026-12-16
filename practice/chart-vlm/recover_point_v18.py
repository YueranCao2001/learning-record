"""Post-decision rehearsal from v18 point. Neither branch can advance."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

from build_point_v18 import P, check, encode, lines, load, read, sha
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import rebuild
import train_point_v18 as original

ARMS = ("readback", "mixed")
SEED, STEPS, LR = 608, 16, 8e-6
PLAN = "recover-plan.json"


def select_scenes(rows):
    """Only offset-zero training metadata enters the scene choice."""
    origins = {r["scene"]:r for r in rows if r.get("offset")==0 and r["split"]=="train"}
    check(set(origins)==set(range(1,25)), "incomplete training pool")
    for ids in combinations(sorted(origins),4):
        selected = [origins[i] for i in ids]
        if ({r["high_rank"] for r in selected}=={1,2,3,4} and
                sorted(r["moving"] for r in selected)==["high","high","low","low"] and
                sorted(r["chart_type"] for r in selected)==["bar","bar","line","line"]):
            return ids
    raise ValueError("no balanced training tuple")


def subset(point, difference):
    ids = select_scenes(point)
    def pick(rows):
        check(len(rows)==64 and all(q["split"]=="train" for q in rows),"training rows only")
        pairs = {(r["scene"],r["offset"]):r for r in rows if r.get("scene") in ids}
        check(set(pairs)=={(i,d) for i in ids for d in (0,1)},"missing intervention")
        selected = [pairs[k] for k in sorted(pairs)]+[q for q in rows if q["task"]=="highest"]
        check(len(selected)==len({q["case_id"] for q in selected})==
              len({q["image_sha256"] for q in selected})==STEPS,"rehearsal coverage")
        return selected
    a,b = pick(point),pick(difference)
    check(a[8:]==b[8:],"highest rehearsal changed")
    varying = {"task","question","role","read_label","indices","operands","operand_labels","expected"}
    for x,y in zip(a[:8],b[:8],strict=True):
        check(x["task"]=="read" and y["task"]=="difference" and x["role"]==x["moving"] and
              x["question"]!=y["question"] and
              all(x[k]==y[k] for k in (x.keys()|y.keys())-varying),"chart mismatch")
        pos = int(x["moving"]=="low")
        check(x["expected"]==y["operands"][pos] and x["read_label"]==y["operand_labels"][pos] and
              y["expected"]==y["operands"][0]-y["operands"][1],"incorrect supervision")
    return ids,dict(readback=a,mixed=b)


def inputs(root, replay=False, prepare=False):
    # The parent receipt validator also replays the frozen v18 manifests and hashes.
    parent = original.receipt(root,"point",replay)
    data = root/"data"
    source = {k:data/(k+".jsonl") for k in original.ARMS}
    ids,arms = subset(read(source["point"]),read(source["difference"]))
    files = {arm+".jsonl":lines(rows) for arm,rows in arms.items()}
    plan = dict(scope="Diagnostic only. No selection, transfer, publication or change to the v18 decision.",
                selection="First ascending scene tuple with all four ranks, two high and two low moves, "
                          "two bar and two line charts. Both offsets plus all eight highest rehearsals.",
                scenes=list(ids),arms=list(ARMS),steps=STEPS,seed=SEED,lr=LR,optimizer="AdamW",
                optimizer_restarted=True,response="multiline",wrapper=sha(Path(__file__)),
                original_plan=sha(original.PLAN),parent_receipt=sha(root/"train/point/train-receipt.json"),
                parent=parent["artifact_sha256"],sources={k:sha(f) for k,f in source.items()},
                manifest_sha256={a:sha256(files[a+".jsonl"]).hexdigest() for a in ARMS})
    files[PLAN] = encode(plan)
    if prepare:
        check(not replay and not any((data/k).exists() for k in files),"expected new recovery files")
    archive(data,files,not prepare)
    return parent,arms,plan


def receipt(root, arm, replay, context):
    parent,arms,plan = context
    ids = [q["case_id"] for q in arms[arm]]
    record = check_training(root/"recover",arm,plan,ids,{"arms":{}},replay)
    check(record["arm"]==arm and record["plan"]==sha(root/"data"/PLAN) and
          record["wrapper"]==plan["wrapper"] and record["response"]=="multiline" and
          record["target"]==sha(P/"train_response_v4.py") and record["optimizer_restarted"] is True,
          "unregistered recovery")
    for field in ("model_id","revision","weight_sha256","execution","lora","trainable_parameters"):
        check(parent[field]==record[field],"changed setting: "+field)
    check(record["parent"]==parent["artifact_sha256"] and
          record["parameter_sha256_before"]==parent["parameter_sha256_after"],"wrong recovery parent")
    return record


def train(root, arm, snapshot):
    import train_lora
    from peft import PeftModel
    context = inputs(root)
    parent,_,plan = context
    start = root/"train/point/adapter"
    manifest = root/"data"/(arm+".jsonl")
    dest = root/"recover/train"/arm
    check(not dest.exists(),"expected a new recovery folder")
    check(all(sha(start/k)==v for k,v in parent["artifact_sha256"].items()),"adapter changed")

    def resume(base, config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(n,x) for n,x in model.named_parameters() if x.requires_grad]
        check(train_lora.parameter_digest(params)==parent["parameter_sha256_after"],"parent load mismatch")
        return model

    old = train_lora.make_batch,train_lora.get_peft_model,sys.argv
    try:
        train_lora.make_batch = rebuild(old[0])
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(manifest),
                    "--steps",str(STEPS),"--lr",str(LR),"--seed",str(SEED),"--output",str(dest)]
        train_lora.main()
    finally:
        train_lora.make_batch,train_lora.get_peft_model,sys.argv = old
    path = dest/"train-receipt.json"
    result = load(path)
    result.update(arm=arm,parent=parent["artifact_sha256"],optimizer_restarted=True,
                  plan=sha(root/"data"/PLAN),wrapper=plan["wrapper"],response="multiline",
                  target=sha(P/"train_response_v4.py"))
    path.write_bytes(encode(result))
    receipt(root,arm,False,context)


def diagnostics(report, paired):
    report.pop("selected")
    report["original"].pop("selected",None)
    rows = [json.loads(line) for line in paired.splitlines()]
    highest = [q for q in rows if not q["probe"] and q["task"]=="highest"]
    check(len(highest)==4,"highest coverage")
    report.update(candidate=None,diagnostic_only=True,may_check_transfer=False,
                  raw_highest={k:sum(q["outputs"][k]["raw"]=="correct" for q in highest)
                               for k in report["protection"]})
    return report


def score(root, replay=False):
    main = original.development(root,True)
    check(not main["may_check_transfer"],"only after v18 development failure")
    context = inputs(root,replay)
    parent,arms,plan = context
    records = {a:receipt(root,a,replay,context) for a in ARMS}
    original.compare({"difference":records["mixed"],"point":records["readback"]},
                     {"difference":arms["mixed"],"point":arms["readback"]})
    paths = dict(base=V3/"dev/base",point=root/"dev/point")
    paths.update({a:root/"recover/dev"/a for a in ARMS})
    adapters = dict(point=parent["artifact_sha256"])
    adapters.update({a:r["artifact_sha256"] for a,r in records.items()})
    check(len({a["adapter_model.safetensors"] for a in adapters.values()})==3,"duplicate weights")
    report,paired = screen(paths,adapters,load(P/"response-plan-v4.json"))
    diagnostics(report,paired)
    for field in ("protection","original"):
        a,b = report[field],main[field]
        if field=="original":
            a,b = a["checks"],b["checks"]
        check(a["point"]==b["point"],"parent metrics drift")
    report.update(plan=sha(root/"data"/PLAN),scenes=plan["scenes"],adapters=adapters,
                  dev=sha(root/"scores/dev.json"),
                  receipts={a:sha(root/"recover/train"/a/"train-receipt.json") for a in ARMS})
    archive(root/"scores",{"recover.json":encode(report),"recover.jsonl":paired},replay)
    for arm in ("point",*ARMS):
        change = report["original"]["checks"][arm]["changes"]
        print(arm,sum(x["passed"] for x in change.values()),"/7 raw highest",report["raw_highest"][arm],
              "/4 schema",report["protection"][arm]["schema"],"/24")
    print("Diagnostic only. No transfer.")
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.prepare and not (args.arm or args.model_snapshot or args.replay):
        print(inputs(args.root,prepare=True)[2])
    elif args.arm and args.model_snapshot and not (args.prepare or args.replay):
        train(args.root,args.arm,args.model_snapshot)
    elif not (args.arm or args.model_snapshot or args.prepare):
        score(args.root,args.replay)
    else:
        parser.error("use --prepare, --arm NAME --model-snapshot PATH, or score with optional --replay")
