"""Same full-response LoRA restart in each predeclared density arm."""
import argparse
from pathlib import Path
import sys

from build_density_v12 import ARMS, P, check, encode, read, load, old_design, sha, verify
from score_response_v4 import V3, archive, check_training, screen
from train_mixed_v11 import LR, SEED, STEPS, rebuild

PLAN = P/"density-plan-v12.json"


def inputs(root, images=False):
    plan = load(PLAN)
    for path,digest in plan["inputs"].items():
        check(sha(P/path)==digest,"changed input: "+path)
    check(sha(root/"data/audit.json")==plan["audit"], "unregistered training data")
    return verify(root/"data", images)


def receipt(root, arm, replay):
    arms,audit = inputs(root,not replay)
    config = dict(seed=SEED,steps=STEPS,lr=LR,manifest_sha256=audit["manifests"])
    ids = [r["case_id"] for r in arms[arm]]
    record = check_training(root,arm,config,ids,{"arms":{}},replay)
    _,_,parent,reference = old_design()
    for field in ("model_id","revision","weight_sha256","optimizer","execution","seed","lora","steps",
                  "parameter_sha256_before","trainable_parameters","trainer_sha256","parent","response",
                  "target","optimizer_restarted"):
        check(record[field]==reference[field], "different start or training setting: "+field)
    check(record["arm"]==arm and record["plan"]==sha(PLAN) and record["wrapper"]==sha(Path(__file__))
          and record["parent"]==parent["artifact_sha256"],"lineage drift")
    # Replay the same permutation as v6 and reconcile supervision one answer digit at a time.
    original = {r["case_id"]:r for r in read(V3/"data/train/manifest.jsonl")}
    current = {r["case_id"]:r for r in arms[arm]}
    for a,b in zip(reference["step_logs"],record["step_logs"],strict=True):
        key = b["case_id"]
        check(a["case_id"]==key.replace("density-v12-","v3-train-"),"sample order changed")
        delta = len(str(current[key]["expected"]))-len(str(original[a["case_id"]]["expected"]))
        check(b["supervised_tokens"]==a["supervised_tokens"]+delta, "supervision changed")
    return record


def train(root, arm, snapshot, start):
    import train_lora
    from peft import PeftModel
    _,audit = inputs(root,True)
    check(all(sha(start/name)==digest for name,digest in audit["parent"].items()),"wrong parent")
    folder = root/"train"/arm
    check(not folder.exists(),"use an empty output path")

    def resume(base, config):
        return PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)

    original = train_lora.make_batch, train_lora.get_peft_model, sys.argv
    try:
        train_lora.make_batch = rebuild(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(root/"data"/(arm+".jsonl")),
                    "--steps",str(STEPS),"--seed",str(SEED),"--lr",str(LR),"--output",str(folder)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = original
    path = folder/"train-receipt.json"
    record = load(path)
    record.update(arm=arm,plan=sha(PLAN),parent=audit["parent"],optimizer_restarted=True,
                  wrapper=sha(Path(__file__)),target=sha(P/"train_response_v4.py"),response="multiline")
    path.write_bytes(encode(record))
    receipt(root,arm,False)


def development(root, replay):
    records = {k:receipt(root,k,replay) for k in ARMS}
    folders = {"base":V3/"dev/base",**{k:root/"dev"/k for k in ARMS}}
    adapters = {k:r["artifact_sha256"] for k,r in records.items()}
    settings = load(P/"response-plan-v4.json")
    for path,digest in settings["sources"].items():
        check(sha(P/path)==digest,"development dependency changed")
    result,paired = screen(folders,adapters,settings)
    only,_ = screen({k:folders[k] for k in ("base","both")},{"both":adapters["both"]},settings)
    result.pop("selected")
    result["original"].pop("selected",None)
    result.update(plan=sha(PLAN),candidate="both",may_check_transfer=only["selected"]=="both",
                  adapters=adapters,receipts={k:sha(root/"train"/k/"train-receipt.json") for k in ARMS},
                  tokens={k:r["supervised_tokens"] for k,r in records.items()})
    archive(root/"scores",{"dev.json":encode(result),"dev.jsonl":paired},replay)
    for k,c in result["original"]["checks"].items():
        print(k, sum(v["passed"] for v in c["changes"].values()),"/7",c["rank"])
    print("Check new panel:",result["may_check_transfer"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.arm and args.parent and args.model_snapshot and not args.replay:
        train(args.root,args.arm,args.model_snapshot,args.parent)
    elif not (args.arm or args.parent or args.model_snapshot):
        development(args.root,args.replay)
    else:
        parser.error("train using --arm --parent --model-snapshot, or score using [--replay]")
