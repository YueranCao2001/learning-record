"""Keep the full-response optimizer and order fixed, change ten step-20 training images."""
import argparse
from pathlib import Path
import sys

from build_halfstep_v8 import check_overlap
from build_local_gaps_v8 import replay as verify_data
from build_offset import encode
from build_short_contrast import check, read, sha
from score_halfstep_v8 import DATA, DAY, P, PIN, archive, load, run
from score_mask_v6 import gradients
from score_response_v4 import check_training, screen, V3
from train_mask_v6 import inputs, CONTROLS
from train_response_v4 import rebuild
from train_spread_v7 import disjoint

MANIFEST = "9799335d9e76404752fdf7bfcb12803fb53bbdfd4122b3a75e79ba3d6f1f6233"
AUDIT = "db669f7a3db23bd159d8901f5fb6ddbbe3ca3c7d596d51d08fd54f938ca86eca"
OLD = DAY/"spread-v7"


def prepare(diagnosis,source):
    verdict = run(diagnosis,True)
    check(verdict["run_one_training_control"], "control not triggered")
    check(sha(source/"audit.json")==AUDIT and verify_data(source)["manifest"]==MANIFEST,"input drift")
    rows = read(source/"manifest.jsonl")
    excluded = disjoint(rows)
    extra = DATA/"combined.jsonl"
    check_overlap(rows,[extra])
    excluded[extra.relative_to(P).as_posix()] = sha(extra)
    plan,controls,_ = inputs()
    info = dict(protocol=PIN, diagnosis=sha(diagnosis/"scores/diagnosis.json"), audit=AUDIT,
                exclusions=excluded, seed=plan["seed"], steps=200, lr=plan["stages"]["full"]["lr"],
                parent=controls["names"]["artifact_sha256"])
    return info,rows,controls["names"]


def train(root,diagnosis,previous,snapshot):
    import train_lora
    from peft import PeftModel

    info,_,before = prepare(diagnosis,root/"data")
    start = previous/CONTROLS["names"]/"adapter"
    check(all(sha(start/f)==v for f,v in info["parent"].items()),"wrong parent adapter")
    output = root/"train/local"
    check(not output.exists(),"use a new directory")

    def resume(base,config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params)==before["parameter_sha256_after"], "wrong initial parameters")
        return model

    old = train_lora.make_batch, train_lora.get_peft_model, sys.argv
    try:
        train_lora.make_batch = rebuild(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(root/"data/manifest.jsonl"),
                    "--steps",str(info["steps"]),"--lr",str(info["lr"]),"--seed",str(info["seed"]),
                    "--output",str(output)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = old
    receipt = output/"train-receipt.json"
    record = load(receipt)
    record.update(design=info,wrapper=sha(Path(__file__)),target=sha(P/"train_response_v4.py"),
                  optimizer_restarted=True,response="multiline")
    receipt.write_bytes(encode(record))


def match(ref,record):
    fields = ("model_id","revision","weight_sha256","trainer_sha256","optimizer","seed","execution","steps",
              "parameter_sha256_before","trainable_parameters","lora","target","optimizer_restarted",
              "response","supervised_tokens")
    check(all(ref[k]==record[k] for k in fields),"training settings differ")
    for before,after in zip(ref["step_logs"],record["step_logs"],strict=True):
        check(all(before[k]==after[k] for k in ("case_id","step","supervised_tokens")), "sample or token drift")


def score(root,diagnosis,replay):
    info,rows,before = prepare(diagnosis,root/"data")
    config = dict(seed=info["seed"],steps=info["steps"],lr=info["lr"],manifest_sha256={"local":MANIFEST})
    record = check_training(root,"local",config,[r["case_id"] for r in rows],{"arms":{}},replay)
    check(record["parameter_sha256_before"]==before["parameter_sha256_after"] and
          record["wrapper"]==sha(Path(__file__)) and record["target"]==sha(P/"train_response_v4.py")
          and record["design"]==info,"local receipt mismatch")
    ref = load(OLD/"train/spread/train-receipt.json")
    match(ref,record)
    base = V3/"dev/base"
    settings = load(P/"response-plan-v4.json")
    paths = dict(base=base,spread=OLD/"dev/spread",local=root/"dev/local")
    adapters = dict(spread=ref["artifact_sha256"],local=record["artifact_sha256"])
    report,paired = screen(paths,adapters,settings)
    eligible,_ = screen(dict(base=base,local=paths["local"]),dict(local=adapters["local"]),settings)
    report.pop("selected")
    modified = {x["case_id"] for x in load(root/"data/audit.json")["changed"]}
    report.update(scope="Development only. No selection among old checkpoints.",candidate="local",
                  design=info, receipt=sha(root/"train/local/train-receipt.json"),adapter=adapters["local"],
                  modified_gradients={k:gradients([x for x in v["step_logs"] if x["case_id"] in modified])
                                      for k,v in (("spread",ref),("local",record))},
                  may_check_transfer=eligible["selected"]=="local")
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":paired},replay)
    arm = report["original"]["checks"]["local"]
    print("Local dev",sum(c["passed"] for c in arm["changes"].values()),"/7",arm["rank"])
    print("May check transfer",report["may_check_transfer"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--diagnosis",type=Path,required=True)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.model_snapshot and args.previous:
        train(args.root,args.diagnosis,args.previous,args.model_snapshot)
    else:
        score(args.root,args.diagnosis,args.replay)
