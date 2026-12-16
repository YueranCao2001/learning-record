"""Single training-distribution comparison after the step-200 trial stops."""
import argparse
from pathlib import Path
import sys

from build_offset import encode
from build_short_contrast import check, read, sha
from build_spread_v7 import parents, replay as verify_spread
from build_transfer_v6 import history
from score_mask_v6 import gradients
from score_response_v4 import archive, check_training, screen, load, V3
from score_stop_v7 import DATA, DAY, MASK, P, PIN, run, regression
from train_mask_v6 import inputs, CONTROLS
from train_response_v4 import rebuild

MANIFEST = "7f9513328e8cad3eb7d8977203ffd49a8ed33b4765133284ec62f1f0bd38aba1"
AUDIT = "893c64f63d256c3a192ce17e05a071ff72403bab40b19f7d43a42005ef46e5b7"


def disjoint(data):
    paths = [f for f in history() if f.parent.name in ("dev","fresh","holdout")]
    paths += [DATA/"combined.jsonl", DAY/"transfer-v6/data/combined.jsonl"]
    check(len(paths)==16, "historical panel inventory")
    prior = [r for f in paths for r in read(f)]
    for field in ("image_sha256","values"):
        protected = {str(r[field]) for r in prior if field in r}
        check(not protected.intersection(str(r[field]) for r in data if field in r), "shared "+field)
    return {f.relative_to(P).as_posix():sha(f) for f in paths}


def prepare(stopped,source):
    decision = run(stopped,True)
    gate = stopped/"scores/transfer.json"
    if decision["may_check_regression"]:
        check(not regression(stopped,True)["may_open_fresh"], "unnecessary fallback")
        gate = stopped/"scores/regression.json"
    check(sha(source/"audit.json")==AUDIT and verify_spread(source)["manifest"]==MANIFEST, "dataset changed")
    rows = read(source/"manifest.jsonl")
    old = parents()
    check(len(rows)==200 and [r["case_id"] for r in old]==[r["case_id"] for r in rows] and
          rows[128:]==old[128:], "changed controls")
    plan,controls,_ = inputs()
    settings = plan["stages"]["full"]
    info = dict(protocol=PIN, previous_decision=sha(gate), manifest=MANIFEST, audit=AUDIT, exclusions=disjoint(rows),
                seed=plan["seed"], steps=settings["steps"], lr=settings["lr"], parent=controls["names"]["artifact_sha256"])
    return info,rows,controls["names"]


def train(root,stopped,previous,snapshot):
    import train_lora
    from peft import PeftModel

    info,_,before = prepare(stopped,root/"data")
    start = previous/CONTROLS["names"]/"adapter"
    check(all(sha(start/f)==v for f,v in info["parent"].items()), "wrong parent")
    output = root/"train/spread"
    check(not output.exists(),"use a fresh training run")

    def resume(base,config):
        model = PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params)==before["parameter_sha256_after"], "wrong parameter digest")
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
    result = load(receipt)
    result.update(design=info, wrapper=sha(Path(__file__)), target=sha(P/"train_response_v4.py"),
                  optimizer_restarted=True, response="multiline")
    receipt.write_bytes(encode(result))


def score(root,stopped,replay):
    info,rows,before = prepare(stopped,root/"data")
    config = dict(seed=info["seed"],steps=info["steps"],lr=info["lr"],manifest_sha256={"spread":MANIFEST})
    record = check_training(root,"spread",config,[r["case_id"] for r in rows],{"arms":{}},replay)
    ref = load(MASK/"train/full/train-receipt.json")
    check(record["parameter_sha256_before"]==before["parameter_sha256_after"] and record["design"]==info and
          record["wrapper"]==sha(Path(__file__)) and record["target"]==sha(P/"train_response_v4.py") and
          all(record[k]==ref[k] for k in ("model_id","revision","weight_sha256","trainer_sha256","optimizer",
              "parameter_sha256_before","seed","steps","lora","execution","optimizer_restarted","response",
              "target","trainable_parameters")), "unmatched training")
    old = {r["case_id"]:r for r in parents()}
    fresh = {r["case_id"]:r for r in rows}
    for a,b in zip(ref["step_logs"],record["step_logs"],strict=True):
        k = a["case_id"]
        check(k==b["case_id"] and a["step"]==b["step"] and
              b["supervised_tokens"]-a["supervised_tokens"]==
              len(str(fresh[k]["expected"]))-len(str(old[k]["expected"])), "order or token mismatch")
    plan = load(P/"response-plan-v4.json")
    base = V3/"dev/base"
    paths = dict(base=base,full=MASK/"dev/full",spread=root/"dev/spread")
    adapters = dict(full=ref["artifact_sha256"],spread=record["artifact_sha256"])
    comparison,paired = screen(paths,adapters,plan)
    terminal,_ = screen(dict(base=base,spread=paths["spread"]),dict(spread=adapters["spread"]),plan)
    comparison.pop("selected")
    comparison.update(scope="One distribution change. Development only.",
                      receipt=sha(root/"train/spread/train-receipt.json"),design=info,
                      gradients={arm:gradients([x for x in r["step_logs"] if "scene" in old[x["case_id"]]])
                                 for arm,r in (("full",ref),("spread",record))},
                      candidate="spread", may_check_transfer=terminal["selected"]=="spread")
    archive(root/"scores",{"dev.json":encode(comparison),"dev.jsonl":paired},replay)
    trial = comparison["original"]["checks"]["spread"]
    print("Spread development",sum(x["passed"] for x in trial["changes"].values()),"/7",trial["rank"])
    print("May check transfer",comparison["may_check_transfer"])
    return comparison


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stopped",type=Path,required=True)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.model_snapshot and args.previous:
        train(args.root,args.stopped,args.previous,args.model_snapshot)
    else:
        score(args.root,args.stopped,args.replay)
