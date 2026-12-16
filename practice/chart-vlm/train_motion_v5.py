"""Resume the v4 checkpoint and teach complete answers on one-endpoint interventions."""
import argparse
from pathlib import Path
import sys

from build_motion_v5 import PREV, verify
from build_short_contrast import P, check, sha, read
from build_offset import encode
from score_response_v4 import load
from train_response_v4 import SEED, rebuild

PLAN = P/"motion-plan-v5.json"
PARENT = PREV/"reads/train/read/train-receipt.json"


def verify_data(data):
    plan = load(PLAN)
    for f, digest in plan["code"].items():
        check(sha(P/f)==digest, "script changed "+f)
    check(sha(PARENT)==plan["parent"] and sha(data/"audit.json")==plan["audit"], "provenance")
    check(sha(data/"manifest.jsonl")==plan["manifest"]==load(data/"audit.json")["manifest"], "manifest")
    rows = read(data/"manifest.jsonl")
    verify(rows)
    return plan, rows


def run(root, source, snapshot, arm):
    import train_lora
    from peft import PeftModel

    data = root/"data"
    plan, rows = verify_data(data)
    parent = load(PARENT)
    check(all(sha(source/f)==h for f,h in parent["artifact_sha256"].items()), "starting adapter")
    output = root/"train"/arm
    before = train_lora.get_peft_model, train_lora.make_batch, sys.argv

    def resume(base, cfg):
        model = PeftModel.from_pretrained(base, source, is_trainable=True, local_files_only=True)
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params)==parent["parameter_sha256_after"], "wrong initial parameters")
        return model

    try:
        train_lora.get_peft_model = resume
        train_lora.make_batch = rebuild(train_lora.make_batch)
        sys.argv = ["train_lora.py","--model-snapshot",str(snapshot),"--manifest",str(data/"manifest.jsonl"),
                    "--steps",str(len(rows)),"--lr",str(plan["lr"][arm]),"--seed",str(SEED),"--output",str(output)]
        train_lora.main()
    finally:
        train_lora.get_peft_model, train_lora.make_batch, sys.argv = before
    receipt = output/"train-receipt.json"
    result = dict(load(receipt), parent=parent["artifact_sha256"], arm=arm, response="multiline",
                  plan=sha(PLAN), optimizer_restarted=True)
    receipt.write_bytes(encode(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root","adapter","model-snapshot"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--arm", choices=load(PLAN)["lr"], required=True)
    args = parser.parse_args()
    run(args.root, args.adapter, args.model_snapshot, args.arm)
