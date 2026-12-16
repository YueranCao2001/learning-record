"""One matched change to v4, then the same read rehearsal. No holdout input."""
import argparse
import hashlib
from pathlib import Path
import sys

from build_offset import encode
from build_short_contrast import check, lines, read, sha
from score_response_v4 import P, DAY, V3, load
from train_anchor_v4 import pool
from train_response_v4 import rebuild

PLAN = P/"mask-plan-v6.json"
PIN = "d861d6b0ad46c9372c1b196c09cf88c4940f14645f9417168e1d3c55cb228f20"
PREV = DAY/"response-v4"
CONTROLS = dict(names="follow/train/names", anchor="anchor/train/original", read="reads/train/read")


def inputs():
    check(sha(PLAN) == PIN, "protocol changed")
    plan = load(PLAN)
    controls = {}
    for key, rel in CONTROLS.items():
        path = PREV/rel/"train-receipt.json"
        check(sha(path) == plan["controls"][key], "historical receipt")
        controls[key] = load(path)
    data = dict(full=pool(), rehearsed=[x for x in read(V3/"data/train/manifest.jsonl") if x["task"]=="read"])
    for arm, rows in data.items():
        spec = plan["stages"][arm]
        ref = controls[spec["reference"]]
        check(hashlib.sha256(lines(rows)).hexdigest() == spec["manifest"] == ref["manifest_sha256"]
              and len(rows) == spec["steps"] == ref["steps"] and spec["lr"] == ref["optimizer"]["lr"]
              and plan["seed"] == ref["seed"], "unmatched control")
    for parent, child in (("names","anchor"), ("anchor","read")):
        check(controls[child]["parent"] == controls[parent]["artifact_sha256"] and
              controls[child]["parameter_sha256_before"] == controls[parent]["parameter_sha256_after"], "lineage")
    return plan, controls, data


def train(root, previous, snapshot, arm):
    import train_lora
    from peft import PeftModel

    plan, controls, data = inputs()
    spec = plan["stages"][arm]
    if arm == "full":
        source = previous/"anchor/data"
        folder = previous/CONTROLS["names"]
        before = controls["names"]
    else:
        source = previous/"reads/data"
        folder = root/"train/full"
        before = load(folder/"train-receipt.json")
        check(before["plan"] == PIN and before["arm"] == "full"
              and before["parent"] == controls["names"]["artifact_sha256"], "wrong full stage")
    manifest = source/"manifest.jsonl"
    check(sha(manifest) == spec["manifest"] and read(manifest) == data[arm], "training input changed")
    check(all(sha(folder/"adapter"/f) == d for f,d in before["artifact_sha256"].items()), "parent artifact")
    dest = root/"train"/arm
    check(not dest.exists(), "use a fresh training directory")

    def resume(base, config):
        model = PeftModel.from_pretrained(base, folder/"adapter", is_trainable=True, local_files_only=True)
        params = [(n, p) for n,p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params) == before["parameter_sha256_after"], "wrong starting values")
        return model

    old = train_lora.make_batch, train_lora.get_peft_model, sys.argv
    try:
        train_lora.make_batch = rebuild(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py", "--model-snapshot", str(snapshot), "--manifest", str(manifest),
                    "--steps", str(spec["steps"]), "--lr", str(spec["lr"]), "--seed", str(plan["seed"]),
                    "--output", str(dest)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = old
    receipt = dest/"train-receipt.json"
    run = load(receipt)
    run.update(arm=arm, parent=before["artifact_sha256"], optimizer_restarted=True, plan=PIN,
               wrapper=sha(Path(__file__)), target=sha(P/"train_response_v4.py"), response="multiline")
    receipt.write_bytes(encode(run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--arm", choices=("full","rehearsed"), required=True)
    args = parser.parse_args()
    train(args.root, args.previous, args.model_snapshot, args.arm)
