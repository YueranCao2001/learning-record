"""One independent read-rehearsal experiment after stopping the mixed-loss comparison."""
import argparse
from pathlib import Path
import sys
from shutil import copyfile
import hashlib

from build_short_contrast import check, sha, read, lines
from build_offset import encode
from score_response_v4 import V3, DAY, P, inputs, screen, check_training, archive, load
from score_anchor_v4 import select
from score_follow_v4 import compare, regression_ok
from score_short_contrast import exact_reload
from train_response_v4 import rebuild, SEED

PLAN = P/"read-rehearsal-v4.json"


def prior(root):
    plan = load(PLAN)
    old = root/"anchor/scores/selection.json"
    parent = root/"anchor/train/original"
    check(sha(old) == plan["decision"] and sha(parent/"train-receipt.json") == plan["source"]
          and sha(Path(__file__)) == plan["script"], "input drift")
    check(load(old)["selected"] is None and load(old)["original"]["dev_ranking"][0] == "original", "parent")
    rows = [q for q in read(V3/"data/train/manifest.jsonl") if q["task"] == "read"]
    check(len(rows) == 32 and hashlib.sha256(lines(rows)).hexdigest() == plan["reads"], "read manifest")
    return parent, rows, plan


def train(root, source, snapshot):
    import train_lora
    from peft import PeftModel
    parent, rows, plan = prior(root)
    original = load(parent/"train-receipt.json")
    check(all(sha(parent/"adapter"/f) == d for f, d in original["artifact_sha256"].items()), "parent weights")
    dest = root/"reads"
    (dest/"data/images").mkdir(parents=True, exist_ok=False)
    for row in rows:
        copyfile(source/row["image_path"], dest/"data"/row["image_path"])
    manifest = dest/"data/manifest.jsonl"
    manifest.write_bytes(lines(rows))

    def resume(base, config):
        model = PeftModel.from_pretrained(base, parent/"adapter", is_trainable=True, local_files_only=True)
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params) == original["parameter_sha256_after"], "resume mismatch")
        return model

    old = train_lora.make_batch, train_lora.get_peft_model, sys.argv
    output = dest/"train/read"
    try:
        train_lora.make_batch = rebuild(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py", "--model-snapshot", str(snapshot), "--manifest", str(manifest),
                    "--steps", "32", "--lr", str(plan["lr"]), "--seed", str(SEED), "--output", str(output)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = old
    receipt = output/"train-receipt.json"
    receipt.write_bytes(encode(dict(load(receipt), plan=sha(PLAN), parent=original["artifact_sha256"])))


def score(root, replay):
    check(select(root, True)["selected"] is None, "anchor drift")
    parent, rows, plan = prior(root)
    original = load(parent/"train-receipt.json")
    folder = root/"reads"
    spec = dict(steps=32, seed=SEED, lr=plan["lr"], manifest_sha256={"read": plan["reads"]})
    run = check_training(folder, "read", spec, [q["case_id"] for q in rows], {"arms": {}}, replay)
    check(run["parent"] == original["artifact_sha256"] and run["plan"] == sha(PLAN) and
          run["parameter_sha256_before"] == original["parameter_sha256_after"], "resume")
    check(all(run[k] == original[k] for k in ("lora", "model_id", "revision", "weight_sha256", "execution",
                                               "trainable_parameters")), "training drift")
    adapter = run["artifact_sha256"]
    result, paired = screen(dict(base=V3/"dev/base", read=folder/"dev/read"), {"read": adapter}, inputs()[0])
    result.update(plan=sha(PLAN), adapter=adapter)
    archive(folder/"scores", {"selection.json": encode(result), "dev.jsonl": paired}, replay)
    print("Read rehearsal", result["selected"], result["original"]["checks"]["read"]["rank"])
    return result


def regression(root, replay):
    result = score(root, True)
    check(result["selected"] == "read", "ineligible")
    folder = root/"reads"
    adapter = result["adapter"]
    repeat = exact_reload(folder/"dev/read", folder/"repeat", adapter)
    info, paired, gaps = compare(V3/"data/holdout", DAY/"independent/base", folder/"regression", adapter)
    info.update(selected="read", dev_reload=repeat, may_open_fresh=not repeat["changed"] and regression_ok(info),
                scope="Seen v3, regression check only.")
    archive(folder/"scores", {"regression.json": encode(info), "regression.jsonl": lines(paired),
                              "gaps.jsonl": lines(gaps)}, replay)
    print("May open fresh:", info["may_open_fresh"])
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--model-snapshot", type=Path)
    parser.add_argument("--train", type=Path)
    args = parser.parse_args()
    if args.train and args.model_snapshot:
        train(args.root, args.train, args.model_snapshot)
    else:
        (regression if args.regression else score)(args.root, args.replay)
