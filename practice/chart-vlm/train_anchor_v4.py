"""Update digits on short contrasts, but supervise the complete response on anchor tasks."""
import argparse
from pathlib import Path
import json
from shutil import copyfile
import sys

from build_short_contrast import check, read, lines, sha
from build_offset import encode
from score_response_v4 import DATA, V3, P, archive, check_training, inputs, load, screen
from train_follow_v4 import samples, SEED
from train_response_v4 import rebuild
from score_follow_v4 import compare, regression_ok
from score_short_contrast import exact_reload

PARENT = "names"
RATES = {"moderate": 1.75e-5, "original": 3.5e-5}
HEAD = '{\n  "answer": '
CONFIG = P/"anchor-plan-v4.json"


def pool():
    gaps = samples("joint")[32:]
    anchors = [r for r in read(DATA/"manifest.jsonl")[:96] if r["task"] != "difference" or r["value_labels"]]
    rows = gaps + anchors
    check(len(gaps) == 128 and len(rows) == len({q["case_id"] for q in rows}) == 200, "training size")
    return rows


def prepare(root, data):
    check_inputs(root)
    out = root/"anchor/data"
    (out/"images").mkdir(parents=True, exist_ok=False)
    for r in pool():
        f = out/r["image_path"]
        if not f.exists():
            copyfile(data/r["image_path"], f)
        check(sha(f) == r["image_sha256"], "image mismatch")
    (out/"manifest.jsonl").write_bytes(lines(pool()))


def check_inputs(root):
    plan = load(CONFIG)
    inputs()
    check(sha(Path(__file__)) == plan["source"] and plan["rates"] == RATES and
          sha(root/"compose/scores/selection.json") == plan["composition"] and
          sha(root/"follow/train/names/train-receipt.json") == plan["parent"], "frozen inputs")
    return plan


def mixed(original):
    full = rebuild(original)

    def batch(processor, case, image):
        data, tokens = full(processor, case, image)
        if "scene" not in case:
            return data, tokens
        check(case["task"] == "difference" and not case["value_labels"], "focus task")
        tokenizer = processor.tokenizer
        labels = data["labels"]
        start = labels.shape[1]-tokens
        prefix = tokenizer.encode(HEAD, add_special_tokens=False)
        digits = str(case["expected"])
        selected = tokenizer.encode(digits+",\n", add_special_tokens=False)
        i, j = start+len(prefix), start+len(prefix)+len(selected)
        check(labels[0, start:j].tolist() == prefix+selected and len(selected) == len(digits)+1, "digit boundary")
        labels[:, :i] = -100
        labels[:, j:] = -100
        return data, len(selected)
    return batch


def train(root, snapshot, name):
    import train_lora
    from peft import PeftModel
    plan = check_inputs(root)
    parent = root/"follow/train"/PARENT
    before = load(parent/"train-receipt.json")
    check(all(sha(parent/"adapter"/f) == d for f, d in before["artifact_sha256"].items()), "parent weights")
    src = root/"anchor/data/manifest.jsonl"
    check(sha(src) == plan["manifest"] and read(src) == pool(), "manifest")
    dest = root/"anchor/train"/name
    old = train_lora.make_batch, train_lora.get_peft_model, sys.argv

    def resume(base, config):
        model = PeftModel.from_pretrained(base, parent/"adapter", is_trainable=True, local_files_only=True)
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params) == before["parameter_sha256_after"], "resume mismatch")
        return model

    try:
        train_lora.make_batch = mixed(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py", "--model-snapshot", str(snapshot), "--manifest", str(src),
                    "--steps", "200", "--lr", str(RATES[name]), "--seed", str(SEED), "--output", str(dest)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = old
    receipt = dest/"train-receipt.json"
    run = load(receipt)
    run.update(arm=name, plan=sha(CONFIG), parent=before["artifact_sha256"], optimizer_restarted=True)
    receipt.write_bytes(encode(run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--name", choices=RATES)
    parser.add_argument("--model-snapshot", type=Path)
    args = parser.parse_args()
    if args.data:
        prepare(args.root, args.data)
    elif args.name and args.model_snapshot:
        train(args.root, args.model_snapshot, args.name)
    else:
        parser.error("provide --data or a trial and a model snapshot")
