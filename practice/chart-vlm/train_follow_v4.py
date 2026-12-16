"""A paired follow-up: continue the same JSON adapter with varied category questions and gap rehearsals."""
import argparse
from pathlib import Path
import json
from shutil import copyfile
import sys

from build_short_contrast import check, read, lines, sha
from build_balanced_v4 import isolation
from score_response_v4 import DATA, FRESH, P, V3, inputs
from train_response_v4 import rebuild, SEED

QUESTIONS = ("请用横坐标上的原文作答，最高的是哪一项？", "哪个类别的数值最大？请直接回答它的名称。")
# Steps in a single shuffled pass. Same starting checkpoint for each comparison.
REPAIRS = {"names": (32, 4e-6), "joint": (160, 4e-6), "strong": (160, 1.2e-5)}
PARENT = "paired"


def samples(name):
    rows = read(DATA/"manifest.jsonl")
    labels = [dict(r, case_id=r["case_id"]+f"-name-{i}", question=q)
              for r in rows[:96] if r["task"] == "highest" for i, q in enumerate(QUESTIONS)]
    check(len(labels) == 32, "name examples")
    if name == "names":
        return labels
    # Use all 32 visual contexts equally. Within each context show the close gap twice
    # and two wider controls once each. Never modify the expected answers.
    gaps = []
    for r in rows[96:]:
        step = r["tick_step"]
        if r["expected"] in (step, 2*step):
            gaps.append(r)
        if r["expected"] == step//2-1:
            gaps.extend((r, dict(r, case_id=r["case_id"]+"-replay")))
    check(len(gaps) == 128, "gap coverage")
    return labels + gaps


def make_data(root, data):
    inputs()
    for name in ("names", "joint"):
        rows = samples(name)
        for split in (V3/"data/dev", V3/"data/holdout", FRESH/"data/holdout"):
            isolation(rows, read(split/"manifest.jsonl")+read(split/"probes.jsonl"))
        out = root/name
        (out/"images").mkdir(parents=True, exist_ok=False)
        for r in rows:
            path = out/r["image_path"]
            if not path.exists():
                copyfile(data/r["image_path"], path)
            check(sha(path) == r["image_sha256"], "training image")
        (out/"manifest.jsonl").write_bytes(lines(rows))


def run(cli):
    import train_lora
    from peft import PeftModel
    parent = cli.root/"train"/PARENT
    previous = json.loads((parent/"train-receipt.json").read_bytes())
    check(all(sha(parent/"adapter"/n) == v for n, v in previous["artifact_sha256"].items()), "parent")
    manifest = cli.root/"follow/data"/("names" if cli.name == "names" else "joint")/"manifest.jsonl"
    check(read(manifest) == samples(cli.name), "manifest drift")
    steps, lr = REPAIRS[cli.name]
    output = cli.root/"follow/train"/cli.name
    original = train_lora.make_batch, train_lora.get_peft_model, sys.argv

    def resume(base, config):
        model = PeftModel.from_pretrained(base, parent/"adapter", is_trainable=True, local_files_only=True)
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        check(train_lora.parameter_digest(params) == previous["parameter_sha256_after"], "resume digest")
        return model

    try:
        train_lora.make_batch = rebuild(train_lora.make_batch)
        train_lora.get_peft_model = resume
        sys.argv = ["train_lora.py", "--model-snapshot", str(cli.model_snapshot), "--manifest", str(manifest),
                    "--steps", str(steps), "--lr", str(lr), "--seed", str(SEED), "--output", str(output)]
        train_lora.main()
    finally:
        train_lora.make_batch, train_lora.get_peft_model, sys.argv = original
    receipt = output/"train-receipt.json"
    run = json.loads(receipt.read_bytes())
    run.update(variant=cli.name, parent=previous["artifact_sha256"], wrapper_sha256=sha(Path(__file__)),
               optimizer_restarted=True, response_format="multiline")
    receipt.write_text(json.dumps(run, indent=2, ensure_ascii=False)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--name", choices=REPAIRS)
    parser.add_argument("--model-snapshot", type=Path)
    args = parser.parse_args()
    if args.data:
        make_data(args.root/"follow/data", args.data)
    else:
        if not (args.name and args.model_snapshot):
            parser.error("training requires --name and --model-snapshot")
        run(args)
