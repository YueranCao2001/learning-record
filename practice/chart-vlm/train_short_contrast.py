"""Train direct answers in the numeric context used by the frozen base on chart questions."""
import argparse
import json
from pathlib import Path
import sys

from build_short_contrast import P, check, read, sha

PLAN = P / "short-contrast-plan.json"
HEAD = '```json\n{\n  "answer": '
STOP = ",\n"


def fixed(data, name):
    plan = json.loads(PLAN.read_bytes())
    for path, value in plan["sources"].items():
        check(sha(P/path) == value, "changed source: " + path)
    check(sha(data/"data.json") == plan["data"], "changed data")
    spec = plan["arms"][name]
    pool = spec["pool"]
    manifest = data / (pool + ".jsonl")
    check(sha(manifest) == json.loads((data/"data.json").read_bytes())["pools"][pool]["sha256"], "manifest")
    check(len(read(manifest)) == plan["steps"] == 200, "training cases")
    return plan, manifest, spec


def numeric_batch(original, log):
    import torch

    def build(processor, case, image_path):
        batch, _ = original(processor, case, image_path)
        check(case["task"] in ("read", "difference") and type(case["expected"]) is int, "integer task")
        prefix = int((batch["labels"][0] != -100).nonzero()[0].item())
        tokenizer = processor.tokenizer
        digits = str(case["expected"])
        parts = [tokenizer.encode(piece, add_special_tokens=False) for piece in (HEAD, digits, STOP)]
        head, value, stop = parts
        tail = head + value + stop
        check(len(head) == 9 and len(value) == len(digits) and len(stop) == 1 and
              tokenizer.encode(HEAD + digits + STOP, add_special_tokens=False) == tail, "token boundary")
        for field in ("input_ids", "attention_mask", "labels"):
            array = batch[field][:, :prefix]
            extra = {"input_ids": tail, "attention_mask": [1]*len(tail),
                     "labels": [-100]*len(head) + value + stop}[field]
            batch[field] = torch.cat((array, array.new_tensor([extra])), dim=1)
        check((batch["labels"][0, :prefix+len(head)] == -100).all().item(), "prompt leaked")
        log.append(value + stop)
        return batch, len(value)+1
    return build


def launch(cli):
    import train_lora as trainer

    plan, manifest, spec = fixed(cli.data, cli.name)
    path = cli.output / "train-receipt.json"
    previous, original, log = sys.argv, trainer.make_batch, []
    try:
        trainer.make_batch = numeric_batch(original, log)
        sys.argv = ["train_lora.py", "--model-snapshot", str(cli.model_snapshot), "--manifest", str(manifest),
                    "--steps", str(plan["steps"]), "--seed", str(plan["seed"]), "--lr", str(spec["lr"]),
                    "--output", str(cli.output)]
        trainer.main()
    finally:
        sys.argv = previous
        trainer.make_batch = original
    result = json.loads(path.read_bytes())
    check(len(log) == result["steps"] and result["parameter_sha256_before"] == plan["initial"], "training drift")
    result.update(arm=cli.name, plan_sha256=sha(PLAN), context=HEAD, suffix=STOP, token_labels=log,
                  wrapper_sha256=sha(Path(__file__)))
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", required=True)
    for flag in ("data", "model-snapshot", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    launch(parser.parse_args())
