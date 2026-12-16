"""Controlled full-response SFT. Keep the original prompt, train only the assistant span."""
import argparse
import json
from pathlib import Path
import sys

from build_short_contrast import check, sha, read

# Per arm: training file, steps, formatting. Fixed before any v4 development generation.
TRIALS = {
    "pretty": ("manifest.jsonl", 96, "multiline"),
    "compact": ("manifest.jsonl", 96, "compact"),
    "paired": ("half.jsonl", 192, "multiline"),
    "balanced": ("manifest.jsonl", 288, "multiline"),
}
LR = 1.25e-5
SEED = 608


def target(case):
    answer, unit = case["expected"], case["unit"]
    if case["task"] == "highest":
        check(isinstance(answer, str) and answer and unit is None, "invalid category")
    else:
        check(case["task"] in ("read", "difference") and type(answer) is int and
              isinstance(unit, str) and unit, "invalid numeric answer")
    return json.dumps(dict(answer=answer, unit=unit), ensure_ascii=False, indent=2)


def rebuild(original):
    import torch

    def batch(processor, case, image):
        data, _ = original(processor, case, image)
        start = int((data["labels"][0] != -100).nonzero()[0].item())
        tokenizer = processor.tokenizer
        answer = target(case)
        tail = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        check(tokenizer.decode(tail[:-1], clean_up_tokenization_spaces=False) == answer and
              tail.count(tokenizer.eos_token_id) == 1, "assistant boundary")
        for name in ("input_ids", "attention_mask", "labels"):
            prefix = data[name][:, :start]
            suffix = [1]*len(tail) if name == "attention_mask" else tail
            data[name] = torch.cat([prefix, prefix.new_tensor([suffix])], dim=1)
        check((data["labels"][:, :start] == -100).all().item() and
              torch.equal(data["labels"][:, start:], data["input_ids"][:, start:]), "loss mask")
        return data, len(tail)
    return batch


def train(cli):
    import train_lora
    filename, steps, style = TRIALS[cli.name]
    path = cli.data / filename
    rows = read(path)
    check(len(rows) == steps == len({r["case_id"] for r in rows}), "training size")
    check(sum(r["task"] == "highest" for r in rows) == 16, "category coverage")
    for row in rows:
        target(row)
    saved, old = sys.argv, train_lora.make_batch
    try:
        if style == "multiline":
            train_lora.make_batch = rebuild(old)
        sys.argv = ["train_lora.py", "--model-snapshot", str(cli.model_snapshot), "--manifest", str(path),
                    "--steps", str(steps), "--lr", str(LR), "--seed", str(SEED), "--output", str(cli.output)]
        train_lora.main()
    finally:
        sys.argv, train_lora.make_batch = saved, old
    receipt = cli.output / "train-receipt.json"
    result = json.loads(receipt.read_bytes())
    result.update(variant=cli.name, response_format=style, wrapper_sha256=sha(Path(__file__)))
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--name", choices=TRIALS, required=True)
    for arg in ("data", "model-snapshot", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    train(parser.parse_args())
