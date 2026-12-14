"""Post hoc next-digit diagnostic, restricted to numeric base errors on the two dev panels."""

import argparse
import gc
import json
from pathlib import Path
import re

from select_gap_study import (ARCHIVE, V3, check, check_hash, evaluate,
                              load_json, read_cases, sha256)


def first_error(text, observed, expected):
    """Find the first differing digit. Do not compare a delimiter with a digit."""
    if type(observed) is not int or type(expected) is not int or min(observed, expected) < 0:
        return None
    found = list(re.finditer(r'"answer"\s*:\s*"?([0-9]+)', text))
    if len(found) != 1 or found[0][1] != str(observed):
        return None
    for i, (wrong, gold) in enumerate(zip(str(observed), str(expected))):
        if wrong != gold:
            return text[:found[0].start(1) + i], wrong, gold
    return None


def collect(args):
    from run_baseline import read_cases as with_images

    requests, skipped = [], []
    for split, data, folder, archive in (
            ("dev", args.prior_data, V3 / "dev/base", V3),
            ("fresh", args.data, args.root / "fresh/base", ARCHIVE)):
        manifest = data / split / "combined.jsonl"
        expected = archive / "data" / split
        check(manifest.read_bytes() == (expected / "manifest.jsonl").read_bytes()
              + (expected / "probes.jsonl").read_bytes(), "dev input changed")
        raw = read_cases(folder / "predictions.jsonl")
        paired = read_cases(args.root / "scores" / f"{split}.jsonl")
        for case, image in with_images(manifest):
            key = case["case_id"]
            row = paired[key]
            observed = row["outputs"]["base"]["answer"]
            if case["answer_type"] != "integer" or observed == case["expected"]:
                continue
            point = first_error(raw[key]["output"], observed, case["expected"])
            if point is None:
                skipped.append(key)
                continue
            prefix, wrong, gold = point
            record = dict(split=split, case_id=key, task=case["task"], probe=row["probe"],
                          observed=observed, expected=case["expected"], prefix=prefix,
                          wrong_digit=wrong, gold_digit=gold, models={})
            requests.append((record, case["question"], image, raw[key]["input_tokens"]))
    return requests, skipped


def query(processor, record, question, path, count):
    from PIL import Image
    from run_baseline import SYSTEM_PROMPT

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = record["prefix"]
    encode = lambda text: processor.tokenizer.encode(text, add_special_tokens=False)
    tokens = encode(prefix)
    options = []
    for digit in (record["gold_digit"], record["wrong_digit"]):
        ids = encode(digit)
        check(len(ids) == 1 and encode(prefix + digit) == tokens + ids, "non-atomic digit")
        options.append(ids[0])
    with Image.open(path) as image:
        inputs = processor(text=[prompt + prefix], images=[image.convert("RGB")], return_tensors="pt")
    ids = inputs.input_ids[0].tolist()
    check(len(ids) == count + len(tokens) and ids[count:] == tokens, "prefix token boundary changed")
    return inputs, options


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "prior-data", "reference", "root", "model-snapshot", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists(), "use a new destination")
    for name, data in evaluate(args.root, False).items():
        check((args.root / "scores" / name).read_bytes() == data, "mismatched scores")
    selection_path = args.root / "scores/selection.json"
    selection = load_json(selection_path)
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == MODEL_REVISION, "wrong revision")
    check_hash(snapshot / "model.safetensors", WEIGHTS_SHA256)
    for name, digest in load_json(ARCHIVE / "preflight.json")["processor_files_sha256"].items():
        check_hash(snapshot / name, digest)
    requests, skipped = collect(args)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    prepared = [(row, *query(processor, row, q, image, count)) for row, q, image, count in requests]
    for name in ("base", *selection["adapter_sha256"]):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": "cuda:0"},
        ).eval()
        if name != "base":
            folder = (args.reference / "train" / (name[6:] + "-5e-7") if name.startswith("prior-")
                      else args.root / "train" / name) / "adapter"
            for file, digest in selection["adapter_sha256"][name].items():
                check_hash(folder / file, digest)
            model = PeftModel.from_pretrained(model, folder, local_files_only=True).eval()
        with torch.inference_mode():
            for row, inputs, (gold, wrong) in prepared:
                batch = {k: v.to("cuda:0") for k, v in inputs.items()}
                logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                check(torch.isfinite(logits).all().item(), "non-finite logits")
                row["models"][name] = dict(gold_minus_wrong=(logits[gold] - logits[wrong]).item(),
                                           gold_rank=1 + int((logits > logits[gold]).sum().item()),
                                           argmax_is_wrong=logits.argmax().item() == wrong)
        print(name, len(prepared), "digit comparisons", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    report = {
        "scope": "Post hoc only. Teacher force the baseline response up to the first differing digit. "
                 "Gold logit minus baseline digit logit, not sequence probability or a selection input.",
        "selection_sha256": sha256(selection_path), "script_sha256": sha256(Path(__file__)),
        "skipped_numeric_errors": skipped, "cases": [entry[0] for entry in requests],
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
