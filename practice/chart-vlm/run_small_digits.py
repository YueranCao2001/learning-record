"""Compare two possible last digits under the same prefix, with no generation or training."""
import argparse
import gc
from pathlib import Path

from build_offset import check, check_hash, encode, lines, load_json, sha256
from build_small_fit import PLAN, PROJECT, frozen

HEADERS = {"training": '{"answer": ', "fenced": '\x60\x60\x60json\n{\n  "answer": '}
SOURCES = ["run_small_digits.py", "run_digit_shift.py", "run_prefix_dev.py"]


def pairs(meta, cases):
    for pair in meta["axes"]:
        side = pair["side"]
        d = "0" if side == "fit" else "1"
        keys = [pair["scene"] + "-" + loc + d + "-" + pair["target"] for loc in "01"]
        a, b = [str(cases[k]["expected"]) for k in keys]
        check(a[:-1] == b[:-1] and a[-1] != b[-1] and
              cases[keys[0]]["question"] == cases[keys[1]]["question"], "incompatible histories")
        yield keys, side, a[:-1], int(a[-1]), int(b[-1])


def signatures():
    return {name: sha256(PROJECT / name) for name in SOURCES}


def measure(model, processor, prompt, header, common):
    import torch

    text = header + common
    tokenizer = processor.tokenizer
    suffix = tokenizer.encode(text, add_special_tokens=False)
    for d in range(10):
        check(tokenizer.encode(text + str(d), add_special_tokens=False) == suffix + [15 + d],
              "digit boundary")
    ids = prompt["input_ids"]
    extended = torch.cat([ids, ids.new_tensor([suffix])], dim=1)
    sent = dict(prompt, input_ids=extended, attention_mask=torch.ones_like(extended))
    with torch.inference_mode():
        logits = model(**sent, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    return dict(top=int(logits.argmax().item()), digits=logits[15:25].tolist())


def main(snapshot, root):
    import torch
    from transformers import AutoProcessor
    from run_baseline import SYSTEM_PROMPT, WEIGHTS_SHA256, MODEL_REVISION
    from run_digit_shift import load_model
    from run_prefix_dev import prompt_inputs

    meta, _, cases, _, _, pf = frozen()
    check(snapshot.name == MODEL_REVISION, "wrong base")
    check_hash(snapshot / "model.safetensors", WEIGHTS_SHA256)
    for name, value in pf["processor_files_sha256"].items():
        check_hash(snapshot / name, value)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    dest = root / "digits"
    dest.mkdir(exist_ok=False)
    rows = []
    for arm in ("base", "e4"):
        ref = load_json(root / "run" / arm / "run-receipt.json")
        check(ref["manifest_sha256"] == meta["manifest_sha256"]["combined.jsonl"] and
              ref["generation"]["system_prompt"] == SYSTEM_PROMPT, "wrong setup")
        model = load_model(snapshot, root / "train" / arm / "adapter", ref)
        for keys, side, common, a, b in pairs(meta, cases):
            prompts = []
            for k in keys:
                case = cases[k]
                image = root / "data" / case["image_path"]
                check_hash(image, case["image_sha256"])
                prompts.append(prompt_inputs(processor, case["question"], image, SYSTEM_PROMPT).to("cuda:0"))
            check(torch.equal(prompts[0].input_ids, prompts[1].input_ids) and
                  not torch.equal(prompts[0].pixel_values, prompts[1].pixel_values), "pair input mismatch")
            for mode, header in HEADERS.items():
                both = [measure(model, processor, p, header, common) for p in prompts]
                rows.append(dict(arm=arm, side=side, case_ids=keys, mode=mode, prefix=common,
                                 choices=[a, b], scores=both))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(arm, len(rows), "pairs total", flush=True)
    path = dest / "pairs.jsonl"
    path.write_bytes(lines(rows))
    receipt = dict(protocol_sha256=sha256(PLAN), headers=HEADERS, scripts=signatures(),
                   weights=WEIGHTS_SHA256, e4=ref["adapter_sha256"], pairs_sha256=sha256(path))
    (dest / "receipt.json").write_bytes(encode(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    main(args.model_snapshot.resolve(), args.root)
