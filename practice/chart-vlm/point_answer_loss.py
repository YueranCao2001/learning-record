"""Post hoc teacher-forced loss breakdown on shared train images and the point dev panel."""

import argparse
import gc
import json
import math
from pathlib import Path

from compare_release import sha256
from run_development_v3 import check_hash
from run_point_training import ARMS, DAY, PLAN, frozen
from score_dev import read_cases
from score_point_training import PLAN_SHA256, check, json_lines, training, training_manifest


MODELS = ("base", *ARMS)


def panels():
    check_hash(PLAN, PLAN_SHA256)
    cfg, _, _ = frozen()
    shared = [r for r in training_manifest("palette", cfg) if r["variant"][1] == "0"]
    points = DAY / "v3-points/data"
    dev = [r for name in ("manifest", "probes") for r in read_cases(points / f"{name}.jsonl").values()]
    check(len(shared) == len(dev) == 96, "wrong panel sizes")
    return {"shared": shared, "points": dev}


def digit_span(tokenizer, response_ids, value):
    """Only the integer after the answer key. Exclude the opening token, unit and EOS."""
    prefix = tokenizer.encode('{"answer":', add_special_tokens=False)
    digits = tokenizer.encode(str(value), add_special_tokens=False)
    check(len(digits) == len(str(value)) and all(
        tokenizer.decode([token]) == character for token, character in zip(digits, str(value), strict=True)),
        "expected one digit per token")
    end = len(prefix) + len(digits)
    check(prefix and response_ids[:end] == prefix + digits and end < len(response_ids), "digit boundary")
    return len(prefix), end


def measure(model, processor, row, image):
    import torch
    from train_lora import make_batch

    inputs, count = make_batch(processor, row, image)
    labels = inputs.pop("labels")[0]
    pos = (labels != -100).nonzero(as_tuple=True)[0]
    check(len(pos) == count and int(pos[-1] - pos[0]) == count - 1, "non-contiguous target")
    target = labels[pos]
    lo, hi = digit_span(processor.tokenizer, target.tolist(), row["expected"])
    # Causal shift: token j is scored using the logits at position j-1.
    keep = len(labels) - int(pos[0]) + 1
    logits = model(**inputs.to("cuda:0"), use_cache=False, logits_to_keep=keep).logits[0, :count].float()
    nll = torch.nn.functional.cross_entropy(logits, target.to(logits.device), reduction="none").cpu().tolist()
    hits = int((logits[lo:hi].argmax(dim=-1).cpu() == target[lo:hi]).sum())
    return {"case_id": row["case_id"], "tokens": count, "digits": hi - lo, "digit_hits": hits,
            "opening": nll[0], "answer": math.fsum(nll[lo:hi]),
            "other": math.fsum(nll[1:lo] + nll[hi:])}


def execute(args, tables):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    check(args.data and args.points and args.model_snapshot, "supply input charts and snapshot")
    snapshot = args.model_snapshot.resolve()
    _, pf, reference = frozen()
    check(snapshot.name == reference["revision"], "wrong base revision")
    check_hash(snapshot / "model.safetensors", reference["weight_sha256"])
    for name, digest in pf["processor_files_sha256"].items():
        check_hash(snapshot / name, digest)
    evidence = training(args.root, False)
    folders = {"shared": args.data, "points": args.points}
    for split, rows in tables.items():
        for row in rows:
            check_hash(folders[split] / row["image_path"], row["image_sha256"])
    folder = args.root / "loss"
    folder.mkdir(exist_ok=False)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    for name in MODELS:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        if name in evidence:
            model = PeftModel.from_pretrained(model, args.root / "train" / name / "adapter",
                                              local_files_only=True).eval()
        with torch.inference_mode():
            for split, rows in tables.items():
                results = [measure(model, processor, r, folders[split] / r["image_path"]) for r in rows]
                (folder / f"{name}-{split}.jsonl").write_bytes(json_lines(results))
                print(name, split, len(results), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def aggregate(rows):
    count = sum(r["tokens"] for r in rows)
    digits = sum(r["digits"] for r in rows)
    opening, answer, other = [math.fsum(r[k] for r in rows) for k in ("opening", "answer", "other")]
    return {
        "cases": len(rows), "tokens": count, "digits": digits,
        "digit_hits": sum(r["digit_hits"] for r in rows),
        "mean_nll": (opening + answer + other) / count, "digit_nll": answer / digits,
        "opening_nll": opening / len(rows), "other_nll": other / (count - digits - len(rows)),
        "total_nll": opening + answer + other, "digit_sum": answer, "opening_sum": opening,
    }


def summarize(root, tables):
    audit = training(root, True)
    _, pf, ref = frozen()
    summary = {
        "scope": "Post hoc only. Teacher forcing with the training template, natural logs, per-token averages. "
                 "Opening + answer digits + all remaining supervised tokens including unit and EOS.",
        "script_sha256": sha256(Path(__file__)), "protocol_sha256": PLAN_SHA256,
        "weight_sha256": ref["weight_sha256"],
        "adapter_sha256": {name: audit[name]["adapter_sha256"] for name in ARMS},
        "inputs_sha256": {},
    }
    for split, cases in tables.items():
        summary[split] = {}
        lengths = {}
        for name in MODELS:
            path = root / "loss" / f"{name}-{split}.jsonl"
            summary["inputs_sha256"][path.name] = sha256(path)
            results = read_cases(path)
            check(list(results) == [r["case_id"] for r in cases], "wrong loss inputs")
            buckets = {"all": [], "difference": [], "read": []}
            for case in cases:
                key = case["case_id"]
                row = results[key]
                n = row["tokens"]
                check(type(n) is int and n > row["digits"] + 1 and n == lengths.setdefault(key, n),
                      "wrong response length")
                if split == "shared":
                    check(n == pf["supervised_tokens_by_case"][key], "training mask mismatch")
                check(row["digits"] == len(str(case["expected"])) and type(row["digit_hits"]) is int
                      and 0 <= row["digit_hits"] <= row["digits"], "wrong digit counts")
                check(all(math.isfinite(row[k]) and row[k] >= 0 for k in ("opening", "answer", "other")),
                      "invalid loss")
                buckets["all"].append(row)
                buckets[case["task"]].append(row)
            summary[split][name] = {key: aggregate(rows) for key, rows in buckets.items()}
    return (json.dumps(summary, indent=2) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for arg in ("data", "points", "model-snapshot"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    tables = panels()
    if not args.replay:
        execute(args, tables)
    summary = summarize(args.root, tables)
    path = args.root / "loss/summary.json"
    if args.replay:
        check(path.read_bytes() == summary, "loss aggregate mismatch")
        print("Verified loss accounting from the six archived tables.")
    else:
        path.write_bytes(summary)


if __name__ == "__main__":
    main()
