"""Trace actual generated token IDs for changed base texts with the same visible opening."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from run_prefix_dev import FREE, PREFIXES, check, check_hash, load_json, prompt_inputs, read_cases, sha256
from score_prefix_dev import PLAN, PLAN_SHA256, TOKEN_IDS, references, verify_run


def changed(root):
    check_hash(PLAN, PLAN_SHA256)
    cases, probes, weights = references()
    free = read_cases(FREE["base"] / "predictions.jsonl")
    forced = verify_run(root / "base/fenced", "base", "fenced", free, weights)
    prefix = PREFIXES["fenced"]
    samples = {k: case for k, case in (cases | probes).items()
               if free[k]["output"].startswith(prefix) and free[k]["output"] != forced[k]["output"]}
    return samples, free, forced


def compare_tokens(a, b, count):
    check(a != b and a and b, "expected unequal token streams")
    start = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return {"shared_token_count": start, "same_prefix_ids": start >= count,
            "free_token": a[start] if start < len(a) else None,
            "prefilled_token": b[start] if start < len(b) else None}


def run(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    samples, free, forced = changed(args.root)
    info = load_json(FREE["base"] / "run-receipt.json")
    snapshot = args.model_snapshot.resolve()
    check_hash(snapshot / "model.safetensors", info["weight_sha256"])
    for name, digest in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / name, digest)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    prefix = TOKEN_IDS["fenced"]
    rows = []
    for key, row in samples.items():
        path = args.data / row["image_path"]
        check_hash(path, row["image_sha256"])
        original = prompt_inputs(processor, row["question"], path, info["generation"]["system_prompt"]).to("cuda:0")
        streams = []
        for ids, source in (([], free), (prefix, forced)):
            inputs = dict(original)
            if ids:
                chunk = inputs["input_ids"].new_tensor([ids])
                inputs["input_ids"] = torch.cat((inputs["input_ids"], chunk), dim=1)
                inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(chunk)), dim=1)
            config = deepcopy(model.generation_config)
            config.do_sample = False
            config.temperature = config.top_p = config.top_k = None
            config.max_new_tokens = info["generation"]["max_new_tokens"] - len(ids)
            with torch.inference_mode():
                out = model.generate(**inputs, generation_config=config, use_model_defaults=False)
            new = out[0, inputs["input_ids"].shape[1]:].tolist()
            text = processor.tokenizer.decode(ids + new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            check(len(new) == source[key]["generated_tokens"] and text == source[key]["output"],
                  f"failed to reproduce prior response: {key}")
            streams.append(ids + new)
        a, b = streams
        diff = compare_tokens(a, b, len(prefix))
        token = lambda i: processor.tokenizer.decode([i], clean_up_tokenization_spaces=False) if i is not None else None
        rows.append(dict(case_id=key, free=a, prefilled=b, **diff,
                         free_piece=token(diff["free_token"]), prefilled_piece=token(diff["prefilled_token"])))
    return dict(scope="Only changed base outputs with the same visible fenced prefix. "
                      "Do not extrapolate to other samples or adapters.",
                protocol_sha256=PLAN_SHA256, script_sha256=sha256(Path(__file__)), prefix_ids=prefix, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model-snapshot", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = args.root / "trace.json"
    if not args.replay:
        if not args.data or not args.model_snapshot:
            parser.error("supply --data and --model-snapshot for GPU reproduction")
        result = run(args)
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    trace = load_json(path)
    check(trace["script_sha256"] == sha256(Path(__file__)) and trace["protocol_sha256"] == PLAN_SHA256,
          "trace identity mismatch")
    samples, free, forced = changed(args.root)
    rows = trace["rows"]
    check([r["case_id"] for r in rows] == list(samples), "trace coverage")
    prefix = TOKEN_IDS["fenced"]
    check(trace["prefix_ids"] == prefix, "wrong prefix")
    for row in rows:
        a, b, key = row["free"], row["prefilled"], row["case_id"]
        check(b[:len(prefix)] == prefix and len(a) == free[key]["generated_tokens"]
              and len(b) == len(prefix) + forced[key]["generated_tokens"], "trace length")
        check(all(row[k] == v for k, v in compare_tokens(a, b, len(prefix)).items()), "trace comparison")
    print(len(rows), "changed base texts,", sum(r["same_prefix_ids"] for r in rows), "same prefix token IDs")


if __name__ == "__main__":
    main()
