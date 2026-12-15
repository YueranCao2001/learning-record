"""Post-hoc free-generation check on the original dev errors. Never rank adapters here."""

import argparse
from copy import deepcopy
import gc
import json
import math
from pathlib import Path
import re

from run_prefix_dev import prompt_inputs
from score_numeric_context import (ARCHIVE, ARMS, DATA, PANELS, PROJECT, check, check_hash, load_json,
                                   panel, read_cases, sha256, training)
from score_prefix_dev import PLAN, PLAN_SHA256

MODELS = ("base", "compact", *ARMS)


def differing_digit(output, expected):
    match = re.search(r'"answer": "?([0-9]+)', output)
    check(match is not None, "missing numeric answer")
    answer, truth = match[1], str(expected)
    for i, (generated, target) in enumerate(zip(answer, truth)):
        if generated != target:
            return dict(prefix=output[:match.start(1) + i], chosen=int(generated), target=int(target),
                        answer=int(answer), expected=expected, position=i + 1)
    raise ValueError("no comparable differing digit")


def inputs(root, replay):
    audit = training(root, replay)
    _, primary, paired = panel(root, "dev", audit)
    failures = {}
    for line in paired.splitlines():
        row = json.loads(line)
        outputs = row["outputs"]
        if outputs["base"]["strict"] == "correct":
            continue
        check(all(r == outputs["base"] and r["strict"] == "wrong_numeric" for r in outputs.values()),
              "comparison requires the same numeric error in every run")
        failures[row["case_id"]] = row["expected"]
    check(len(failures) == 12, "changed error coverage")
    folders = dict(base=PANELS["dev"], compact=ARCHIVE / "dev/distractor",
                   **{a: root / "dev" / a for a in ARMS})
    for name, folder in folders.items():
        outputs = read_cases(folder / "predictions.jsonl")
        if name == "base":
            reference = {k: outputs[k] for k in failures}
        check(all(outputs[k]["output"] == reference[k]["output"] for k in failures), "different output")
    metadata = dict(script_sha256=sha256(Path(__file__)),
                    scope="Post-hoc diagnostic. First different digit in each existing base dev error.",
                    predictions={k: v["predictions_sha256"] for k, v in primary["runs"].items()},
                    adapters={k: v["adapter_sha256"] for k, v in audit.items()})
    return metadata, reference, failures


def replay_rows(metadata, reference, failures, records):
    check(metadata == records["metadata"], "trace input mismatch")
    rows = records["errors"]
    check(list(rows) == list(failures), "missing errors")
    for key, target in failures.items():
        row = rows[key]
        check(row["digit"] == differing_digit(reference[key]["output"], target), key)
        digit = row["digit"]
        check(list(row["scores"]) == list(MODELS), "model order")
        check(len(row["tokens"]) == reference[key]["generated_tokens"] and
              row["tokens"][row["index"]] == 15 + digit["chosen"], "wrong answer token")
        for scores in row["scores"].values():
            check(len(scores) == 10 and all(math.isfinite(s) for s in scores), "invalid digit logits")
            check(scores[digit["chosen"]] == max(scores), "greedy digit mismatch")
    return rows


def margins(rows):
    def gap(row, name):
        scores, digit = row["scores"][name], row["digit"]
        return scores[digit["chosen"]] - scores[digit["target"]]
    return {k: {m: gap(row, m) for m in MODELS} for k, row in rows.items()}


def run(args, metadata, reference, failures):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    info = load_json(PANELS["dev"] / "run-receipt.json")
    check_hash(PLAN, PLAN_SHA256)
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == info["revision"], "base revision")
    check_hash(snapshot / "model.safetensors", info["weight_sha256"])
    for file, digest in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / file, digest)
    cases = read_cases(DATA["dev"] / "manifest.jsonl") | read_cases(DATA["dev"] / "probes.jsonl")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    tokenizer = processor.tokenizer
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    check([decode([15 + i]) for i in range(10)] == list("0123456789"), "wrong digit vocabulary")
    rows = {}
    for name in MODELS:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        if name != "base":
            adapter = (args.reference / "train/distractor" if name == "compact"
                       else args.root / "train" / name) / "adapter"
            for file, digest in metadata["adapters"][name].items():
                check_hash(adapter / file, digest)
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
            stored = load_file(adapter / "adapter_model.safetensors")
            active = get_peft_model_state_dict(model, save_embedding_layers=False)
            check(len(active) == 224 and active.keys() == stored.keys() and
                  all(t.dtype == stored[k].dtype and torch.equal(t.cpu(), stored[k]) for k, t in active.items()),
                  "incorrect adapter loading")
            del stored, active
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = info["generation"]["max_new_tokens"]
        config.return_dict_in_generate = config.output_logits = True
        with torch.inference_mode():
            for key, expected in failures.items():
                case = cases[key]
                image = args.data / case["image_path"]
                check_hash(image, case["image_sha256"])
                prompt = prompt_inputs(processor, case["question"], image,
                                       info["generation"]["system_prompt"]).to("cuda:0")
                length = prompt.input_ids.shape[1]
                check(length == reference[key]["input_tokens"] and
                      prompt.image_grid_thw[0].tolist() == reference[key]["image_grid_thw"], key)
                out = model.generate(**prompt, generation_config=config, use_model_defaults=False)
                tokens = out.sequences[0, length:].tolist()
                check(decode(tokens) == reference[key]["output"] and tokens[-1] == tokenizer.eos_token_id, key)
                digit = differing_digit(decode(tokens), expected)
                index = next(i for i in range(len(tokens)) if decode(tokens[:i]) == digit["prefix"])
                logits = out.logits[index][0]
                check(int(logits.argmax()) == tokens[index] == digit["chosen"] + 15, key)
                row = rows.setdefault(key, dict(digit=digit, index=index, tokens=tokens, scores={}))
                check(tokens == row["tokens"] and index == row["index"], "token histories differ")
                row["scores"][name] = logits[15:25].float().tolist()
                del prompt, out, logits
        print("Reproduced", name, len(rows), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return dict(metadata=metadata, errors=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for arg in ("data", "model-snapshot", "reference"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = args.root / "digit-trace.json"
    pinned, base, errors = inputs(args.root, args.replay)
    if not args.replay:
        if not (args.data and args.reference and args.model_snapshot):
            parser.error("supply data, reference and model-snapshot for a new trace")
        records = run(args, pinned, base, errors)
        data = replay_rows(pinned, base, errors, records)
        records["chosen_minus_target"] = margins(data)
        with path.open("xb") as handle:
            handle.write((json.dumps(records, ensure_ascii=False, indent=1) + "\n").encode())
    records = load_json(path)
    data = replay_rows(pinned, base, errors, records)
    check(margins(data) == records["chosen_minus_target"], "digit gap mismatch")
    print("Audited first differing digit in", len(data), "development errors.")
