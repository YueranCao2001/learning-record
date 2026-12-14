"""Post hoc direct-answer check for the compact-with-space condition on the same panel."""

import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import platform

from cross_prefix_spacing import ADDITIONAL, TOKENS, panel, read_panel
from prefix_metrics import changes, evaluate
from run_prefix_dev import (FREE, MODELS, PLAN, check, check_hash, generate, load_json, prepare,
                            prompt_inputs, read_cases, references, sha256)
from score_prefix_dev import PLAN_SHA256, compress


MODE = "compact_space"


def run(args):
    import peft
    from peft import PeftModel, get_peft_model_state_dict
    import PIL
    from safetensors.torch import load_file
    import torch
    import torchvision
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dest = args.root / "complete"
    rows, weights, original = prepare(argparse.Namespace(**(vars(args) | {"root": dest})))
    subset, _ = panel()
    snapshot = args.model_snapshot.resolve()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    ids = TOKENS[MODE]
    check(processor.tokenizer.encode(ADDITIONAL[MODE], add_special_tokens=False) == ids, "wrong prefix")
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == original["software"] and peft.__version__ == load_json(PLAN)["peft"], "wrong environment")
    dest.mkdir()
    for name in MODELS:
        free = read_cases(FREE[name] / "predictions.jsonl")
        reuse = read_panel(args.root, name, MODE, free, weights, subset)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        verified = 0
        if name in weights:
            directory = args.reference / "train" / name / "adapter"
            model = PeftModel.from_pretrained(model, directory, local_files_only=True).eval()
            expected = load_file(directory / "adapter_model.safetensors")
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            check(actual.keys() == expected.keys() and len(actual) == 224, "unexpected adapter")
            for k, value in actual.items():
                check(value.dtype == expected[k].dtype and torch.equal(value.cpu(), expected[k]), k)
                verified += 1
            del actual, expected, value
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = original["generation"]["max_new_tokens"]
        folder = dest / name
        folder.mkdir()
        path = folder / "predictions.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
            for key, question, image in rows:
                if key in reuse:
                    record = reuse[key]
                else:
                    inputs = prompt_inputs(processor, question, image, original["generation"]["system_prompt"])
                    record = generate(model, inputs.to("cuda:0"), config, processor.tokenizer, ids, key)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
        receipt = dict(model=name, new=64, reused=32, prefix_ids=ids, software=software,
                       exact_loaded_tensors=verified, adapter_sha256=weights.get(name),
                       weight_sha256=original["weight_sha256"], generation=original["generation"],
                       runner_sha256=sha256(Path(__file__)), predictions_sha256=sha256(path))
        (folder / "run-receipt.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
        print(name, "64 new, 32 reused", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def summary(root):
    check_hash(PLAN, PLAN_SHA256)
    cases, probes, weights = references()
    subset, _ = panel()
    result = {"scope": "Post hoc extension after inspecting the unlabelled reads. No change to selection.",
              "protocol_sha256": PLAN_SHA256, "models": {}}
    for name in MODELS:
        free = read_cases(FREE[name] / "predictions.jsonl")
        previous = load_json(FREE[name] / "run-receipt.json")
        reused = read_panel(root, name, MODE, free, weights, subset)
        folder = root / "complete" / name
        receipt = load_json(folder / "run-receipt.json")
        expected = dict(model=name, new=64, reused=32, prefix_ids=TOKENS[MODE], software=previous["software"],
                        exact_loaded_tensors=0 if name == "base" else 224, adapter_sha256=weights.get(name),
                        weight_sha256=previous["weight_sha256"], generation=previous["generation"],
                        runner_sha256=sha256(Path(__file__)), predictions_sha256=sha256(folder / "predictions.jsonl"))
        check(receipt == expected, "wrong continuation receipt")
        rows = read_cases(folder / "predictions.jsonl")
        check(all(rows[k] == row for k, row in reused.items()), "previous probe changed")
        for k, row in rows.items():
            check(row["output"].startswith(ADDITIONAL[MODE] + row["first_token"])
                  and row["image_grid_thw"] == free[k]["image_grid_thw"]
                  and row["input_tokens"] == free[k]["input_tokens"] + len(TOKENS[MODE])
                  and 0 < row["generated_tokens"] <= previous["generation"]["max_new_tokens"] - len(TOKENS[MODE]), k)
        after, metrics = evaluate(folder, cases, probes)
        compress(metrics)
        contrasts = {}
        for ref in ("free", "compact", "multiline"):
            source = FREE[name] if ref == "free" else root / name / ref
            before, _ = evaluate(source, cases, probes)
            contrasts[ref] = changes(before, after, cases, probes)
        result["models"][name] = dict(report=metrics, vs=contrasts, no_eos=[k for k,r in rows.items()
                                                                        if not r["ends_with_eos"]])
    return (json.dumps(result, indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for arg in ("reference", "data", "model-snapshot"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        if not args.reference or not args.data or not args.model_snapshot:
            parser.error("provide weights, charts and snapshot")
        run(args)
    content = summary(args.root)
    path = args.root / "complete/summary.json"
    if args.replay:
        check(path.read_bytes() == content, "extension replay mismatch")
    else:
        path.write_bytes(content)
    print("Verified direct and labelled completions alongside the original subset.")
