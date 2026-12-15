"""Offline, free-generation comparison of matched tick treatments on development charts only."""

import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import platform

from run_prefix_dev import (FREE, MODELS, PLAN, PROJECT, check, check_hash, generate, load_json, prepare,
                            prompt_inputs, read_cases, references, sha256)


PROTOCOL = PROJECT / "tick-protocol.json"
MODES = ("original", "grid", "ticks")
SHARED = ("output", "input_tokens", "image_grid_thw", "generated_tokens")


def validate_inputs(receipt):
    spec = load_json(PROTOCOL)
    for path, digest in spec["sources"].items():
        check_hash(PROJECT / path, digest)
    cases, probes, _ = references()
    images = load_json(receipt)
    check_hash(receipt, spec["images_sha256"])
    check([r["case_id"] for r in images["images"]] == list(cases), "wrong chart IDs")
    check(spec["modes"] == list(MODES) and spec["models"] == list(MODELS), "wrong treatments")
    paths = {}
    for row in images["images"]:
        case = cases[row["case_id"]]
        key = case["image_path"]
        check(row["sha256"]["original"] == case["image_sha256"], "original differs")
        paths[key] = row["sha256"]
    check(len(paths) == 32, "not 32 different images")
    return {k: (r["image_path"], paths[r["image_path"]]) for k, r in (cases | probes).items()}


def selected_ids(recheck):
    cases, probes, _ = references()
    if not recheck:
        return list(cases | probes)
    # One chart per scene, fixed before decoding. Reverse order to test fresh-load stability.
    assignment = load_json(PROTOCOL)["repeat_variants"]
    keys = [k for k, row in cases.items() if row["variant"] == assignment[row["scene_id"]]]
    check(len(keys) == 8 and len(assignment) == 8, "incomplete replay")
    subset = {k + suffix for k in keys for suffix in ("", "-high", "-low")}
    return [k for k in reversed(cases | probes) if k in subset]


def check_fixture_paths(fixtures, files):
    seen = set()
    for path, digests in files.values():
        if path not in seen:
            for mode in MODES:
                check_hash(fixtures / mode / path, digests[mode])
            seen.add(path)


def run(args):
    import PIL
    import peft
    import torch
    import torchvision
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    files = validate_inputs(args.fixtures / "images.json")
    check_fixture_paths(args.fixtures, files)
    charts, weights, prior = prepare(args)
    questions = {k: q for k, q, _ in charts}
    ids = selected_ids(args.recheck)
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == prior["software"] and peft.__version__ == load_json(PLAN)["peft"], "unexpected software")
    snapshot = args.model_snapshot.resolve()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    system = prior["generation"]["system_prompt"]
    check(prior["model_config"] == dict(dtype="bfloat16", attention="sdpa", batch_size=1)
          and prior["generation"] == dict(system_prompt=system, do_sample=False, use_model_defaults=False,
                                         max_new_tokens=64), "different decoding setup")
    print("Verified model, charts, generation settings and software.", flush=True)
    if args.check_only:
        return
    args.root.mkdir(parents=True, exist_ok=False)
    for name in MODELS:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        count = 0
        if name in weights:
            adapter = args.reference / "train" / name / "adapter"
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
            expected = load_file(adapter / "adapter_model.safetensors")
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            check(expected.keys() == actual.keys() and len(expected) == 224, "wrong adapter")
            for k, v in actual.items():
                check(v.dtype == expected[k].dtype and torch.equal(v.cpu(), expected[k]), k)
                count += 1
            del actual, expected, v
        old = read_cases(FREE[name] / "predictions.jsonl")
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = prior["generation"]["max_new_tokens"]
        for mode in (reversed(MODES) if args.recheck else MODES):
            folder = args.root / name / mode
            folder.mkdir(parents=True)
            path = folder / "predictions.jsonl"
            with torch.inference_mode(), path.open("x", encoding="utf-8", newline="\n") as stream:
                for i, key in enumerate(ids, 1):
                    image = args.fixtures / mode / files[key][0]
                    inputs = prompt_inputs(processor, questions[key], image, system).to("cuda:0")
                    # No prefix or assistant text is supplied in any arm.
                    row = generate(model, inputs, config, processor.tokenizer, [], key)
                    check(all(row[f] == old[key][f] for f in ("input_tokens", "image_grid_thw")), key)
                    if mode == "original":
                        check(all(row[f] == old[key][f] for f in SHARED), "baseline drift: " + key)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if i % 32 == 0 or i == len(ids):
                        print(name, mode, i, flush=True)
            receipt = dict(model=name, mode=mode, recheck=args.recheck, cases=len(ids),
                           model_id=prior["model_id"], revision=prior["revision"], software=software,
                           peft=peft.__version__, generation=prior["generation"], model_config=prior["model_config"],
                           weight_sha256=prior["weight_sha256"], adapter_sha256=weights.get(name),
                           exact_loaded_tensors=count, protocol_sha256=sha256(PROTOCOL),
                           runner_sha256=sha256(Path(__file__)), predictions_sha256=sha256(path))
            (folder / "run-receipt.json").write_bytes((json.dumps(receipt, ensure_ascii=False, indent=2)
                                                       + "\n").encode())
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "data", "fixtures", "reference", "model-snapshot"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--recheck", action="store_true")
    run(parser.parse_args())
