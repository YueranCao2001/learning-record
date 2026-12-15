"""Compare matched blank and axes images, holding the supplied operand texts fixed."""

import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import platform

from check_operand_text import analyze, pairs
from operand_inputs import MODELS, verify_protocol
from run_operand_dev import request_hash
from run_prefix_dev import (PROJECT, PLAN, check, check_hash, generate, load_json, prepare, prompt_inputs,
                            read_cases, sha256)


PREVIOUS = PROJECT / "results/2026-12-15/operands"
PROTOCOL = PROJECT / "context-protocol.json"
TREATMENTS = ("blank", "axes")


def frozen(manifest):
    plan = load_json(PROTOCOL)
    check_hash(manifest, plan["fixtures_sha256"])
    for file, digest in plan["files"].items():
        check_hash(PROJECT / file, digest)
    cases, weights, _, prompts = verify_protocol(PREVIOUS / "prompts.jsonl")
    texts = analyze(PREVIOUS / "text", PREVIOUS / "prompts.jsonl")
    check(texts == (PREVIOUS / "text/summary.json").read_bytes(), "previous text controls changed")
    groups = pairs(cases, prompts)
    metadata = load_json(manifest)
    check(set(metadata["scenes"]) == {c["scene_id"] for c in cases.values()}, "wrong chart families")
    return cases, groups, weights, metadata


def subjects(groups, repeat):
    keys = list(groups)
    if repeat:
        sample = load_json(PROTOCOL)["repeat"]
        check(len(sample) == len(set(sample)) == 4 and set(sample) <= set(keys), "bad repeat sample")
        keys = [k for k in reversed(keys) if k in sample]
    return {k: groups[k][1] for k in keys}


def context_matches(row, prior):
    return all(row[k] == prior[k] for k in ("input_tokens", "image_grid_thw"))


def run(args):
    import PIL
    import peft
    import torch
    import torchvision
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    index = args.fixtures / "images.json"
    cases, groups, known_weights, meta = frozen(index)
    questions = subjects(groups, args.recheck)
    for scene_id, record in meta["scenes"].items():
        for mode in TREATMENTS:
            check_hash(args.fixtures / mode / f"{scene_id}.png", record[mode])
    _, weights, prior = prepare(args)
    check(weights == known_weights, "different adapters")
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
        old = read_cases(PREVIOUS / "run" / name / "given/predictions.jsonl")
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = prior["generation"]["max_new_tokens"]
        for mode in (reversed(TREATMENTS) if args.recheck else TREATMENTS):
            folder = args.root / name / mode
            folder.mkdir(parents=True)
            path = folder / "predictions.jsonl"
            with torch.inference_mode(), path.open("x", encoding="utf-8", newline="\n") as stream:
                for key, question in questions.items():
                    scene = cases[key]["scene_id"]
                    image = args.fixtures / mode / f"{scene}.png"
                    inputs = prompt_inputs(processor, question, image, system).to("cuda:0")
                    row = generate(model, inputs, config, processor.tokenizer, [], key)
                    check(all(context_matches(row, old[k]) for k in groups[key][0]), "changed context size")
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
            print(name, mode, len(questions), flush=True)
            receipt = dict(model=name, mode=mode, recheck=args.recheck, cases=len(questions),
                           questions_sha256=request_hash(questions),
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
