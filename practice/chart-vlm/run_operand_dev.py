"""Test whether supplying named operands changes direct chart differences, with no answer prefix."""

import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import platform

from operand_inputs import MODES, MODELS, NEW_MODES, PROTOCOL, requested, verify_protocol
from run_prefix_dev import PLAN, check, generate, load_json, prepare, prompt_inputs, sha256


def request_hash(questions):
    return hashlib.sha256(json.dumps(list(questions.items()), ensure_ascii=False).encode()).hexdigest()


def run(args):
    import PIL
    import peft
    import torch
    import torchvision
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cases, expected_weights, baseline, prompts = verify_protocol(args.manifest)
    charts, weights, prior = prepare(args)
    images = {k: image for k, _, image in charts if k in cases}
    check(list(images) == list(cases) and expected_weights == weights, "wrong panel")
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
        old = baseline[name]
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = prior["generation"]["max_new_tokens"]
        for mode in (reversed(MODES) if args.recheck else NEW_MODES):
            asks = requested(prompts, name, mode, args.recheck)
            folder = args.root / name / mode
            folder.mkdir(parents=True)
            path = folder / "predictions.jsonl"
            with torch.inference_mode(), path.open("x", encoding="utf-8", newline="\n") as stream:
                for key, question in asks.items():
                    inputs = prompt_inputs(processor, question, images[key], system).to("cuda:0")
                    row = generate(model, inputs, config, processor.tokenizer, [], key)
                    check(row["image_grid_thw"] == old[key]["image_grid_thw"], "different image grid")
                    if mode == "original":
                        check(row == old[key], "drift from original run: " + key)
                    else:
                        check(row["input_tokens"] > old[key]["input_tokens"], "missing operand prompt")
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
            print(name, mode, len(asks), flush=True)
            receipt = dict(model=name, mode=mode, recheck=args.recheck, cases=len(asks),
                           questions_sha256=request_hash(asks),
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
    for flag in ("root", "data", "manifest", "reference", "model-snapshot"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--recheck", action="store_true")
    run(parser.parse_args())
