"""Generate development-only numeric continuations after a fixed, answer-free prefix."""

import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import platform

from compare_release import load_json, sha256
from run_development_v3 import check_hash, checked_json
from score_dev import read_cases
from score_difference_v2 import check_probes, verify_inputs
from select_difference_v3 import check


PROJECT = Path(__file__).resolve().parent
DAY = PROJECT / "results/2026-12-14"
POINTS = DAY / "v3-points"
TRAIN = DAY / "v3-point-train"
PLAN = PROJECT / "prefix-protocol.json"
REFERENCE = "8330554633b76ad3b57b35d610105c57413204605bea7cd871737e2c78f59379"
MODELS = ("base", "palette", "distractor")
MULTILINE = '{\n  "answer": '
PREFIXES = {"compact": '{"answer":', "multiline": MULTILINE, "fenced": "```json\n" + MULTILINE}
FREE = {"base": POINTS / "base", **{m: TRAIN / "points" / m for m in MODELS[1:]}}


def references():
    plan = load_json(PLAN)
    check(plan["prefixes"] == PREFIXES and tuple(plan["models"]) == MODELS, "unregistered treatment")
    for filename, digest in plan["sources_sha256"].items():
        check_hash(PROJECT / filename, digest)
    ref = checked_json(TRAIN / "scores/selection.json", REFERENCE)
    manifest, extra = (POINTS / "data" / filename for filename in ("manifest.jsonl", "probes.jsonl"))
    check(hashlib.sha256(manifest.read_bytes() + extra.read_bytes()).hexdigest()
          == plan["combined_sha256"], "unexpected data")
    cases, probes = read_cases(manifest), read_cases(extra)
    check(len(cases) == 32 and len(probes) == 64 and all(
        row["split"] == "dev" and row["answer_type"] == "integer" for row in (cases | probes).values()),
        "only the numeric development panel is supported")
    check_probes(cases, probes)
    weights = {}
    for model, folder in FREE.items():
        previous = ref["points"]["runs"][model]
        check_hash(folder / "predictions.jsonl", previous["predictions_sha256"])
        check_hash(folder / "run-receipt.json", previous["run_receipt_sha256"])
        if model == "base":
            continue
        args = SimpleNamespace(base=FREE["base"], candidate=folder, manifest=manifest,
                               protocol=PROJECT / "release-protocol-v1.json")
        run = verify_inputs(args, extra, len(cases) + len(probes))
        weights[model] = ref["training"][model]["adapter_sha256"]
        check(run["adapter_sha256"] == weights[model], "unexpected free-generation weights")
    return cases, probes, weights


def prepare(args):
    from run_baseline import read_cases as with_images

    cases, probes, weights = references()
    plan = load_json(PLAN)
    check(not args.root.exists(), "use a new output directory")
    check_hash(args.data / "combined.jsonl", plan["combined_sha256"])
    charts = list(with_images(args.data / "combined.jsonl"))
    check([r["case_id"] for r, _ in charts] == list(cases | probes), "case order mismatch")
    prior = load_json(FREE["base"] / "run-receipt.json")
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == prior["revision"], "unexpected base revision")
    check_hash(snapshot / "model.safetensors", prior["weight_sha256"])
    for filename, digest in plan["processor_files_sha256"].items():
        check_hash(snapshot / filename, digest)
    for name, files in weights.items():
        for filename, digest in files.items():
            check_hash(args.reference / "train" / name / "adapter" / filename, digest)
    # No labels or reference values are forwarded to generation.
    return [(r["case_id"], r["question"], image) for r, image in charts], weights, prior


def prompt_inputs(processor, question, image, system):
    from PIL import Image

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(image) as rgb:
        return processor(text=[prompt], images=[rgb.convert("RGB")], return_tensors="pt")


def generate(model, inputs, generation, tokenizer, prefix_ids, k):
    import torch

    tokens = inputs["input_ids"]
    prefix = tokens.new_tensor([prefix_ids])
    extended = dict(inputs)
    extended["input_ids"] = torch.cat((tokens, prefix), dim=1)
    extended["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(prefix)), dim=1)
    config = deepcopy(generation)
    config.max_new_tokens -= len(prefix_ids)
    check(config.max_new_tokens > 0, "no continuation budget")
    sequence = model.generate(**extended, generation_config=config, use_model_defaults=False)
    continuation = sequence[0, extended["input_ids"].shape[1]:].tolist()
    check(0 < len(continuation) <= config.max_new_tokens, "unexpected continuation length")
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    suffix = decode(continuation)
    check(decode(prefix_ids + continuation) == decode(prefix_ids) + suffix, "prefix decode mismatch")
    return dict(case_id=k, output=decode(prefix_ids) + suffix, generated_tokens=len(continuation),
                first_token=decode(continuation[:1]), ends_with_eos=continuation[-1] == tokenizer.eos_token_id,
                input_tokens=extended["input_ids"].shape[1],
                image_grid_thw=inputs["image_grid_thw"][0].tolist())

def main():
    import PIL
    import peft
    import torch
    import torchvision
    import transformers
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "reference", "root", "model-snapshot"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    charts, weights, prior = prepare(args)
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == prior["software"] and peft.__version__ == load_json(PLAN)["peft"],
          "unexpected inference environment")
    dev = args.model_snapshot.resolve()
    processor = AutoProcessor.from_pretrained(dev, local_files_only=True)
    tokenizer = processor.tokenizer
    prefixes = {k: tokenizer.encode(t, add_special_tokens=False) for k, t in PREFIXES.items()}
    system = prior["generation"]["system_prompt"]
    for mode, tokens in prefixes.items():
        check(tokenizer.decode(tokens, clean_up_tokenization_spaces=False) == PREFIXES[mode],
              "unexpected prefix encoding")
        print(mode, tokens, flush=True)
    first = prompt_inputs(processor, charts[0][1], charts[0][2], system)
    check(set(first) == {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"},
          "unexpected processor fields")
    if args.check_only:
        return

    args.root.mkdir(parents=True, exist_ok=False)
    for name in MODELS:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            dev, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        verified = 0
        if name != "base":
            directory = args.reference / "train" / name / "adapter"
            model = PeftModel.from_pretrained(model, directory, local_files_only=True).eval()
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            expected = load_file(directory / "adapter_model.safetensors")
            check(actual.keys() == expected.keys() and len(expected) == 224, "unexpected adapter keys")
            for key, value in actual.items():
                check(value.dtype == expected[key].dtype and torch.equal(value.cpu(), expected[key]),
                      f"loaded tensor differs: {key}")
                verified += 1
            del actual, expected, value
        generation = deepcopy(model.generation_config)
        generation.do_sample = False
        generation.temperature = generation.top_p = generation.top_k = None
        generation.max_new_tokens = prior["generation"]["max_new_tokens"]
        free = read_cases(FREE[name] / "predictions.jsonl")
        for mode, ids in prefixes.items():
            folder = args.root / name / mode
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / "predictions.jsonl"
            print("Generating", name, mode, flush=True)
            with torch.inference_mode(), path.open("x", encoding="utf-8", newline="\n") as stream:
                for i, (k, question, image) in enumerate(charts, 1):
                    inputs = prompt_inputs(processor, question, image, system).to("cuda:0")
                    check(inputs.input_ids.shape[1] == free[k]["input_tokens"]
                          and inputs.image_grid_thw[0].tolist() == free[k]["image_grid_thw"], k)
                    row = generate(model, inputs, generation, tokenizer, ids, k)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if i % 32 == 0:
                        print(name, mode, i, flush=True)
            receipt = {k: prior[k] for k in ("model_id", "revision", "weight_sha256", "manifest_sha256",
                                               "model_config", "cases", "generation")}
            receipt.update(model=name, mode=mode, prefix=PREFIXES[mode], prefix_ids=ids,
                           max_continuation_tokens=generation.max_new_tokens - len(ids),
                           exact_loaded_tensors=verified, software=software, peft=peft.__version__,
                           adapter_sha256=weights.get(name), protocol_sha256=sha256(PLAN),
                           runner_sha256=sha256(Path(__file__)), predictions_sha256=sha256(path))
            (folder / "run-receipt.json").write_bytes((json.dumps(receipt, indent=2, ensure_ascii=False)
                                                       + "\n").encode("utf-8"))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
