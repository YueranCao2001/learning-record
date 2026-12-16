"""Run the two v9 text-only controls with the pinned visual baseline's decoding settings."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import time

import check_operand_text
from compare_release import load_json, sha256
from score_dev import read_cases
from select_difference_v3 import check


def read_prompts(path):
    cases = read_cases(path)
    check(len(cases) == 48, "expected 48 v9 text cases")
    pairs = {}
    prompts = {}
    for key, row in cases.items():
        check(set(row) == {"case_id", "series_id", "condition", "question", "expected", "unit"},
              f"unexpected text manifest fields: {key}")
        series, condition, question = row["series_id"], row["condition"], row["question"]
        check(isinstance(series, str) and series and condition in ("given_text", "arithmetic"),
              f"unexpected series or condition: {key}")
        check(isinstance(question, str) and question.strip() and "<|" not in question,
              f"empty or special-token prompt: {key}")
        check(type(row["expected"]) is int and isinstance(row["unit"], str) and row["unit"],
              f"invalid reference: {key}")
        pair = pairs.setdefault(series, {})
        check(condition not in pair, f"duplicate condition: {key}")
        pair[condition] = (row["expected"], row["unit"])
        prompts[key] = question
    check(len(pairs) == 24 and all(p.get("given_text") == p.get("arithmetic") for p in pairs.values()),
          "expected 24 matched text and arithmetic controls")
    return prompts


def verify_tensors(actual, expected, equal):
    check(actual.keys() == expected.keys() and len(expected) == 224, "unexpected v9 adapter tensors")
    for key, tensor in actual.items():
        check(tensor.dtype == expected[key].dtype and equal(tensor.cpu(), expected[key]),
              f"loaded adapter differs from disk: {key}")
    return len(actual)


def write_predictions(path, model, processor, config, prompts, system):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        for key, question in prompts.items():
            row = check_operand_text.text_response(model, processor, config, key, question, system)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(key, row["input_tokens"], "input /", row["generated_tokens"], "generated", flush=True)


def run(args):
    prompts = read_prompts(args.manifest)
    digest = sha256(args.manifest)
    check(not args.output.exists(), "use a new output directory")
    import run_baseline as base
    import torch

    snapshot = args.model_snapshot.resolve()
    check(snapshot.is_dir() and snapshot.name == base.MODEL_REVISION, "wrong base snapshot directory")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA with BF16 support required")
    with (snapshot / "model.safetensors").open("rb") as weights:
        weight_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    check(weight_hash == base.WEIGHTS_SHA256, "unexpected base weights")
    adapter, tensor_count = {}, 0
    if args.adapter is not None:
        import peft
        from safetensors.torch import load_file

        meta = load_json(args.adapter / "adapter_config.json")
        check((meta.get("base_model_name_or_path"), meta.get("revision")) == (base.MODEL_ID, base.MODEL_REVISION),
              "wrong adapter base model or revision")
        adapter["adapter_sha256"] = {f: sha256(args.adapter / f)
                                     for f in ("adapter_config.json", "adapter_model.safetensors")}
        adapter["peft_version"] = peft.__version__

    processor = base.AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = base.Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"},
    ).eval()
    if args.adapter is not None:
        model = peft.PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
        tensor_count = verify_tensors(
            peft.get_peft_model_state_dict(model, save_embedding_layers=False),
            load_file(args.adapter / "adapter_model.safetensors"), torch.equal,
        )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.temperature = config.top_p = config.top_k = None
    config.max_new_tokens = base.MAX_NEW_TOKENS
    predictions = args.output / "predictions.jsonl"
    with torch.inference_mode():
        write_predictions(predictions, model, processor, config, prompts, base.SYSTEM_PROMPT)

    props = torch.cuda.get_device_properties(0)
    check(sha256(args.manifest) == digest, "manifest changed during run")
    receipt = {
        "model_id": base.MODEL_ID, "revision": base.MODEL_REVISION, "weight_sha256": weight_hash,
        "manifest_sha256": digest, "runner_sha256": sha256(Path(__file__)),
        "baseline_sha256": sha256(Path(base.__file__)),
        "text_helper_sha256": sha256(Path(check_operand_text.__file__)),
        "predictions_sha256": sha256(predictions), "image_inputs": 0,
        "exact_loaded_tensors": tensor_count, **adapter,
        "software": {
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": base.torchvision.__version__, "transformers": base.transformers.__version__,
            "pillow": base.PIL.__version__, "torch_cuda": torch.version.cuda,
        },
        "model_config": {"dtype": "bfloat16", "attention": "sdpa", "batch_size": 1},
        "generation": {
            "do_sample": False, "use_model_defaults": False,
            "max_new_tokens": base.MAX_NEW_TOKENS, "system_prompt": base.SYSTEM_PROMPT,
        },
        "cases": len(prompts), "model_load_seconds": round(load_seconds, 4),
        "gpu": props.name, "gpu_total_bytes": props.total_memory,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "memory_interval": "after CPU processor initialization, from before CUDA model load through final generation",
    }
    (args.output / "run-receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    run(parser.parse_args())
