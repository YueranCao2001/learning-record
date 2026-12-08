import argparse
import hashlib
import json
import platform
import time
from copy import deepcopy
from pathlib import Path

import PIL
import torch
import torchvision
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
WEIGHTS_SHA256 = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
MAX_NEW_TOKENS = 64
SYSTEM_PROMPT = (
    "根据图表回答问题。只输出一个 JSON 对象，包含 answer 和 unit 两个键。"
    "数值答案用整数，类别答案用图上的原文字符串。"
    "数值的单位使用图中的中文单位；类别答案的 unit 为 null。"
    "不要添加 Markdown 围栏或解释。"
)


def read_cases(manifest: Path):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    ids = [row["case_id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("manifest must have at least one case and unique case IDs")
    root = manifest.parent.resolve()
    for row in rows:
        image_path = (root / row["image_path"]).resolve()
        if not image_path.is_relative_to(root) or image_path.suffix.lower() != ".png":
            raise ValueError(f"image is not a PNG inside the fixture directory: {row['case_id']}")
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["image_sha256"]:
            raise ValueError(f"image hash mismatch: {row['case_id']}")
        yield row, image_path


def main():
    parser = argparse.ArgumentParser(description="Run the pinned Chart VLM baseline offline.")
    parser.add_argument("--model-snapshot", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="Locally saved LoRA adapter for the same pinned base.")
    args = parser.parse_args()
    snapshot = args.model_snapshot.resolve()
    if not snapshot.is_dir() or snapshot.name != MODEL_REVISION:
        parser.error(f"--model-snapshot must point to the local directory named {MODEL_REVISION}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("the baseline configuration requires CUDA with BF16 support")
    with (snapshot / "model.safetensors").open("rb") as weights:
        weight_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
    if weight_sha256 != WEIGHTS_SHA256:
        parser.error("the cached weights do not match the pinned Qwen snapshot")

    cases = list(read_cases(args.manifest))
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"},
    ).eval()
    adapter_digests = None
    if args.adapter is not None:
        from peft import PeftModel

        config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        if (config.get("base_model_name_or_path"), config.get("revision")) != (MODEL_ID, MODEL_REVISION):
            parser.error("the adapter declares a different base model or revision")
        adapter_digests = {
            name: hashlib.sha256((args.adapter / name).read_bytes()).hexdigest()
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_start
    generation = deepcopy(model.generation_config)
    generation.do_sample = False
    generation.temperature = None
    generation.top_p = None
    generation.top_k = None
    generation.max_new_tokens = MAX_NEW_TOKENS

    predictions_path = args.output / "predictions.jsonl"
    with predictions_path.open("x", encoding="utf-8", newline="\n") as output, torch.inference_mode():
        for case, image_path in cases:
            message = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "image"}, {"type": "text", "text": case["question"]},
                ]},
            ]
            prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            with Image.open(image_path) as image:
                inputs = processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
            image_grid = inputs["image_grid_thw"][0].tolist()
            inputs = inputs.to("cuda:0")
            context_size = inputs.input_ids.shape[1]
            torch.cuda.synchronize()
            started = time.perf_counter()
            tokens = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            generated = tokens[0, context_size:]
            text = processor.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            row = {
                "case_id": case["case_id"],
                "output": text,
                "input_tokens": context_size,
                "generated_tokens": len(generated),
                "image_grid_thw": image_grid,
                "generation_seconds": round(elapsed, 4),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(case["case_id"], f"{context_size} input / {len(generated)} generated", f"{elapsed:.2f}s", flush=True)
            del inputs, tokens, generated

    props = torch.cuda.get_device_properties(0)
    receipt = {
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "weight_sha256": weight_sha256,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "software": {
            "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "transformers": transformers.__version__, "pillow": PIL.__version__, "torch_cuda": torch.version.cuda,
        },
        "model_config": {"dtype": "bfloat16", "attention": "sdpa", "batch_size": 1},
        "generation": {
            "do_sample": False, "use_model_defaults": False,
            "max_new_tokens": MAX_NEW_TOKENS, "system_prompt": SYSTEM_PROMPT,
        },
        "cases": len(cases), "model_load_seconds": round(model_load_seconds, 4),
        "gpu": props.name, "gpu_total_bytes": props.total_memory,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "memory_interval": "after CPU processor initialization, from before CUDA model load through final generation",
    }
    if adapter_digests is not None:
        receipt["adapter_sha256"] = adapter_digests
    (args.output / "run-receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
