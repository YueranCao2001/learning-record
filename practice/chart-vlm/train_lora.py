import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import peft
import torch
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from run_baseline import MODEL_ID, MODEL_REVISION, SYSTEM_PROMPT, WEIGHTS_SHA256, read_cases


TARGET_MODULES = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"


def make_batch(processor, case, image_path):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": case["question"]},
        ]},
    ]
    answer = json.dumps({"answer": case["expected"], "unit": case["unit"]},
                        ensure_ascii=False, separators=(",", ":"))
    response = {"role": "assistant", "content": [{"type": "text", "text": answer}]}
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = processor.apply_chat_template([*messages, response], tokenize=False, add_generation_prompt=False)
    eos = processor.tokenizer.eos_token
    if not eos or full != f"{prefix}{answer}{eos}\n":
        raise ValueError(f"unexpected assistant template boundary for {case['case_id']}")

    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        inputs = processor(text=[full], images=[rgb], return_tensors="pt")
        prefix_ids = processor(text=[prefix], images=[rgb], return_tensors="pt")["input_ids"][0]
    ids = inputs["input_ids"][0]
    split = prefix_ids.numel()
    if not torch.equal(ids[:split], prefix_ids):
        raise ValueError(f"assistant prefix token mismatch for {case['case_id']}")
    eos_offsets = (ids[split:] == processor.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
    if eos_offsets.numel() != 1:
        raise ValueError(f"expected one assistant EOS for {case['case_id']}")
    stop = split + eos_offsets.item() + 1
    decoded = processor.tokenizer.decode(ids[split:stop-1], clean_up_tokenization_spaces=False)
    if split + 1 >= stop or decoded != answer:
        raise ValueError(f"assistant answer token mismatch for {case['case_id']}")
    labels = torch.full_like(inputs["input_ids"], -100)
    labels[:, split:stop] = inputs["input_ids"][:, split:stop]
    inputs["labels"] = labels
    return inputs, stop - split


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parameter_digest(parameters):
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Train a language-attention LoRA over frozen Qwen3-VL.")
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=608)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    if args.steps < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("steps and learning rate must be positive")
    if args.output.exists():
        parser.error("output directory already exists")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("training requires a CUDA device with BF16 support")
    snapshot = args.model_snapshot.resolve()
    if snapshot.name != MODEL_REVISION or sha256(snapshot / "model.safetensors") != WEIGHTS_SHA256:
        parser.error("the local weights do not match the pinned Qwen snapshot")

    cases = list(read_cases(args.manifest))
    if any(case.get("split") != "train" for case, _ in cases):
        parser.error("every training manifest row must carry split=train")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"},
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, target_modules=TARGET_MODULES,
        r=8, lora_alpha=16, lora_dropout=0, bias="none",
    ))
    adapter_config = model.peft_config["default"]
    adapter_config.base_model_name_or_path = MODEL_ID
    adapter_config.revision = MODEL_REVISION
    model.train()
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".language_model.layers." not in name or ".lora_" not in name
                            for name, _ in trainable):
        raise RuntimeError("expected trainable adapters on text attention only")
    original_digest = parameter_digest(trainable)
    parameters = [parameter for _, parameter in trainable]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)

    rows = []
    while len(rows) < args.steps:
        order = list(cases)
        rng.shuffle(order)
        for case, image_path in order[:args.steps - len(rows)]:
            inputs, supervised = make_batch(processor, case, image_path)
            inputs = inputs.to("cuda:0")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, use_cache=False).loss
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite loss for {case['case_id']}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            row = {"step": len(rows) + 1, "case_id": case["case_id"], "loss": value,
                   "gradient_norm_before_clip": grad_norm, "supervised_tokens": supervised}
            rows.append(row)
            if row["step"] == 1 or row["step"] % 8 == 0 or row["step"] == args.steps:
                print(f"step {row['step']}/{args.steps} loss={value:.4f} grad_norm={grad_norm:.4f}", flush=True)
            del inputs, loss

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    trained_digest = parameter_digest(trainable)
    if original_digest == trained_digest:
        raise RuntimeError("adapter parameters are unchanged after optimizer updates")

    args.output.mkdir(parents=True, exist_ok=False)
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    artifact_names = ["adapter_config.json", "adapter_model.safetensors"]
    receipt = {
        "model_id": MODEL_ID, "revision": MODEL_REVISION, "weight_sha256": WEIGHTS_SHA256,
        "manifest_sha256": sha256(args.manifest), "trainer_sha256": sha256(Path(__file__)),
        "seed": args.seed, "training_cases": len(cases), "steps": len(rows),
        "optimizer": {"name": "AdamW", "lr": args.lr, "weight_decay": 0, "clip_grad_norm": 1.0},
        "trainable_parameters": sum(value.numel() for value in parameters),
        "lora": {"r": 8, "alpha": 16, "dropout": 0, "target_modules": TARGET_MODULES},
        "execution": {"dtype": "bfloat16", "attention": "sdpa", "batch_size": 1,
                      "gradient_checkpointing": "non-reentrant", "peft": peft.__version__,
                      "gpu": torch.cuda.get_device_name()},
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows),
        "parameter_sha256_before": original_digest, "parameter_sha256_after": trained_digest,
        "cuda_peak_allocated_bytes": peak_allocated, "cuda_peak_reserved_bytes": peak_reserved,
        "load_and_train_seconds": round(elapsed, 3),
        "artifact_sha256": {name: sha256(adapter / name) for name in artifact_names},
        "step_logs": rows,
    }
    (args.output / "train-receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
