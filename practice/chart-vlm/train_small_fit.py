"""One continuous run with a fixed 32-row schedule and digit-gradient probes."""
import argparse
import math
import time
from pathlib import Path

import torch
import train_lora as t
from build_offset import check, check_hash, encode, sha256
from build_small_fit import EPOCHS, LR, PLAN, SEED, frozen, order
from train_numeric_context import numeric_batch


def digit_positions(processor, case, batch):
    labels = batch["labels"][0].tolist()
    digits = [processor.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    check(digits == [[15 + i] for i in range(10)], "unexpected numeric vocabulary")
    pos = [i for i, token in enumerate(labels) if 15 <= token < 25]
    check(pos and pos == list(range(pos[0], pos[-1]+1)) and pos[0] > 0 and
          "".join(str(labels[i] - 15) for i in pos) == str(case["expected"]), "numeric mask")
    return pos


def measure_digits(model, batch, pos, params, optimizer):
    # An extra backward pass with no clipping or optimizer step. The next training
    # pass starts from empty gradients and uses the original complete labels.
    optimizer.zero_grad(set_to_none=True)
    labels = torch.full_like(batch["labels"], -100)
    labels[:, pos] = batch["labels"][:, pos]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**{**batch, "labels": labels}, use_cache=False).loss
    loss.backward()
    groups = {}
    for name in ("lora_A", "lora_B"):
        norms = torch.stack([p.grad.detach().float().norm() for k, p in params if name in k])
        check(len(norms) == 112 and torch.isfinite(norms).all().item(), "digit gradients")
        groups[name] = dict(nonzero=int((norms > 0).sum().item()), norm=norms.norm().item())
    optimizer.zero_grad(set_to_none=True)
    return dict(loss=loss.item(), **groups)


def train(snapshot, data, out):
    meta, _, _, fit, ref, pf = frozen()
    check(not out.exists(), "use a new training directory")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 GPU required")
    check(snapshot.name == t.MODEL_REVISION, "wrong snapshot")
    check_hash(snapshot / "model.safetensors", t.WEIGHTS_SHA256)
    for name, value in pf["processor_files_sha256"].items():
        check_hash(snapshot / name, value)
    manifest = data / "train.jsonl"
    check_hash(manifest, meta["manifest_sha256"][manifest.name])
    cases = {r["case_id"]: (r, p) for r, p in t.read_cases(manifest)}
    check(list(cases) == list(fit) and all(c == fit[k] for k, (c, _) in cases.items()), "train-only")
    processor = t.AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    torch.manual_seed(SEED)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    base = t.Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"})
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = t.get_peft_model(base, t.LoraConfig(
        task_type=t.TaskType.CAUSAL_LM, target_modules=t.TARGET_MODULES,
        r=8, lora_alpha=16, lora_dropout=0, bias="none"))
    config = model.peft_config["default"]
    config.base_model_name_or_path = t.MODEL_ID
    config.revision = t.MODEL_REVISION
    model.train()
    params = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    initial = t.parameter_digest(params)
    check(initial == ref["parameter_sha256_before"] and len(params) == 224, "different initialization")
    tensors = [p for _, p in params]
    check(sum(p.numel() for p in tensors) == ref["trainable_parameters"] and all(
        ".language_model.layers." in k and ".lora_" in k for k, _ in params), "unexpected scope")
    optimizer = torch.optim.AdamW(tensors, lr=LR, weight_decay=0.0)
    out.mkdir(parents=True)
    logs, checkpoints = [], {}
    for step, key in enumerate(order(fit), 1):
        case, png = cases[key]
        batch, n = numeric_batch(t.make_batch, processor, case, png, "space", pf)
        pos = digit_positions(processor, case, batch)
        batch = batch.to("cuda:0")
        probe = {}
        if step in (1, 32, 64, 96, 128):
            before = t.parameter_digest(params)
            probe["digit_only"] = measure_digits(model, batch, pos, params, optimizer)
            check(before == t.parameter_digest(params) and all(p.grad is None for p in tensors),
                  "probe changed training state")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(**batch, use_cache=False)
        loss = result.loss
        check(math.isfinite(loss.item()), "training loss")
        # Each label at i is predicted at i-1. Ground-truth prefixes are diagnostic only.
        scores = result.logits[0, [i-1 for i in pos]].detach().float()
        gold = batch["labels"][0, pos]
        ce = torch.nn.functional.cross_entropy(scores, gold, reduction="none")
        check(torch.isfinite(ce).all().item(), "digit loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(tensors, 1.0, error_if_nonfinite=True).item()
        optimizer.step()
        logs.append(dict(step=step, case_id=key, loss=loss.item(), supervised_tokens=n,
                         gradient_norm_before_clip=grad, digit_ce=ce.tolist(),
                         digit_hit=(scores.argmax(-1) == gold).tolist(), **probe))
        del result, loss, batch, scores, ce, gold
        if step % 8 == 0:
            print("step", step, "loss", round(logs[-1]["loss"], 5), flush=True)
        if step % len(fit) == 0 and step // len(fit) in EPOCHS:
            arm = "e%d" % (step // len(fit))
            path = out / arm / "adapter"
            model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
            check(all(s["step"].item() == step for s in optimizer.state.values())
                  and len(optimizer.state) == len(params), "optimizer state mismatch")
            checkpoints[arm] = dict(step=step, parameter_sha256=t.parameter_digest(params),
                                    artifact_sha256={f: sha256(path / f) for f in
                                                     ("adapter_config.json", "adapter_model.safetensors")})
    torch.cuda.synchronize()
    receipt = dict(protocol_sha256=sha256(PLAN), trainer_sha256=sha256(Path(__file__)),
                   seed=SEED, manifest_sha256=sha256(manifest), model_id=t.MODEL_ID, revision=t.MODEL_REVISION,
                   weight_sha256=t.WEIGHTS_SHA256, trainable_parameters=sum(p.numel() for p in tensors),
                   parameter_sha256_before=initial, checkpoints=checkpoints,
                   optimizer=dict(name="AdamW", lr=LR, weight_decay=0, clip_grad_norm=1.0),
                   gpu=torch.cuda.get_device_name(), peft=t.peft.__version__, torch=torch.__version__,
                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   load_train_probe_save_seconds=round(time.perf_counter() - start, 3), step_logs=logs)
    (out / "train-receipt.json").write_bytes(encode(receipt))
    print("Saved steps 32, 64 and 128 from the same optimizer.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-snapshot", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    train(args.model_snapshot.resolve(), args.data, args.output)
