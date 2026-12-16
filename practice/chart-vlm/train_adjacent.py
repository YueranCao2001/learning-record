"""A-side 32-row experiment. Only moving targets add a two-choice ranking loss."""
import argparse
import math
import time
from pathlib import Path

from build_offset import PROJECT, check, check_hash, encode, load_json, sha256
from build_small_fit import LR, PLAN, SCENES, SEED, frozen, order

REFERENCE = PROJECT / "results/2026-12-15/small-fit/train/train-receipt.json"
REFERENCE_SHA256 = "3f9ea95374fd05ee0a5435c3040a86b9c9906f04a3fdf41f46d138c4759e325d"
PROBE = ("train-point-02-00-high", "train-point-02-10-high")
WEIGHT = 1.0


def neighbors(fit):
    """Match each moving A-side reading to the same question in the adjacent chart."""
    targets = {}
    for sid in SCENES:
        role = fit[sid + "-00-high"]["target_role"]
        keys = [sid + "-" + v + "-" + role for v in ("00", "10")]
        a, b = (fit[k] for k in keys)
        check(all(c["case_id"] == k and c["split"] == "train" and c["target_role"] == role
                  and c["task"] == "read" for k, c in zip(keys, (a, b), strict=True)), "wrong role")
        check(a["question"] == b["question"] and a["unit"] == b["unit"]
              and a["image_sha256"] != b["image_sha256"], "pair changed")
        x, y = a["expected"], b["expected"]
        check(abs(x - y) == 1 and str(x)[:-1] == str(y)[:-1], "prefix or distance mismatch")
        targets[keys[0]], targets[keys[1]] = keys[1], keys[0]
    check(len(fit) == 32 and len(targets) == 16 and [fit[k]["expected"] for k in PROBE] == [51, 52],
          "wrong training panel")
    return targets


def prepare():
    meta, _, _, fit, _, pf = frozen()
    check_hash(REFERENCE, REFERENCE_SHA256)
    ref = load_json(REFERENCE)
    check_hash(PLAN, ref["protocol_sha256"])
    check_hash(PROJECT / "train_small_fit.py", ref["trainer_sha256"])
    check(ref["seed"] == SEED and [row["case_id"] for row in ref["step_logs"]] == list(order(fit))
          and ref["optimizer"] == dict(name="AdamW", lr=LR, weight_decay=0, clip_grad_norm=1.0),
          "reference training drift")
    return meta, fit, pf, ref, neighbors(fit)


def ranking(logits, current, other):
    """A masked two-class cross entropy over the last digit, scored in FP32."""
    import torch
    check(current != other and 0 <= current <= 9 and 0 <= other <= 9, "invalid pair")
    choices = logits[[15 + current, 15 + other]].float()
    return choices, torch.nn.functional.softplus(choices[1] - choices[0])


def forward(model, processor, case, image, other, pf):
    import torch
    from train_lora import make_batch
    from train_numeric_context import numeric_batch
    from train_small_fit import digit_positions

    batch, count = numeric_batch(make_batch, processor, case, image, "space", pf)
    positions = digit_positions(processor, case, batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(**batch.to("cuda:0"), use_cache=False)
    if other is None:
        return result.loss, count, None, None
    # A label at i is predicted by the logits at i-1, before the differing digit.
    scores, penalty = ranking(result.logits[0, positions[-1] - 1],
                              case["expected"] % 10, other["expected"] % 10)
    return result.loss, count, scores, penalty


def probe_direction(model, processor, cases, pf, params, optimizer):
    import torch

    measured = []
    for key, partner in zip(PROBE, reversed(PROBE), strict=True):
        optimizer.zero_grad(set_to_none=True)
        _, count, scores, penalty = forward(model, processor, *cases[key], cases[partner][0], pf)
        scores.retain_grad()
        penalty.backward()
        dx, dy = scores.grad.tolist()
        check(dx < 0 < dy and dx == -dy, "wrong sign on the two scores")
        groups = {}
        for group in ("lora_A", "lora_B"):
            norms = torch.stack([p.grad.detach().float().norm() for k, p in params if group in k])
            check(len(norms) == 112 and torch.isfinite(norms).all().item(), "probe gradients")
            groups[group] = dict(nonzero=int((norms > 0).sum().item()), norm=norms.norm().item())
        check(groups["lora_B"]["nonzero"] > 0, "no LoRA gradient")
        measured.append(dict(case_id=key, other_id=partner, supervised_tokens=count,
                             scores=scores.tolist(), pair_loss=penalty.item(),
                             score_grad=[dx, dy], **groups))
        print(key, "scores", scores.tolist(), "gradient", [dx, dy], flush=True)
        optimizer.zero_grad(set_to_none=True)
    return measured


def train(snapshot, data, out):
    import torch
    import train_lora as t

    meta, fit, pf, ref, targets = prepare()
    check(not out.exists(), "choose a fresh output directory")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 GPU required")
    check(snapshot.name == t.MODEL_REVISION and ref["torch"] == str(torch.__version__)
          and ref["peft"] == t.peft.__version__, "software or model drift")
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
    tensors = [p for _, p in params]
    initial = t.parameter_digest(params)
    check(initial == ref["parameter_sha256_before"] and len(params) == 224 and
          sum(p.numel() for p in tensors) == ref["trainable_parameters"], "different initialization")
    optimizer = torch.optim.AdamW(tensors, lr=LR, weight_decay=0.0)
    with torch.random.fork_rng(devices=[0]):
        probes = probe_direction(model, processor, cases, pf, params, optimizer)
    after_probe = t.parameter_digest(params)
    check(initial == after_probe and not optimizer.state and all(p.grad is None for p in tensors),
          "probe changed training state")

    logs = []
    for step, key in enumerate(order(fit), 1):
        optimizer.zero_grad(set_to_none=True)
        partner = targets.get(key)
        ce, n, scores, penalty = forward(model, processor, *cases[key], fit.get(partner), pf)
        old = ref["step_logs"][step - 1]
        check(old["case_id"] == key and old["supervised_tokens"] == n, "training input mismatch")
        loss = ce if partner is None else ce + WEIGHT * penalty
        check(math.isfinite(loss.item()), "nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(tensors, 1.0, error_if_nonfinite=True).item()
        optimizer.step()
        row = dict(step=step, case_id=key, supervised_tokens=n, full_ce=ce.item(),
                   gradient_norm_before_clip=grad, loss=loss.item())
        if partner is not None:
            row.update(other_id=partner, scores=scores.tolist(), pair_loss=penalty.item())
        logs.append(row)
        del ce, scores, penalty, loss
        if step % 16 == 0:
            print("step", step, "full CE", round(row["full_ce"], 5), flush=True)

    check(len(logs) == 128 and len(optimizer.state) == len(params)
          and all(s["step"].item() == 128 for s in optimizer.state.values()), "optimizer schedule")
    final = t.parameter_digest(params)
    check(final not in (initial, ref["checkpoints"]["e4"]["parameter_sha256"]), "unchanged model")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "e4/adapter"
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    artifact = {f: sha256(path / f) for f in ("adapter_config.json", "adapter_model.safetensors")}
    torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - start, 3)
    receipt = dict(reference_sha256=REFERENCE_SHA256, trainer_sha256=sha256(Path(__file__)),
                   reference_protocol_sha256=sha256(PLAN), seed=SEED, manifest_sha256=sha256(manifest),
                   model_id=t.MODEL_ID, revision=t.MODEL_REVISION, weight_sha256=t.WEIGHTS_SHA256,
                   trainable_parameters=sum(p.numel() for p in tensors), parameter_sha256_before=initial,
                   after_probe_sha256=after_probe, optimizer=ref["optimizer"], probes=probes,
                   pair_weight=WEIGHT, score_order=["current", "other"], step_logs=logs,
                   gpu=torch.cuda.get_device_name(), peft=t.peft.__version__, torch=torch.__version__,
                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   load_train_probe_save_seconds=elapsed,
                   checkpoints=dict(e4=dict(step=128, parameter_sha256=final, artifact_sha256=artifact)))
    (out / "train-receipt.json").write_bytes(encode(receipt))
    print("Saved e4", elapsed, "seconds", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model-snapshot", "data", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    train(args.model_snapshot.resolve(), args.data, args.output)
