"""Audit LoRA loading order against saved tensors and the teacher-forced loss ledger."""

import argparse
import gc
import json
from pathlib import Path

import peft
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from point_answer_loss import panels, summarize
from run_point_training import ARMS, frozen
from score_point_training import check, check_hash, read_cases, sha256, training
from train_lora import make_batch


TOLERANCE = 1e-5


def tensors(model, name, directory):
    expected = load_file(directory / "adapter_model.safetensors")
    active = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
    check(model.active_adapters == [name] and expected.keys() == active.keys(), "unexpected active adapter")
    same = rounded = differing = 0
    for key, value in expected.items():
        actual = active[key].cpu()
        check(actual.dtype == value.dtype == torch.float32, "expected FP32 adapters")
        same += int(torch.equal(actual, value))
        rounded += int(torch.equal(actual, value.bfloat16().float()))
        differing += (actual != value).sum().item()
    return dict(tensors=len(expected), exact=same, matches_bf16_roundtrip=rounded, differing_values=differing)


def probe(model, name, args, processor, tables):
    results = []
    for split, folder in (("shared", args.data), ("points", args.points)):
        ledger = read_cases(args.root / "loss" / f"{name}-{split}.jsonl")
        # First direct answer and first operand in each of the two panels.
        for i in (0, 32):
            case = tables[split][i]
            path = folder / case["image_path"]
            check_hash(path, case["image_sha256"])
            inputs, count = make_batch(processor, case, path)
            native = model(**inputs.to("cuda:0"), use_cache=False).loss.item()
            row = ledger[case["case_id"]]
            check(row["tokens"] == count, "mask mismatch")
            pooled = sum(row[k] for k in ("opening", "answer", "other")) / count
            results.append(dict(case_id=case["case_id"], native_loss=native, pooled_loss=pooled))
    return {"cases": results, "max_abs_error": max(abs(r["native_loss"] - r["pooled_loss"]) for r in results)}


@torch.inference_mode()
def audit(args):
    torch.set_num_threads(2)
    torch.manual_seed(608)
    training(args.root, False)
    tables = panels()
    summary = args.root / "loss/summary.json"
    check(summarize(args.root, tables) == summary.read_bytes(), "unexpected loss ledger")
    _, pf, reference = frozen()
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == reference["revision"], "wrong snapshot")
    check_hash(snapshot / "model.safetensors", reference["weight_sha256"])
    for filename, digest in pf["processor_files_sha256"].items():
        check_hash(snapshot / filename, digest)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    paths = {k: args.root / "train" / k / "adapter" for k in ARMS}
    result = {
        "scope": "Post hoc loading audit in this environment only. Selection uses separate processes.",
        "script_sha256": sha256(Path(__file__)), "loss_summary_sha256": sha256(summary),
        "peft": peft.__version__, "torch": str(torch.__version__), "tolerance": TOLERANCE,
        "independent": {}, "appended": {}, "same_name_reload": {},
    }
    for first in ("base", *ARMS):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cuda:0"}).eval()
        if first != "base":
            model = PeftModel.from_pretrained(model, paths[first], adapter_name=first,
                                              local_files_only=True).eval()
        entry = result["independent"][first] = probe(model, first, args, processor, tables)
        check(entry["max_abs_error"] < TOLERANCE, "native loss check failed")
        if first != "base":
            entry.update(tensors(model, first, paths[first]))
            check(entry["exact"] == entry["tensors"], "standalone adapter differs")
            second = next(name for name in ARMS if name != first)
            # The second call reuses the existing slot after its initial dtype conversion.
            for mode in ("appended", "same_name_reload"):
                model.load_adapter(paths[second], adapter_name=second, local_files_only=True)
                model.set_adapter(second)
                model.eval()
                detail = tensors(model, second, paths[second])
                detail.update(probe(model, second, args, processor, tables))
                result[mode][second] = dict(loaded_after=first, **detail)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model-snapshot", "data", "points", "root", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    options = parser.parse_args()
    report = audit(options)
    with options.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for mode in ("independent", "appended", "same_name_reload"):
        print(mode, {name: (row.get("exact"), row["max_abs_error"]) for name, row in report[mode].items()})
