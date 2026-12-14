"""Check paired v3 training inputs with the offline CPU processor, without loading weights."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform

import PIL
import peft
import torch
import torchvision
import transformers
from transformers import AutoProcessor

from run_baseline import MODEL_ID, MODEL_REVISION, read_cases
from train_lora import make_batch, sha256


MAIN = 96
ARMS = ("control", "operands")
VARIABLE = {"question", "expected", "read_label"}


def validate(control, operands):
    if len(control) != 2 * MAIN or len(operands) != len(control) or control[:MAIN] != operands[:MAIN]:
        raise ValueError("expected 96 shared main rows followed by 96 auxiliary reads per arm")
    main = [row for row, _ in control[:MAIN]]
    targets = {row["image_sha256"]: dict(zip(row["operand_labels"], row["operands"], strict=True))
               for row in main if row["task"] == "difference"}
    if len({row["image_sha256"] for row in main}) != MAIN or len(targets) != 48:
        raise ValueError("expected distinct primary images with 48 difference tasks")
    for (left, _), (right, _) in zip(control, operands, strict=True):
        if left.keys() != right.keys() or any(left[k] != right[k] for k in left.keys() - VARIABLE):
            raise ValueError(f"unmatched training rows at {left['case_id']}")
    for name, cases in zip(ARMS, (control, operands), strict=True):
        seen, reads = set(), defaultdict(dict)
        for i, (row, _) in enumerate(cases):
            image, question = row["image_sha256"], row["question"]
            if row["split"] != "train" or (image, question) in seen:
                raise ValueError(f"duplicate or non-training row in {name}: {row['case_id']}")
            seen.add((image, question))
            if i >= MAIN:
                label = row["read_label"]
                if (row["task"] != "read" or image not in targets or label not in question
                        or type(row["expected"]) is not int or label in reads[image]):
                    raise ValueError(f"invalid auxiliary read in {name}: {row['case_id']}")
                reads[image][label] = row["expected"]
        if name == "operands" and reads != targets:
            raise ValueError("operand reads do not match both reference points")
        if name == "control" and any(len(reads[k]) != 2 or reads[k].keys() & v.keys() for k, v in targets.items()):
            raise ValueError("control requires two non-target labels per difference image")


def measure(processor, path, cases):
    lengths, total = [], 0
    for row, image in cases:
        inputs, count = make_batch(processor, row, image)
        if (inputs["labels"].ne(-100).sum().item() != count
                or any(t.device.type != "cpu" for t in inputs.values() if torch.is_tensor(t))):
            raise ValueError(f"unexpected loss mask or device for {row['case_id']}")
        lengths.append(count)
        total += inputs["input_ids"].numel()
    return {
        "manifest_sha256": sha256(path), "training_cases": len(cases),
        "by_task": dict(Counter(row["task"] for row, _ in cases)),
        "input_tokens_including_response": total, "supervised_tokens": sum(lengths),
        "main_supervised_tokens": sum(lengths[:MAIN]), "auxiliary_supervised_tokens": sum(lengths[MAIN:]),
    }, lengths


def preflight(data, snapshot):
    paths = [data / "train" / f"{name}.jsonl" for name in ARMS]
    cases = [list(read_cases(path)) for path in paths]
    validate(*cases)
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    results, counts = {}, []
    for name, path, rows in zip(ARMS, paths, cases, strict=True):
        results[name], lengths = measure(processor, path, rows)
        counts.append(lengths)
    deltas = {row["case_id"]: b - a for (row, _), a, b in zip(cases[0], *counts, strict=True) if a != b}
    sources = [Path(__file__), *(Path(__file__).with_name(s) for s in ("run_baseline.py", "train_lora.py"))]
    return {
        "scope": "CPU training template and token counts only. No weights, training or inference.",
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "processor_files_sha256": {p.name: sha256(p) for p in sorted(snapshot.iterdir())
                                   if p.suffix in (".json", ".txt") and p.name != "generation_config.json"},
        "sources_sha256": {p.name: sha256(p) for p in sources},
        "software": {"python": platform.python_version(), "pillow": PIL.__version__, "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__},
        "shared_main_cases": MAIN, "same_case_image_task_order": True, "arms": results,
        "supervised_tokens_operands_minus_control": sum(deltas.values()),
        "nonzero_supervised_token_deltas_by_case": deltas,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot = args.model_snapshot.resolve()
    if not snapshot.is_dir() or snapshot.name != MODEL_REVISION or args.output.exists():
        parser.error("provide the pinned local snapshot and a new output file")
    result = preflight(args.data, snapshot)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
