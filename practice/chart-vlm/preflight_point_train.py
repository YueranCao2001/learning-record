"""Match the full CPU training templates of the palette and distractor arms."""

import argparse
from itertools import product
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
from score_difference_v2 import check_probes
from train_lora import make_batch, sha256


ARMS = ("palette", "distractor")
MAIN = 64


def validate(rows):
    if len(rows) != 3 * MAIN or any(row["split"] != "train" for row in rows):
        raise ValueError("expected 64 training charts and 128 auxiliary reads")
    cases = {r["case_id"]: r for r in rows[:MAIN]}
    probes = {r["case_id"]: r for r in rows[MAIN:]}
    check_probes(cases, probes)
    cells = {(f"train-point-{i:02d}", a + b) for i in range(1, 17) for a, b in product("01", repeat=2)}
    if ({(r["scene_id"], r["variant"]) for r in cases.values()} != cells
            or len({r["image_sha256"] for r in cases.values()}) != MAIN):
        raise ValueError("expected four distinct charts per scene")
    for key, row in cases.items():
        points = dict(zip(row["labels"], row["values"], strict=True))
        if (key != f"{row['scene_id']}-{row['variant']}" or row["task"] != "difference"
                or row["answer_type"] != "integer" or type(row["expected"]) is not int
                or len(points) != 5 or len(row["operand_labels"]) != 2):
            raise ValueError(f"unexpected chart: {key}")
        for role, label, value in zip(("high", "low"), row["operand_labels"], row["operands"], strict=True):
            probe = probes[f"{key}-{role}"]
            if (label not in row["question"] or points[label] != value
                    or probe["read_label"] != label or probe["expected"] != value):
                raise ValueError(f"unmatched target: {key}-{role}")


def preflight(data, snapshot):
    paths = {arm: data / f"{arm}.jsonl" for arm in ARMS}
    arms = [list(read_cases(paths[arm])) for arm in ARMS]
    for rows in arms:
        validate([row for row, _ in rows])
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    supervised, lengths = {}, {}
    for (left, image_a), (right, image_b) in zip(*arms, strict=True):
        key = left["case_id"]
        fixed = ("case_id", "scene_id", "variant", "question", "task", "expected", "unit", "answer_type",
                 "value_labels", "chart_type", "tick_step", "source_group", "template_family")
        if (any(left[k] != right[k] for k in fixed)
                or (left["image_sha256"] == right["image_sha256"]) != (left["variant"][1] == "0")):
            raise ValueError(f"unmatched case order, target or intervention: {key}")
        a, count_a = make_batch(processor, left, image_a)
        b, count_b = make_batch(processor, right, image_b)
        if any(v.device.type != "cpu" for x in (a, b) for v in x.values() if torch.is_tensor(v)):
            raise ValueError(f"processor produced a non-CPU tensor: {key}")
        if (count_a != count_b or count_a != a["labels"].ne(-100).sum().item()
                or any(not torch.equal(a[k], b[k]) for k in ("input_ids", "labels", "attention_mask", "image_grid_thw"))
                or torch.equal(a["pixel_values"], b["pixel_values"]) != (left["variant"][1] == "0")):
            raise ValueError(f"unexpected processor inputs, supervision or image change: {key}")
        supervised[key] = count_a
        lengths[key] = a["input_ids"].numel()
    counts = list(supervised.values())
    results = {
        arm: dict(manifest_sha256=sha256(path), training_cases=len(counts),
                  by_task={"difference": MAIN, "read": 2 * MAIN},
                  input_tokens_including_response=sum(lengths.values()), supervised_tokens=sum(counts),
                  main_supervised_tokens=sum(counts[:MAIN]), auxiliary_supervised_tokens=sum(counts[MAIN:]))
        for arm, path in paths.items()
    }
    sources = [Path(__file__), *(Path(__file__).with_name(name) for name in
                               ("run_baseline.py", "train_lora.py", "score_difference_v2.py"))]
    return {
        "scope": "CPU processor only. No model weights or development data loaded.",
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "processor_files_sha256": {p.name: sha256(p) for p in sorted(snapshot.iterdir())
                                   if p.suffix in (".json", ".txt") and p.name != "generation_config.json"},
        "sources_sha256": {p.name: sha256(p) for p in sources},
        "software": {"python": platform.python_version(), "pillow": PIL.__version__, "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__},
        "arms": results, "identical_case_order_text_tokens_masks_and_grid": True,
        "supervised_tokens_by_case": supervised, "input_tokens_by_case": lengths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "model-snapshot", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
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
