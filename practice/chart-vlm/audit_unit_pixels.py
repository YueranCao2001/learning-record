"""Check whether a one-unit change survives the exact image processor on CPU."""

import argparse
import json
from pathlib import Path

from run_prefix_dev import FREE, PLAN, prompt_inputs
from score_prefix_dev import PLAN_SHA256
from train_unit_shift import INPUT_SHA, check, check_hash, load_json, prepare, sha256
from unit_shift_metrics import EDGES, validate
from verify_context_tokens import digest


def pairs(cases):
    for scene in validate(cases):
        for kind, variants in EDGES.items():
            for a, b in variants:
                yield kind, f"{scene}-{a}", f"{scene}-{b}"


def check_evidence(report, records):
    cases = {k: v for k, v in records.items() if v["task"] == "difference"}
    check(report["inputs_sha256"] == INPUT_SHA and report["script_sha256"] == sha256(Path(__file__)),
          "processor provenance")
    check(report["grid"] == [1, 32, 50] and report["shape"][0] == 1600, "unexpected grid")
    check(list(report["pixels"]) == list(cases) and len(set(report["pixels"].values())) == 48,
          "incomplete picture set")
    check(len(report["text"]) == 24 and len(set(report["text"].values())) == 24, "prompt count")
    for (kind, a, b), item in zip(pairs(cases), report["pairs"], strict=True):
        check(item["ids"] == [a, b] and item["kind"] == kind, "changed contrast")
        check(0 < item["changed_rows"] <= report["shape"][0], "no processor difference")


def run(data, snapshot, records):
    import torch
    from transformers import AutoProcessor

    check_hash(PLAN, PLAN_SHA256)
    for filename, value in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / filename, value)
    info = load_json(FREE["base"] / "run-receipt.json")
    check(snapshot.resolve().name == info["revision"], "revision mismatch")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    cases = {k: v for k, v in records.items() if v["task"] == "difference"}
    tensors, text, edges = {}, {}, []
    for k, case in cases.items():
        path = data / case["image_path"]
        check_hash(path, case["image_sha256"])
        for suffix in ("", "-high", "-low"):
            row = records[k + suffix]
            items = prompt_inputs(processor, row["question"], path, info["generation"]["system_prompt"])
            check(items.image_grid_thw.tolist() == [[1, 32, 50]] and bool(items.attention_mask.all()), k)
            signature = digest(items.input_ids)
            check(text.setdefault(row["scene_id"] + suffix, signature) == signature, "different prompt")
            check(torch.equal(tensors.setdefault(k, items.pixel_values), items.pixel_values), "changed image")
    for kind, a, b in pairs(cases):
        changed = int((tensors[a] != tensors[b]).any(dim=1).sum())
        edges.append(dict(kind=kind, ids=[a, b], changed_rows=changed))
    return dict(inputs_sha256=INPUT_SHA, script_sha256=sha256(Path(__file__)), text=text,
                pixels={k: digest(v) for k, v in tensors.items()}, grid=[1, 32, 50],
                shape=list(next(iter(tensors.values())).shape), pairs=edges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "model-snapshot", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    records = prepare()[2]["micro"]
    report = run(args.data, args.model_snapshot, records)
    check_evidence(report, records)
    with args.output.open("xb") as handle:
        handle.write((json.dumps(report, indent=1) + "\n").encode())
    print("Matched 24 prompts across six images. Verified all 56 processor contrasts.")
