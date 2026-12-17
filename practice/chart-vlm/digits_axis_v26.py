"""Post-verdict next-token scores under the numeric prefix actually decoded by v21 and v26."""
import argparse
import gc
import math
from pathlib import Path
from statistics import median

from paired_axis_v26 import run as verify_panel
from prefix_triad_v23 import HELPER, PLAIN
from transfer_layout_v19 import MANIFEST, archive, check, encode, load, read_cases, sha

VERDICT = "2df7a4c669f921ef06fbf2ff1e09894120649324c9dacb016632d323d8245dbd"
ROWS = "d6103d2911dfe16b2a8aaa3568f5993a76c7943a17b3f151052e80159c62c871"
ARMS = ("parent", "repeat", "axis")


def inputs(root):
    verify_panel(root, True)
    folder = root / "scores"
    check(sha(folder / "transfer.json") == VERDICT and sha(folder / "paired.jsonl") == ROWS,
          "unexpected panel")
    check(sha(Path(__file__).with_name("measure_gap_digits.py")) == HELPER, "query builder changed")
    parent = read_cases(root / "extra/parent/predictions.jsonl")
    axis = read_cases(root / "transfer/axis/predictions.jsonl")
    rows = read_cases(folder / "paired.jsonl")
    tasks = {}
    for key, q in rows.items():
        if q["task"] != "read":
            continue
        numbers = {m: str(q["outputs"][m]["formatted"]["observed"]) for m in ("parent", "axis")}
        prefix = numbers["parent"][:-1]
        check(prefix.isdigit() and numbers["axis"][:-1] == prefix, "different native numeric prefixes")
        for m, pred in (("parent", parent), ("axis", axis)):
            check(pred[key]["output"].startswith(PLAIN + numbers[m] + ",") and
                  pred[key]["input_tokens"] == parent[key]["input_tokens"], "native trace changed")
        tasks[key] = dict(prefix=PLAIN + prefix, input_tokens=parent[key]["input_tokens"],
                          native={m: int(v[-1]) for m, v in numbers.items()},
                          expected=q["expected"], labels=q["value_labels"])
    check(len(tasks) == 96 and sum(q["labels"] for q in tasks.values()) == 48, "missing views")
    meta = dict(script=sha(Path(__file__)), query=HELPER, decision=VERDICT, panel=ROWS,
                adapters=load(folder / "dev.json")["adapters"],
                scope="After the decision only. Shared native prefix of parent and axis. "
                      "Repeat is conditional on that prefix. No decoding or selection.")
    return meta, tasks


def measure(root, snapshot, parent, meta, tasks):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256, read_cases as with_images
    from measure_gap_digits import query

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    check(snapshot.name == MODEL_REVISION and sha(snapshot / "model.safetensors") == WEIGHTS_SHA256,
          "base changed")
    data = {q["case_id"]: (q, image) for q, image in with_images(root / "transfer/data" / MANIFEST)}
    proc = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    ids = lambda x: proc.tokenizer.encode(x, add_special_tokens=False)
    digits = [ids(str(i))[0] for i in range(10)]
    for prefix in {q["prefix"] for q in tasks.values()}:
        check(all(ids(prefix + str(i)) == ids(prefix) + [digits[i]] for i in range(10)),
              "digit boundary changed")
    records = {k: {} for k in tasks}
    for arm in ARMS:
        adapter = parent if arm == "parent" else root / "train" / arm / "adapter"
        check(all(sha(adapter / k) == v for k, v in meta["adapters"][arm].items()), "adapter changed")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
        with torch.inference_mode():
            for key, task in tasks.items():
                q, image = data[key]
                spec = dict(prefix=task["prefix"], gold_digit="0", wrong_digit="1")
                batch, _ = query(proc, spec, q["question"], image, task["input_tokens"])
                check(batch["image_grid_thw"][0].tolist() == [1, 30, 48], "unexpected grid")
                logits = model(**batch.to("cuda:0"), use_cache=False, logits_to_keep=1).logits[0,-1].float()
                check(torch.isfinite(logits).all().item(), "invalid logits")
                records[key][arm] = dict(top=logits.argmax().item(), peak=logits.max().item(),
                                         digits=logits[digits].tolist())
        print(arm, len(tasks), flush=True)
        del model, batch, logits
        gc.collect()
        torch.cuda.empty_cache()
    return dict(meta=meta, tasks=tasks, digit_ids=digits, records=records)


def summarize(tasks, records, ids):
    check(len(ids) == len(set(ids)) == 10 and all(type(x) is int for x in ids), "digit map")
    check(tasks.keys() == records.keys(), "task alignment")
    mismatches = {"parent": [], "axis": []}
    items = {}
    for k, q in tasks.items():
        check(set(records[k]) == set(ARMS), "missing arm")
        item = dict(eligible=q["prefix"] == PLAIN + str(q["expected"])[:-1], top={}, margin={})
        digit = q["expected"] % 10
        for arm in ARMS:
            cell = records[k][arm]
            scores, peak, top = cell["digits"], cell["peak"], cell["top"]
            check(type(top) is int and math.isfinite(peak) and len(scores) == 10 and
                  all(math.isfinite(v) and v <= peak for v in scores), "bad logits")
            observed = ids.index(top) if top in ids else None
            check(observed is None or scores[observed] == peak, "peak mismatch")
            if arm in mismatches and observed != q["native"][arm]:
                mismatches[arm].append(k)
            item["top"][arm] = observed
            if item["eligible"]:
                item["margin"][arm] = scores[digit] - max(scores[:digit] + scores[digit+1:])
        items[k] = item
    groups = {}
    for name, labels in (("axis", False), ("labels", True)):
        keys = [k for k, q in tasks.items() if q["labels"] is labels and items[k]["eligible"]]
        if not keys:
            continue
        groups[name] = dict(n=len(keys), median={m: median(items[k]["margin"][m] for k in keys)
                                                for m in ARMS},
                            top_correct={m: sum(items[k]["top"][m] == tasks[k]["expected"] % 10
                                                for k in keys) for m in ARMS})
    return dict(native_mismatch=mismatches, groups=groups, items=items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-snapshot", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    meta, tasks = inputs(args.root)
    folder = args.root / "scores"
    if args.replay:
        result = load(folder / "digits.json")
    else:
        check(args.model_snapshot and args.parent, "model and parent required")
        result = measure(args.root, args.model_snapshot.resolve(), args.parent, meta, tasks)
    check(result["meta"] == meta and result["tasks"] == tasks, "wrong inputs")
    result["summary"] = summarize(tasks, result["records"], result["digit_ids"])
    archive(folder, {"digits.json": encode(result)}, args.replay)
    print(result["summary"]["groups"], result["summary"]["native_mismatch"])
