"""After decoding, check whether final-token distributions actually stayed close to v21."""
import argparse
import gc
import math
from pathlib import Path
from statistics import mean, median

from audit_digit_v27 import V26, TRIALS, audit
from prefix_triad_v23 import PLAIN
from retention_digit_v27 import score
from train_digit_v27 import PLAN, reference_penalty
from transfer_layout_v19 import MANIFEST, archive, check, encode, load, read_cases, sha


def inputs(root):
    score(root, True)
    audit(root, True)
    cfg = load(PLAN)
    dev = load(root/"scores/dev.json")
    old = V26/"scores/digits.json"
    check(sha(old) == cfg["inputs"]["results/2026-12-17/axis-v26/scores/digits.json"],
          "old prefix scores changed")
    prior = load(old)
    raw = load(root/"teacher-margins/digits.json")
    check(raw["digits"] == prior["digit_ids"] and
          prior["meta"]["adapters"]["parent"] == dev["adapters"]["parent"], "teacher mismatch")
    tasks = {}
    for kind, name in (("train", "retention"), ("seen", "seen")):
        for k, q in read_cases(root/("scores/"+name+".jsonl")).items():
            if kind == "seen" and (q["task"] != "read" or q["value_labels"]):
                continue
            if q["outputs"]["parent"]["formatted"]["status"] != "correct":
                continue
            if kind == "train":
                sample = raw["tasks"][k]
                teacher = raw["records"][k]["logits"]
            else:
                sample = prior["tasks"][k]
                teacher = prior["records"][k]["parent"]["digits"]
            check(sample["prefix"] == PLAIN+str(q["expected"])[:-1], "teacher prefix mismatch")
            answers = {a:q["outputs"][a]["formatted"]["observed"] for a in TRIALS}
            tasks[k] = dict(pool=kind, prefix=sample["prefix"], input_tokens=sample["input_tokens"],
                            expected=q["expected"], decoded=answers, teacher=teacher)
    check(len(tasks) == 29 and sum(q["pool"] == "train" for q in tasks.values()) == 22, "coverage")
    meta = dict(scope="Only the parent-correct subset. Prefix supplied, no new answer or gate.",
                script=sha(Path(__file__)), plan=sha(PLAN), digits=raw["digits"],
                temperature=cfg["temperature"], adapters=dev["adapters"],
                reports=[sha(root/("scores/"+n+".json")) for n in ("retention","seen")])
    return meta, tasks


def measure(root, snapshot, previous, meta, tasks):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256, read_cases as with_images
    from measure_gap_digits import query

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "expected CUDA BF16")
    check(snapshot.name == MODEL_REVISION and sha(snapshot/"model.safetensors") == WEIGHTS_SHA256,
          "wrong model")
    proc = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    tok = lambda text: proc.tokenizer.encode(text, add_special_tokens=False)
    digits = meta["digits"]
    batches = {}
    for pool, here, ref in (("train",root/"data",root/"data"),
                            ("seen",previous/"transfer/data",V26/"transfer/data")):
        filename = "manifest.jsonl" if pool == "train" else MANIFEST
        check(sha(here/filename) == sha(ref/filename), "input panel changed")
        for q, img in with_images(here/filename):
            k = q["case_id"]
            if k not in tasks:
                continue
            item = tasks[k]
            p = item["prefix"]
            check(pool == item["pool"] and k not in batches and
                  all(tok(p+str(i)) == tok(p)+[digits[i]] for i in range(10)), "wrong boundary")
            inputs,_ = query(proc,dict(prefix=p,gold_digit="0",wrong_digit="1"),
                             q["question"],img,item["input_tokens"])
            check(inputs["image_grid_thw"][0].tolist() == [1,30,48], "grid changed")
            batches[k] = inputs
    check(tasks.keys() == batches.keys(), "incomplete inputs")
    records = {k:{} for k in tasks}
    for arm in TRIALS:
        adapter = root/"train"/arm/"adapter"
        check(all(sha(adapter/k) == h for k,h in meta["adapters"][arm].items()), "wrong weights")
        model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot, local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        model = PeftModel.from_pretrained(model,adapter,local_files_only=True).eval()
        with torch.inference_mode():
            for k,batch in batches.items():
                x = model(**{n:v.to("cuda:0") for n,v in batch.items()},
                          use_cache=False,logits_to_keep=1).logits[0,-1].float()
                check(torch.isfinite(x).all().item(), "nonfinite output")
                records[k][arm] = dict(logits=x[digits].tolist(),peak=x.max().item(),top=x.argmax().item())
        del model,x
        gc.collect()
        torch.cuda.empty_cache()
    return records


def summarize(meta, tasks, records):
    check(tasks.keys() == records.keys(), "record coverage")
    ids = meta["digits"]
    items = {}
    for k,q in tasks.items():
        check(set(records[k]) == set(TRIALS), "arm mismatch")
        items[k] = {}
        for arm in TRIALS:
            item = records[k][arm]
            scores, peak, top = item["logits"], item["peak"], item["top"]
            check(len(scores) == 10 and type(top) is int and math.isfinite(peak) and
                  all(math.isfinite(v) and v <= peak for v in scores) and
                  (top not in ids or scores[ids.index(top)] == peak), "invalid scores")
            observed = q["decoded"][arm]
            same_prefix = type(observed) is int and str(observed)[:-1] == str(q["expected"])[:-1]
            gap = reference_penalty(scores,q["teacher"],meta["temperature"])
            items[k][arm] = dict(scaled_kl=gap, top_digit=ids.index(top) if top in ids else None,
                                 same_prefix=same_prefix, agrees=same_prefix and ids[observed%10] == top)
    summary = {}
    for pool in ("train","seen"):
        keys = [k for k,q in tasks.items() if q["pool"] == pool]
        check(keys, "empty pool")
        dist = {a:[items[k][a]["scaled_kl"] for k in keys] for a in TRIALS}
        a,b = dist["plain"],dist["digit"]
        summary[pool] = dict(n=len(keys),closer=sum(y<x for x,y in zip(a,b,strict=True)),
                             equal=sum(y==x for x,y in zip(a,b,strict=True)),
                             arms={m:dict(mean=mean(x),median=median(x),
                                  prefix_changes=[k for k in keys if not items[k][m]["same_prefix"]],
                                  discrepancies=[k for k in keys if items[k][m]["same_prefix"]
                                                 and not items[k][m]["agrees"]])
                                   for m,x in dist.items()})
    return dict(items=items, groups=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    meta,tasks = inputs(args.root)
    folder = args.root/"scores"
    if args.replay:
        cells = load(folder/"drift.json")["records"]
    else:
        check(args.model_snapshot and args.previous, "model and v26 images required")
        cells = measure(args.root,args.model_snapshot.resolve(),args.previous,meta,tasks)
    report = dict(meta=meta,tasks=tasks,records=cells,**summarize(meta,tasks,cells))
    archive(folder,{"drift.json":encode(report)},args.replay)
    print(report["groups"])
