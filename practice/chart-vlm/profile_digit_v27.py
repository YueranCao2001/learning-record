"""Record v21 late's last-digit scores only for correctly decoded training reads."""
import argparse
import math
from collections import Counter
from pathlib import Path

from build_digit_v27 import verify
from prefix_triad_v23 import PLAIN
from transfer_layout_v19 import (P, REFERENCE, REF_SHA, archive, check, encode, load,
                                 read_cases, read_run, sha)

V21 = P/"results/2026-12-17/layer-v21"


def source(root, images):
    rows, _ = verify(root, images=images)
    manifest = root/"data/manifest.jsonl"
    check(sha(REFERENCE) == REF_SHA, "baseline changed")
    parent = load(V21/"variants/late/receipt.json")["artifact_sha256"]
    check(parent == load(P/"axis-plan-v26.json")["parent"], "parent changed")
    answers, sizes, run = read_run(root/"teacher", read_cases(manifest),
                                   load(REFERENCE), parent, manifest)
    generated = read_cases(root/"teacher/predictions.jsonl")
    check(len(rows) == 96 and len(answers) == 96 and
          all(q["task"] == "read" and not q["value_labels"] and q["split"] == "train"
              and type(q["expected"]) is int and q["expected"] > 0 and
              q["top_tick"] == 10*q["tick_step"] for q in rows), "training reads only")
    check(sorted(Counter(q["expected"] % 10 for q in rows).values()) == [9]*4 + [10]*6,
          "last-digit distribution changed")
    groups = Counter((q["source_group"],q["tick_step"],q["expected"] > 8*q["tick_step"])
                     for q in rows)
    check(len(groups) == 24 and set(groups.values()) == {4}, "unbalanced strata")
    tasks = {}
    for q in rows:
        k = q["case_id"]
        result = answers[k]["formatted"]
        if result["status"] != "correct":
            continue
        number = str(q["expected"])
        check(generated[k]["output"].startswith(PLAIN + number + ","),
              "expected native JSON on eligible examples")
        tasks[k] = dict(prefix=PLAIN+number[:-1], input_tokens=sizes[k])
    check(tasks, "no correct reads to preserve")
    meta = dict(manifest=sha(manifest), audit=sha(root/"data/audit.json"), parent=parent, run=run,
                recipe=sha(P/"digit-design-v27.json"), reference=REF_SHA,
                scripts={f:sha(P/(f+".py")) for f in ("build_digit_v27","profile_digit_v27",
                         "run_baseline","measure_gap_digits","prefix_triad_v23")})
    return meta, tasks, rows, answers


def measure(root, snapshot, start):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256, read_cases as with_images
    from measure_gap_digits import query

    meta, tasks, _, _ = source(root, True)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 expected")
    check(snapshot.name == MODEL_REVISION and sha(snapshot/"model.safetensors") == WEIGHTS_SHA256,
          "wrong base")
    check(all(sha(start/k) == h for k,h in meta["parent"].items()), "wrong adapter")
    proc = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    ids = lambda s: proc.tokenizer.encode(s, add_special_tokens=False)
    digits = [ids(str(i))[0] for i in range(10)]
    model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot, local_files_only=True,
                dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"":"cuda:0"}).eval()
    model = PeftModel.from_pretrained(model, start, local_files_only=True).eval()
    records = {}
    with torch.inference_mode():
        for q,image in with_images(root/"data/manifest.jsonl"):
            key = q["case_id"]
            if key not in tasks:
                continue
            prefix = tasks[key]["prefix"]
            check(all(ids(prefix+str(i)) == ids(prefix)+[digits[i]] for i in range(10)),
                  "non-atomic digit")
            inputs,_ = query(proc,dict(prefix=prefix,gold_digit="0",wrong_digit="1"),
                             q["question"],image,tasks[key]["input_tokens"])
            check(inputs["image_grid_thw"][0].tolist() == [1,30,48], "image layout drift")
            scores = model(**inputs.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[0,-1].float()
            check(torch.isfinite(scores).all().item(), "invalid scores")
            records[key] = dict(top=scores.argmax().item(), peak=scores.max().item(),
                                logits=scores[digits].tolist())
    raw = dict(meta=meta,tasks=tasks,digits=digits,records=records)
    archive(root/"teacher-margins", {"digits.json":encode(raw)}, False)


def summarize(rows, answers, tasks, raw):
    ids, records = raw["digits"], raw["records"]
    check(len(ids) == len(set(ids)) == 10 and all(type(i) is int for i in ids)
          and tasks == raw["tasks"] and tasks.keys() == records.keys(), "eligibility drift")
    detail, mismatch = [], []
    for q in rows:
        k, d = q["case_id"], q["expected"] % 10
        result = answers[k]["formatted"]
        protected = k in tasks
        check(protected == (result["status"] == "correct"), "answer filter changed")
        entry = dict(case_id=k, expected=q["expected"], step=q["tick_step"], digit=d,
                     high=q["expected"] > 8*q["tick_step"], protect=protected,
                     observed=result["observed"])
        if protected:
            item = records[k]
            scores, peak, top = item["logits"], item["peak"], item["top"]
            check(len(scores) == 10 and type(top) is int and math.isfinite(peak)
                  and all(math.isfinite(x) and x <= peak for x in scores)
                  and (top not in ids or scores[ids.index(top)] == peak), "invalid teacher scores")
            if top != ids[d]:
                mismatch.append(k)
            entry.update(logits=scores, prefix=tasks[k]["prefix"], input_tokens=tasks[k]["input_tokens"])
        detail.append(entry)
    fields = {}
    for field in ("digit","step","high"):
        fields[field] = {str(key):dict(n=len(part),correct=sum(x["protect"] for x in part))
                         for key in sorted({q[field] for q in detail})
                         for part in [[q for q in detail if q[field] == key]]}
    return dict(protected=list(tasks),detail=detail,mismatches=mismatch,coverage=fields)


def profile(root, replay):
    meta, tasks, rows, answers = source(root, False)
    folder = root/"teacher-margins"
    raw = load(folder/"digits.json")
    check(raw["meta"] == meta, "teacher sources changed")
    report = dict(meta=meta,raw=sha(folder/"digits.json"),digits=raw["digits"],
                  **summarize(rows,answers,tasks,raw))
    archive(folder,{"profile.json":encode(report)},replay)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.parent and args.model_snapshot and not args.replay:
        measure(args.root,args.model_snapshot.resolve(),args.parent)
    elif args.parent or args.model_snapshot:
        parser.error("use --parent and --model-snapshot only for measurement")
    result = profile(args.root,args.replay)
    print("Protected",len(result["protected"]),result["coverage"],result["mismatches"])
