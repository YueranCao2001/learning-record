"""First-digit logits under the supervised prefix, restricted to training images."""
import argparse
import gc
import math
from pathlib import Path
from statistics import median

from build_guard_v24 import verify
from prefix_triad_v23 import PLAIN
from transfer_layout_v19 import (REFERENCE, REF_SHA, P, archive, check, encode, load,
                                 read_cases, read_run, sha)

PARENT = P/"results/2026-12-17/layer-v21/variants/late/receipt.json"
PREVIOUS = P/"triad-plan-v23.json"


def source(root, images):
    manifest = root/"data/manifest.jsonl"
    rows,_ = verify(root,images=images)
    check(len(rows)==96 and all(q["split"]=="train" and q["task"]=="difference" and
          q["value_labels"] is True and type(q["expected"]) is int and q["expected"]>0
          for q in rows), "training-only chart set required")
    parent = load(PARENT)["artifact_sha256"]
    check(sha(PREVIOUS)=="125172e554ef8916ccc280dfda6d353eb1f08d726efcf4ed29da8fd3cd11aea3"
          and parent==load(PREVIOUS)["parent"], "wrong parent")
    check(sha(REFERENCE)==REF_SHA,"reference changed")
    return rows,dict(manifest=sha(manifest), audit=sha(root/"data/audit.json"),parent=parent,
                     prefix=PLAIN, reference=REF_SHA,
                     scripts={f:sha(P/(f+".py")) for f in ("profile_guard_v24","build_guard_v24",
                              "measure_gap_digits","prefix_triad_v23","run_baseline")})


def measure(root,snapshot,start):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256, read_cases as images
    from measure_gap_digits import query
    from PIL import Image
    from run_baseline import SYSTEM_PROMPT

    rows,meta = source(root,True)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16")
    check(snapshot.name==MODEL_REVISION and sha(snapshot/"model.safetensors")==WEIGHTS_SHA256,
          "unexpected snapshot")
    check(all(sha(start/f)==h for f,h in meta["parent"].items()),"parent drift")
    manifest = root/"data/manifest.jsonl"
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    ids = lambda s:proc.tokenizer.encode(s,add_special_tokens=False)
    digits = [ids(str(i))[0] for i in range(10)]
    check(len(set(digits))==10 and all(ids(PLAIN+str(i))==ids(PLAIN)+[digits[i]] for i in range(10)),
          "non-atomic digit")
    requests = []
    records = {}
    for q,image in images(manifest):
        key = q["case_id"]
        messages = [{"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT}]},
                    {"role":"user","content":[{"type":"image"},{"type":"text","text":q["question"]}]}]
        prompt = proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        with Image.open(image) as im:
            original = proc(text=[prompt],images=[im.convert("RGB")],return_tensors="pt")
        n = original.input_ids.shape[1]
        batch,_ = query(proc,dict(prefix=PLAIN,gold_digit="0",wrong_digit="1"),q["question"],image,n)
        check(batch.image_grid_thw[0].tolist()==[1,30,48] and
              torch.equal(batch.input_ids[:,:n],original.input_ids),"prompt mismatch")
        records[key] = dict(input_tokens=n)
        requests.append((key,batch))
    for arm in ("base","parent"):
        model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        if arm=="parent":
            model = PeftModel.from_pretrained(model,start,local_files_only=True).eval()
        with torch.inference_mode():
            for key,batch in requests:
                scores = model(**{k:v.to("cuda:0") for k,v in batch.items()},
                               use_cache=False,logits_to_keep=1).logits[0,-1].float()
                check(torch.isfinite(scores).all().item(),"invalid logits")
                records[key][arm] = scores[digits].tolist()
        print(arm,len(requests),"training forwards",flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    archive(root/"teacher-margins",{"digits.json":encode(dict(meta=meta,digits=digits,records=records))},False)


def margin(values,digit):
    check(len(values)==10 and all(math.isfinite(x) for x in values) and 0<=digit<10, "invalid scores")
    return values[digit]-max(v for i,v in enumerate(values) if i!=digit)


def summarize(rows,raw,answers,layout):
    records = raw["records"]
    check(len(raw["digits"])==len(set(raw["digits"]))==10 and
          set(records)==set(answers)==set(layout)=={q["case_id"] for q in rows},"coverage")
    protected, detail = [], []
    for q in rows:
        k = q["case_id"]
        item = records[k]
        check(item["input_tokens"]==layout[k], "prompt length mismatch")
        digit = int(str(q["expected"])[0])
        eligible = answers[k]["formatted"]["status"]=="correct"
        if eligible:
            protected.append(k)
        detail.append(dict(case_id=k,expected=q["expected"],step=q["tick_step"],protect=eligible,
                           observed=answers[k]["formatted"]["observed"],digit=digit,
                           base=margin(item["base"],digit),parent=margin(item["parent"],digit)))
    check(bool(protected),"no teacher-correct train examples")
    by_step = {}
    for step in sorted({q["step"] for q in detail}):
        cell = [q for q in detail if q["step"]==step]
        by_step[str(step)] = dict(n=len(cell),correct=sum(q["protect"] for q in cell))
    scores = {}
    for arm in ("base","parent"):
        x = [q[arm] for q in detail if q["protect"]]
        scores[arm] = dict(min=min(x),median=median(x),max=max(x),negative=sum(v<0 for v in x),
                           ties=x.count(0),below_one=sum(v<1 for v in x))
    return dict(protected=protected,by_step=by_step,margin_on_protected=scores,detail=detail)


def profile(root,replay):
    rows,meta = source(root,False)
    manifest = root/"data/manifest.jsonl"
    path = root/"teacher-margins/digits.json"
    raw = load(path)
    check(raw["meta"]==meta,"measurement sources changed")
    answers,layout,run = read_run(root/"teacher",read_cases(manifest),load(REFERENCE),None,manifest)
    report = dict(run=run,meta=meta,raw=sha(path),**summarize(rows,raw,answers,layout))
    archive(root/"teacher-margins",{"profile.json":encode(report)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.parent and args.model_snapshot and not args.replay:
        measure(args.root,args.model_snapshot.resolve(),args.parent)
    elif not args.parent and not args.model_snapshot:
        result = profile(args.root,args.replay)
        print(result["by_step"],result["margin_on_protected"])
    else:
        parser.error("specify both training paths or neither")
