"""Restricted six-answer diagnostic, calibrated using only the 48 training images.

Use one causal pass per image. Logits immediately before the fixed digit 1
cover the first digit, the next position distinguishes 10 and 11. The decoder
does not see tick metadata, differences, bounding boxes, or other test images.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

from transfer_layout_v19 import P, archive, check, encode, lines, load, read, read_cases, sha
from train_half_v32 import PREFIX, TOKENS, V29, development
from prefix_triad_v23 import PLAIN

ARMS = ("parent","plain","contrast")
VALUES = (4,5,6,9,10,11)
ITERATIONS = 120


def metadata(root):
    report = development(root,True)
    return dict(adapters=report["adapters"],plan=report["plan"],script=sha(Path(__file__)),
                sources={n:sha(P/n) for n in ("run_baseline.py","measure_gap_digits.py","run_text_v9.py")},
                manifests={k:sha(root/"data"/(k+".jsonl")) for k in ("manifest","probe")})


def measure(root,snapshot,parent):
    import torch
    import peft
    from safetensors.torch import load_file
    from run_baseline import (AutoProcessor, Qwen3VLForConditionalGeneration, MODEL_REVISION,
                              WEIGHTS_SHA256, read_cases as with_images)
    from run_text_v9 import verify_tensors
    from measure_gap_digits import query

    meta = metadata(root)
    check(not (root/"digits").exists() and snapshot.name==MODEL_REVISION and
          sha(snapshot/"model.safetensors")==WEIGHTS_SHA256 and torch.cuda.is_available()
          and torch.cuda.is_bf16_supported(),"unexpected model or reused output")
    folders = {m:parent if m=="parent" else root/"train"/m/"adapter" for m in ARMS}
    for m,folder in folders.items():
        check(all(sha(folder/name)==d for name,d in meta["adapters"][m].items()),"adapter mismatch")
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                                            attn_implementation="sdpa",device_map={"":"cuda:0"})
    model = peft.PeftModel.from_pretrained(base,parent,local_files_only=True).eval()
    numbered = {}
    fixed = dict(prefix=PLAIN+"1",gold_digit="0",wrong_digit="1")
    with torch.inference_mode():
        for m,folder in folders.items():
            weights = load_file(folder/"adapter_model.safetensors")
            if m!="parent":
                peft.set_peft_model_state_dict(model,weights,adapter_name="default")
            verify_tensors(peft.get_peft_model_state_dict(model,save_embedding_layers=False),weights,torch.equal)
            model.eval()
            for name,source in (("fit","manifest"),("probe","probe")):
                raw = read_cases(root/name/m/"predictions.jsonl")
                for q,image in with_images(root/"data"/(source+".jsonl")):
                    k = q["case_id"]
                    count = raw[k]["input_tokens"]
                    data,_ = query(proc,fixed,q["question"],image,count)
                    check(data.input_ids[0,count:].tolist()==PREFIX+[TOKENS[1]] and
                          data.image_grid_thw.tolist()==[[1,30,48]],"prefix mismatch")
                    out = model(**data.to("cuda:0"),use_cache=False,logits_to_keep=2)
                    v = out.logits[0].float()
                    check(v.size(0)==2 and torch.isfinite(v).all().item(),"invalid scores")
                    numbered.setdefault(k,{})[m] = v[:,TOKENS[:10]].tolist()
            print(m,len(numbered),flush=True)
    archive(root/"digits",{"scores.json":encode(dict(meta=meta,values=numbered))},False)


def logsum(scores):
    a = max(scores)
    return a+math.log(sum(math.exp(s-a) for s in scores))


def six(data):
    check(len(data)==2 and all(len(row)==10 and all(map(math.isfinite,row)) for row in data),"bad logits")
    first,next_digit = data
    norm = logsum(next_digit[:2])
    return [first[k] for k in VALUES[:4]]+[first[1]+v-norm for v in next_digit[:2]]


def calibrate(train):
    # Fit intercepts to the training class prior by iterative proportional fitting.
    # No metadata or logits from the held-out images enter this function.
    hist = Counter(y for _,y in train)
    check(hist=={v:8 for v in VALUES},"unexpected training labels")
    scores = [six(z) for z,_ in train]
    bias = [0.]*6
    for _ in range(ITERATIONS):
        sums = [0.]*6
        for row in scores:
            scaled = [v+b for v,b in zip(row,bias,strict=True)]
            logz = logsum(scaled)
            for j,s in enumerate(scaled):
                sums[j] += math.exp(s-logz)
        bias = [b+math.log(hist[v]/s) for b,v,s in zip(bias,VALUES,sums,strict=True)]
        avg = sum(bias)/len(bias)
        bias = [b-avg for b in bias]
    return bias


def choose(raw,bias):
    adjusted = [s+b for s,b in zip(six(raw),bias,strict=True)]
    return VALUES[max(range(len(VALUES)),key=adjusted.__getitem__)]


def review(root,replay):
    from score_half_v32 import score
    score(root,True)
    path = root/"digits/scores.json"
    data = load(path)
    rows = read(root/"scores/half.jsonl")
    train = read(root/"data/manifest.jsonl")
    probe = read(root/"data/probe.jsonl")
    values = data["values"]
    check(data["meta"]==metadata(root) and list(values)==[q["case_id"] for q in train+probe] and
          all(set(scores)==set(ARMS) for scores in values.values()),"evidence mismatch")
    raw = {q["case_id"]:q["outputs"] for q in rows}
    coeffs = {m:calibrate([(values[q["case_id"]][m],q["expected"]) for q in train]) for m in ARMS}
    preds = []
    for q in probe:
        k = q["case_id"]
        item = dict(case_id=k,expected=q["expected"],regime=q["regime"],scene=q["scene"])
        for m in ARMS:
            item[m] = dict(native=raw[k][m]["formatted"]["status"]=="correct",
                           restricted=choose(values[k][m],[0.]*6),calibrated=choose(values[k][m],coeffs[m]))
        preds.append(item)
    report = dict(scope="Post hoc answer-only experiment on a known six-value task. Units and JSON "
                        "are not generated. No weight selection, no promotion, no transfer score.",
                  scores=sha(path),script=sha(Path(__file__)),half=sha(root/"scores/half.jsonl"),
                  prefix=PLAIN+"1",forwards=len(values)*len(ARMS),candidates=VALUES,iterations=ITERATIONS,
                  intercepts=coeffs,groups={})
    for name in ("all","non_center","half","below","above"):
        part = [q for q in preds if name=="all" or q["regime"]==name
                or (name=="non_center" and q["regime"]!="half")]
        block = report["groups"][name] = dict(n=len(part),models={})
        for m in ARMS:
            native = [q[m]["native"] for q in part]
            hits = [q[m]["calibrated"]==q["expected"] for q in part]
            block["models"][m] = dict(native=sum(native),calibrated=sum(hits),
                restricted=sum(q[m]["restricted"]==q["expected"] for q in part),
                gained=sum(not a and b for a,b in zip(native,hits)),lost=sum(a and not b for a,b in zip(native,hits)))
    archive(root/"scores",{"decoder.json":encode(report),"decoder.jsonl":lines(preds)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--model-snapshot",type=Path)
    cli.add_argument("--parent",type=Path)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.model_snapshot and args.parent and not args.replay:
        measure(args.root,args.model_snapshot.resolve(),args.parent.resolve())
    elif args.model_snapshot or args.parent:
        cli.error("provide both inputs only to measure")
    result = review(args.root,args.replay)
    for k,b in result["groups"].items():
        print(k,b["models"]["contrast"])
