"""Post-verdict 2x2 prefix probe. No labels enter the forward context or decoder."""
import argparse
import gc
import math
from pathlib import Path

from transfer_layout_v19 import MANIFEST, archive, check, encode, load, read_cases, sha
from trace_triad_v23 import LOCK, right

PLAIN = '{\n  "answer": '
PREFIX = {"plain":PLAIN, "fenced":"```json\n"+PLAIN}
NATIVE = {"base":"fenced", "triad":"plain"}
TRACE = "2bfa11fffbb2612f6f0850936fb8b6ac58d7a5dcff71b28bcf761875b00b6716"
HELPER = "9888f6f9867273eaf7d292cdf4cfa6891b072f0199bd8b47ebeb7e6d8731837e"


def inputs(root):
    scores = root/"scores"
    check(sha(scores/"transfer.json")==LOCK and sha(scores/"trace.json")==TRACE, "decision changed")
    ref = load(scores/"transfer.json")
    manifest = root/"transfer/data"/MANIFEST
    cases = read_cases(manifest)
    records = read_cases(scores/"transfer.jsonl")
    check(sha(scores/"transfer.jsonl")=="e497df6e88da93b82d2caeba9276471412df36c94ac230ec891a1a9d903d84a6",
          "paired outputs changed")
    answers = {}
    for arm in NATIVE:
        folder = root/"transfer"/arm
        pinned = ref["runs"][arm]
        path = folder/"predictions.jsonl"
        rec = folder/"run-receipt.json"
        check(sha(path)==pinned["predictions"] and sha(rec)==pinned["receipt"]
              and load(rec)["manifest_sha256"]==sha(manifest), "predictions changed")
        answers[arm] = read_cases(path)
    tasks = []
    for k,q in cases.items():
        if q["task"]!="difference" or not q["value_labels"]:
            continue
        expected = q["expected"]
        observed = {arm:records[k]["outputs"][arm]["formatted"]["observed"] for arm in NATIVE}
        n = answers["base"][k]["input_tokens"]
        for arm,style in NATIVE.items():
            pred = answers[arm][k]
            check(pred["input_tokens"]==n and pred["output"].startswith(PREFIX[style]+str(observed[arm])+","),
                  "unmatched native prefix")
        tasks.append(dict(case_id=k, image=q["image_sha256"], input_tokens=n,
                          expected=expected, observed=observed,
                          lost=right(records[k],"base") and not right(records[k],"triad")))
    check(len(tasks)==48 and sum(q["lost"] for q in tasks)==5, "labelled set changed")
    helper = Path(__file__).with_name("measure_gap_digits.py")
    check(sha(helper)==HELPER, "prefix builder changed")
    meta = dict(scope="Exploratory first token only. No generation, selection or rescoring.",
                script=sha(Path(__file__)),helper=HELPER,trace=TRACE,transfer=LOCK,
                adapter=ref["adapter"],manifest=sha(manifest),prefixes=PREFIX,native=NATIVE)
    return meta,tasks


def measure(root,snapshot,meta,tasks):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256, read_cases as with_images
    from measure_gap_digits import query

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "expected CUDA BF16")
    check(snapshot.name==MODEL_REVISION and sha(snapshot/"model.safetensors")==WEIGHTS_SHA256,
          "unexpected base")
    adapter = root/"train/triad/adapter"
    check(all(sha(adapter/k)==v for k,v in meta["adapter"].items()), "unexpected adapter")
    source = {q["case_id"]:(q,image) for q,image in with_images(root/"transfer/data"/MANIFEST)}
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    ids = lambda x:proc.tokenizer.encode(x,add_special_tokens=False)
    digits = [ids(str(d))[0] for d in range(10)]
    check(len(set(digits))==10 and all(ids(prefix+str(d))==ids(prefix)+[digits[d]]
          for prefix in PREFIX.values() for d in range(10)), "non-atomic digits")
    records = {q["case_id"]:{arm:{} for arm in NATIVE} for q in tasks}
    for arm in NATIVE:
        model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        if arm=="triad":
            model = PeftModel.from_pretrained(model,adapter,local_files_only=True).eval()
        with torch.inference_mode():
            for row in tasks:
                key = row["case_id"]
                q,image = source[key]
                for style,prefix in PREFIX.items():
                    # The two dummy digits are boundary checks only. No digit is appended.
                    batch,_ = query(proc,dict(prefix=prefix,gold_digit="0",wrong_digit="1"),
                                    q["question"],image,row["input_tokens"])
                    check(batch["image_grid_thw"][0].tolist()==[1,30,48],"grid changed")
                    logits = model(**batch.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[0,-1].float()
                    check(torch.isfinite(logits).all().item(),"invalid scores")
                    records[key][arm][style] = dict(top=int(logits.argmax().item()),
                        maximum=logits.max().item(),digits=logits[digits].tolist())
        print(arm,"96 forward passes",flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return dict(meta=meta, digit_ids=digits, tasks=tasks, records=records)


def summarize(data,tasks):
    ids = data["digit_ids"]
    check(len(ids)==10 and len(set(ids))==10 and all(type(i) is int for i in ids),"digit map")
    records = data["records"]
    check(set(records)=={q["case_id"] for q in tasks} and data["tasks"]==tasks, "task mismatch")
    summary = {}
    for part,subset in (("all",tasks),("lost",[q for q in tasks if q["lost"]])):
        counts = {arm:{style:0 for style in PREFIX} for arm in NATIVE}
        mismatch = {arm:[] for arm in NATIVE}
        tops = {}
        for q in subset:
            key = q["case_id"]
            check(records[key].keys()==NATIVE.keys(),"arm mismatch")
            tops[key] = {}
            for arm,native in NATIVE.items():
                check(records[key][arm].keys()==PREFIX.keys(),"prefix mismatch")
                tops[key][arm] = {}
                for style,cell in records[key][arm].items():
                    values,top,peak = cell["digits"],cell["top"],cell["maximum"]
                    check(len(values)==10 and all(math.isfinite(v) and v<=peak for v in values)
                          and math.isfinite(peak) and type(top) is int,"invalid logits")
                    digit = ids.index(top) if top in ids else None
                    check(digit is None or values[digit]==peak,"top score mismatch")
                    counts[arm][style] += digit==int(str(q["expected"])[0])
                    tops[key][arm][style] = digit
                    if style==native and digit!=int(str(q["observed"][arm])[0]):
                        mismatch[arm].append(key)
        summary[part] = dict(n=len(subset),first_digit=counts,native_mismatch=mismatch,tops=tops)
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model-snapshot",type=Path)
    action.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    meta,tasks = inputs(args.root)
    folder = args.root/"scores"
    result = (load(folder/"prefix.json") if args.replay else
              measure(args.root,args.model_snapshot.resolve(),meta,tasks))
    check(result["meta"]==meta,"source mismatch")
    result["summary"] = summarize(result,tasks)
    archive(folder,{"prefix.json":encode(result)},args.replay)
    for k,v in result["summary"].items():
        print(k,v["first_digit"],v["native_mismatch"])
