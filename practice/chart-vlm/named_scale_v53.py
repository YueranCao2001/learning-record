"""Disentangle order and additional named values on the 32 paired training scenes."""
import argparse
from copy import deepcopy
from hashlib import file_digest
from pathlib import Path
import time

import text_scale_v53 as control
from text_scale_v53 import archive, check, encode, format_chart_output, lines, load, parse_output, read, sha


def prompts(root):
    charts, pairs = control.cases(root/"data/text.jsonl")
    out = []
    for i,q in enumerate(pairs):
        chart = charts[6*i+2]
        names, values = chart["labels"], chart["values"]
        check(len(set(names)) == len(values) == 5 and chart["scene"] == q["scene"], "invalid source")
        targets = [names.index(name) for name in q["operand_labels"]]
        check([values[j] for j in targets] == q["operands"], "wrong operands")
        question = q["question"].split("。")[-1]

        def phrase(indices):
            return "，".join(f'{names[j]}有{values[j]}{q["unit"]}' for j in indices)+"。"+question

        check(phrase(targets) == q["question"], "wording differs from two-number control")
        for mode, indices in (("ordered",sorted(targets)), ("five",range(5))):
            out.append(dict(q, case_id=q["pair_id"]+"-"+mode, condition=mode,
                            high_first=targets[0] < targets[1], question=phrase(indices)))
    check(len({q["case_id"] for q in out}) == 64, "missing conditions")
    return out


def inputs(root):
    ref = load(root/"text/parent/run-receipt.json")
    check(ref["adapter_sha256"] == load(root.parent/"mid-v50/train/mid/train-receipt.json")["artifact_sha256"],
          "wrong parent")
    return ref


def infer(root, snapshot, adapter):
    import torch
    from peft import PeftModel
    import run_baseline as core
    out = root/"named/parent"
    qs = prompts(root)
    ref = inputs(root)
    check(not out.exists() and torch.cuda.is_available(), "require a new run and CUDA")
    check(snapshot.name == core.MODEL_REVISION == ref["revision"] and core.MODEL_ID == ref["model_id"],
          "wrong snapshot")
    with (snapshot/"model.safetensors").open("rb") as f:
        check(file_digest(f,"sha256").hexdigest() == core.WEIGHTS_SHA256 == ref["weight_sha256"],"weight drift")
    check(all(sha(adapter/k)==h for k,h in ref["adapter_sha256"].items()), "wrong adapter")
    check(ref["model_config"] == dict(dtype="bfloat16",attention="sdpa",batch_size=1) and
          ref["generation"] == dict(do_sample=False,use_model_defaults=False,max_new_tokens=core.MAX_NEW_TOKENS,
                                     system_prompt=core.SYSTEM_PROMPT), "different inference settings")
    processor = core.AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base = core.Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"})
    model = PeftModel.from_pretrained(base,adapter,local_files_only=True).eval()
    generation = deepcopy(model.generation_config)
    generation.do_sample = False
    generation.temperature = generation.top_k = generation.top_p = None
    generation.max_new_tokens = core.MAX_NEW_TOKENS
    archive(out,{"manifest.jsonl":lines(qs)},False)
    with torch.inference_mode(),(out/"predictions.jsonl").open("xb") as stream:
        for q in qs:
            msg = control.messages(q["question"],core.SYSTEM_PROMPT)
            prompt = processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
            batch = processor(text=[prompt],return_tensors="pt").to("cuda:0")
            check("pixel_values" not in batch and "image_grid_thw" not in batch,"unexpected image")
            n = batch.input_ids.shape[1]
            torch.cuda.synchronize()
            start = time.perf_counter()
            generated = model.generate(**batch,generation_config=generation,use_model_defaults=False)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            tokens = generated[0,n:]
            result = processor.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            stream.write(lines([dict(case_id=q["case_id"], output=result, input_tokens=n,
                                     generated_tokens=len(tokens), generation_seconds=round(seconds,4))]))
            stream.flush()
            print(q["case_id"],flush=True)
    record = {k:ref[k] for k in ("model_id","revision","weight_sha256","adapter_sha256","generation","model_config")}
    record.update(manifest_sha256=sha(out/"manifest.jsonl"), cases=len(qs),
                  predictions_sha256=sha(out/"predictions.jsonl"), runner_sha256=sha(Path(__file__)),
                  control_receipt=sha(root/"text/parent/run-receipt.json"))
    archive(out,{"run-receipt.json":encode(record)},False)


def score(root,replay):
    out = root/"named/parent"
    ref = inputs(root)
    run = load(out/"run-receipt.json")
    qs = prompts(root)
    check(lines(qs) == (out/"manifest.jsonl").read_bytes() and run["cases"] == 64 and
          run["manifest_sha256"] == sha(out/"manifest.jsonl") and
          run["predictions_sha256"] == sha(out/"predictions.jsonl") and
          run["runner_sha256"] == sha(Path(__file__)) and
          run["control_receipt"] == sha(root/"text/parent/run-receipt.json"),"changed input or runner")
    check(all(run[k]==ref[k] for k in ("model_id","revision","weight_sha256","adapter_sha256",
                                       "generation","model_config")), "mismatched run")
    answers = read(out/"predictions.jsonl")
    data = read(root/"text/parent/study.jsonl")
    check(len(data)==32, "missing comparisons")
    for q,pred in zip(qs,answers,strict=True):
        item = data[q["scene"]-1]
        check(q["case_id"] == pred["case_id"] and item["operands"] == q["operands"],"changed order")
        try:
            value = format_chart_output(pred["output"])
        except ValueError:
            value = ""
        item[q["condition"]] = parse_output(q,value)
        item["high_first"] = q["high_first"]
    def hits(group):
        return dict(n=len(group),
                    direct=sum(q["text"]["formatted"]["status"]=="correct" for q in group),
                    ordered=sum(q["ordered"]["status"]=="correct" for q in group),
                    five=sum(q["five"]["status"]=="correct" for q in group),
                    lost=sum(q["ordered"]["status"]=="correct" and q["five"]["status"]!="correct" for q in group),
                    gained=sum(q["ordered"]["status"]!="correct" and q["five"]["status"]=="correct" for q in group))
    result = dict(scope="Diagnostic only. Same v50 parent. No checkpoint selection.",
                  all=hits(data),high_first=hits([q for q in data if q["high_first"]]),
                  low_first=hits([q for q in data if not q["high_first"]]))
    archive(out,{"summary.json":encode(result),"comparison.jsonl":lines(data)},replay)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.model_snapshot and args.adapter and not args.replay:
        infer(args.root,args.model_snapshot,args.adapter)
    elif not args.model_snapshot and not args.adapter:
        score(args.root,args.replay)
    else:
        parser.error("Supply both model and adapter to infer, or neither to score")
