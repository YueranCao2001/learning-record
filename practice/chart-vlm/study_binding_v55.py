"""Compare fixed endpoints on the existing five-item diagnostic, never select a model."""
import argparse
from copy import deepcopy
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from time import perf_counter

from named_scale_v53 import prompts
from score_binding_v55 import DAY, archive, check, encode, lines, load, read, sha, verify_saved
from text_scale_v53 import messages, parse_output, format_chart_output

ARMS = {"v48":"contrast-v48/train/contrast", "v55":"bind-v55/train/s064",
        "v56":"joint-v56/train/s064", "v57":"replay-v57/train/s032"}
SOURCE = DAY/"scale-v53"
CONTROL = SOURCE/"named/parent/manifest.jsonl"


def tasks():
    cases=prompts(SOURCE)
    check(lines(cases)==CONTROL.read_bytes(),"named source changed")
    questions=[q for q in cases if q["condition"]=="five"]
    check(len(questions)==len({q["case_id"] for q in questions})==32,"incomplete diagnostic")
    for name in ("bind-v55","joint-v56","replay-v57"):
        check((DAY/name/"scores/checkpoints.json").is_file(),"finish development before diagnostics")
    return questions


def setup():
    base=load(SOURCE/"named/parent/run-receipt.json")
    settings={k:base[k] for k in ("model_id","revision","weight_sha256","model_config","generation")}
    weights={key:load(DAY/path/"train-receipt.json")["artifact_sha256"] for key,path in ARMS.items()}
    check(len({d["adapter_model.safetensors"] for d in weights.values()})==4,"coincident adapters")
    return dict(scope="Post hoc. Fixed last training step for every arm. No effect on gates or ranking.",
                adapters=weights,program=sha(Path(__file__)),control=sha(CONTROL),**settings)


def infer(folder,snapshot,weights):
    import peft
    import torch
    import run_baseline as core
    cases,config=tasks(),setup()
    check(not folder.exists() and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"output or CUDA")
    check(snapshot.name==core.MODEL_REVISION==config["revision"] and config["model_id"]==core.MODEL_ID
          and config["generation"]==dict(do_sample=False,use_model_defaults=False,max_new_tokens=core.MAX_NEW_TOKENS,
                                         system_prompt=core.SYSTEM_PROMPT)
          and config["model_config"]==dict(dtype="bfloat16",attention="sdpa",batch_size=1),"changed config")
    with (snapshot/"model.safetensors").open("rb") as stream:
        check(file_digest(stream,"sha256").hexdigest()==config["weight_sha256"]==core.WEIGHTS_SHA256,"snapshot")
    for path in ARMS.values():
        verify_saved(weights/path/"adapter",load(DAY/path/"train-receipt.json"))
    processor=core.AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base=core.Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"})
    generation=deepcopy(base.generation_config)
    generation.do_sample=False
    generation.temperature=generation.top_k=generation.top_p=None
    generation.max_new_tokens=core.MAX_NEW_TOKENS
    inputs=[]
    for case in cases:
        prompt=processor.apply_chat_template(messages(case["question"],core.SYSTEM_PROMPT),
                                             tokenize=False,add_generation_prompt=True)
        batch=processor(text=[prompt],return_tensors="pt")
        check("pixel_values" not in batch and "image_grid_thw" not in batch,"unexpected image")
        inputs.append(batch.to("cuda:0"))
    folder.mkdir(parents=True)
    model=None
    with torch.no_grad(),(folder/"predictions.jsonl").open("xb") as stream:
        for key,path in ARMS.items():
            local=str(weights/path/"adapter")
            if model is None:
                model=peft.PeftModel.from_pretrained(base,local,adapter_name=key,local_files_only=True)
            else:
                model.load_adapter(local,adapter_name=key,local_files_only=True)
            model.set_adapter(key)
            model.eval()
            check(model.active_adapters==[key],"wrong active adapter")
            for q,batch in zip(cases,inputs,strict=True):
                n=batch.input_ids.shape[1]
                torch.cuda.synchronize()
                t=perf_counter()
                out=model.generate(**batch,generation_config=generation,use_model_defaults=False)
                torch.cuda.synchronize()
                seconds=perf_counter()-t
                tail=out[0,n:]
                text=processor.tokenizer.decode(tail,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                stream.write(lines([dict(arm=key,case_id=q["case_id"],output=text,input_tokens=n,
                                         generated_tokens=len(tail),generation_seconds=round(seconds,4))]))
                stream.flush()
            print(key,len(cases),flush=True)
    archive(folder,{"run-receipt.json":encode(dict(config,cases=128,torch=torch.__version__,peft=peft.__version__,
            predictions=sha(folder/"predictions.jsonl")))},False)


def score(folder,replay):
    cfg=load(folder/"run-receipt.json")
    check(all(cfg[k]==v for k,v in setup().items()) and cfg["predictions"]==sha(folder/"predictions.jsonl")
          and cfg["cases"]==128,"changed evidence")
    cases,answers=tasks(),read(folder/"predictions.jsonl")
    check(len(answers)==128,"partial predictions")
    charts=read(SOURCE/"data/manifest.jsonl")
    results=[]
    for i,q in enumerate(cases):
        series=charts[6*i]
        check(q["scene"]==series["scene"],"misaligned scene")
        gaps={abs(a-b) for a,b in combinations(series["values"],2)}
        outputs={}
        for j,key in enumerate(ARMS):
            row=answers[32*j+i]
            check((row["arm"],row["case_id"])==(key,q["case_id"]) and
                  row["input_tokens"]==answers[i]["input_tokens"],"prompt or arm mismatch")
            try:
                formatted=format_chart_output(row["output"])
            except ValueError:
                formatted=""
            val=parse_output(q,formatted)
            outputs[key]=dict(value=val["observed"],correct=val["status"]=="correct",
                              outside=val["observed"] not in gaps,status=val["status"])
        results.append(dict(id=q["case_id"],operands=q["operands"],expected=q["expected"],outputs=outputs))
    summary={}
    for key in ARMS:
        cases_out=[r["outputs"][key] for r in results]
        summary[key]=dict(correct=sum(r["correct"] for r in cases_out),
                          outside=sum(r["outside"] for r in cases_out),
                          false_four=sum(r["value"]==4 and not r["correct"] for r in cases_out),
                          gained=[q["id"] for q in results if q["outputs"][key]["correct"] and not q["outputs"]["v48"]["correct"]],
                          lost=[q["id"] for q in results if not q["outputs"][key]["correct"] and q["outputs"]["v48"]["correct"]])
    archive(folder,{"summary.json":encode(summary),"paired.jsonl":lines(results)},replay)
    print({k:(v["correct"],v["outside"],v["false_four"]) for k,v in summary.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.model_snapshot and args.weights and not args.replay:
        infer(args.root,args.model_snapshot,args.weights)
    elif not args.model_snapshot and not args.weights:
        score(args.root,args.replay)
    else:
        parser.error("pass both inference paths or neither")
