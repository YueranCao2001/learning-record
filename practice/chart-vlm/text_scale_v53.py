"""Optional v53 text arithmetic probes. Never use these scores in model selection."""
import argparse
from copy import deepcopy
from hashlib import file_digest
from pathlib import Path
import platform
import time

from build_scale_v53 import P, archive, build, check, encode, lines, load, read, sha
from score_difference_v2 import parse_output
from format_chart_output import format_chart_output

BASELINE="1b9a838e8fff6f4d74088731dc671c8cafe1b455eb53eb7ef89f5e9118bc3860"


def cases(manifest):
    check(sha(P/"run_baseline.py")==BASELINE,"pinned baseline changed")
    check(manifest.name=="text.jsonl" and manifest.parent.name=="data","expected v53 data/text.jsonl")
    charts=build(manifest.parent.parent)
    probes=read(manifest)
    check(all(q["split"]=="diagnostic" and "image_path" not in q for q in probes),
          "diagnostic text probes required")
    return charts,probes


def messages(question,system):
    return [{"role":"system","content":[{"type":"text","text":system}]},
            {"role":"user","content":[{"type":"text","text":question}]}]


def run(args):
    import torch
    import run_baseline as core
    snapshot=args.model_snapshot.resolve()
    _,probes=cases(args.manifest)
    check(not args.output.exists() and snapshot.name==core.MODEL_REVISION and
          torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"output, revision or GPU mismatch")
    with (snapshot/"model.safetensors").open("rb") as f:
        weight_sha=file_digest(f,"sha256").hexdigest()
    check(weight_sha==core.WEIGHTS_SHA256,"wrong model weights")
    processor=core.AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=core.Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    adapter=None
    if args.adapter:
        from peft import PeftModel
        cfg=load(args.adapter/"adapter_config.json")
        check((cfg["base_model_name_or_path"],cfg["revision"])==(core.MODEL_ID,core.MODEL_REVISION),
              "adapter revision drift")
        adapter={k:sha(args.adapter/k) for k in ("adapter_config.json","adapter_model.safetensors")}
        model=PeftModel.from_pretrained(model,args.adapter,local_files_only=True).eval()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    generation=deepcopy(model.generation_config)
    generation.do_sample=False
    generation.temperature=generation.top_k=generation.top_p=None
    generation.max_new_tokens=core.MAX_NEW_TOKENS
    args.output.mkdir(parents=True)
    with (args.output/"predictions.jsonl").open("xb") as f,torch.inference_mode():
        for q in probes:
            prompt=processor.apply_chat_template(messages(q["question"],core.SYSTEM_PROMPT),
                                                  tokenize=False,add_generation_prompt=True)
            batch=processor(text=[prompt],return_tensors="pt")
            check(not {"pixel_values","image_grid_thw"}.intersection(batch),"unexpected image input")
            batch=batch.to("cuda:0")
            n=batch.input_ids.shape[1]
            torch.cuda.synchronize()
            then=time.perf_counter()
            tokens=model.generate(**batch,generation_config=generation,use_model_defaults=False)
            torch.cuda.synchronize()
            duration=time.perf_counter()-then
            tail=tokens[0,n:]
            output=processor.tokenizer.decode(tail,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            val=dict(case_id=q["case_id"],output=output,input_tokens=n,generated_tokens=len(tail),
                     image_grid_thw=[],generation_seconds=round(duration,4))
            f.write(lines([val]))
            f.flush()
            print(q["case_id"],n,"input /",len(tail),"generated",flush=True)
    props=torch.cuda.get_device_properties(0)
    receipt=dict(model_id=core.MODEL_ID,revision=core.MODEL_REVISION,weight_sha256=weight_sha,
                 manifest_sha256=sha(args.manifest),runner_sha256=sha(Path(__file__)),
                 baseline_sha256=BASELINE,modality="text_only",scope="v53 training operand diagnostic only",
                 software=dict(python=platform.python_version(),torch=torch.__version__,
                               torchvision=core.torchvision.__version__,transformers=core.transformers.__version__,
                               pillow=core.PIL.__version__,torch_cuda=torch.version.cuda),
                 model_config=dict(dtype="bfloat16",attention="sdpa",batch_size=1),
                 generation=dict(do_sample=False,use_model_defaults=False,max_new_tokens=core.MAX_NEW_TOKENS,
                                 system_prompt=core.SYSTEM_PROMPT),cases=len(probes),model_load_seconds=round(elapsed,4),
                 gpu=props.name,gpu_total_bytes=props.total_memory,
                 cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                 memory_interval="after CPU processor initialization, from before model load through final generation")
    if adapter:
        receipt["adapter_sha256"]=adapter
    archive(args.output,{"run-receipt.json":encode(receipt)},False)


def results(folder,manifest,rows,reference=None):
    rec=load(folder/"run-receipt.json")
    preds=read(folder/"predictions.jsonl")
    text=reference is None
    check(rec["manifest_sha256"]==sha(manifest) and rec["cases"]==len(rows)==len(preds) and
          rec["runner_sha256"]==(sha(Path(__file__)) if text else BASELINE),"wrong run")
    check(rec["generation"]["do_sample"] is False and rec["generation"]["max_new_tokens"]==64,
          "expected greedy generation")
    if text:
        check(rec["modality"]=="text_only" and rec["baseline_sha256"]==BASELINE,"expected text mode")
    else:
        for k in ("model_id","revision","weight_sha256","model_config","generation","adapter_sha256"):
            check(rec.get(k)==reference.get(k),"unmatched runs: "+k)
    scores={}
    for q,r in zip(rows,preds,strict=True):
        check(q["case_id"]==r["case_id"] and len(r["image_grid_thw"])==(0 if text else 3),"mismatched answer")
        try:
            answer=format_chart_output(r["output"])
        except ValueError:
            answer=""
        scores[q["case_id"]]=dict(raw=parse_output(q,r["output"]),formatted=parse_output(q,answer))
    return rec,scores


def score(manifest,output,images=None,replay=False):
    charts,probes=cases(manifest)
    rec,txt=results(output,manifest,probes)
    visual={}
    if images:
        _,visual=results(images,manifest.parent/"manifest.jsonl",charts,rec)
    def correct(result):
        return result["formatted"]["status"]=="correct"
    def evidence(folder):
        return {k:sha(folder/k) for k in ("run-receipt.json","predictions.jsonl")}
    paired=[]
    for i,q in enumerate(probes):
        val=dict(scene=q["scene"],operands=q["operands"],difference=q["expected"],unit=q["unit"],
                 text=txt[q["case_id"]])
        if images:
            for view,offset in (("coarse",0),("dense",3)):
                block=charts[6*i+offset:6*i+offset+3]
                check(block[-1]["operands"]==q["operands"] and block[-1]["scene"]==q["scene"] and
                      block[-1]["view"]==view,"unpaired charts")
                h,l,d=[visual[x["case_id"]] for x in block]
                val[view]=dict(high=h,low=l,direct=d,both_reads=correct(h) and correct(l))
        paired.append(val)
    report=dict(scope="Training-source diagnostic. No acceptance or selection effect.",cases=len(probes),
                text_raw=sum(q["raw"]["status"]=="correct" for q in txt.values()),
                text_correct=sum(correct(q) for q in txt.values()),text_run=evidence(output))
    if images:
        report["image_run"]=evidence(images)
        for view in ("coarse","dense"):
            report[view]=dict(reads=sum(correct(q[view][k]) for q in paired for k in ("high","low")),
                              both_reads=sum(q[view]["both_reads"] for q in paired),
                              direct=sum(correct(q[view]["direct"]) for q in paired),
                              text_right_direct_wrong=sum(correct(q["text"]) and not correct(q[view]["direct"])
                                                          for q in paired))
    archive(output,{"study.json":encode(report),"study.jsonl":lines(paired)},replay)
    print(report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--score",action="store_true")
    parser.add_argument("--images",type=Path,help="run_baseline output on the matching training charts")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.model_snapshot and not (args.score or args.replay or args.images):
        run(args)
    elif (args.score or args.replay) and not (args.model_snapshot or args.adapter):
        score(args.manifest,args.output,args.images,args.replay)
    else:
        parser.error("use --model-snapshot [--adapter] to infer or --score [--images] [--replay] to compare")
