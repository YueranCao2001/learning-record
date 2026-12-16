"""Post-decision score of the first divergent token. No decode or model selection."""
import argparse
import gc
import math
from pathlib import Path

from score_origin_v13 import V8,V12,V3,DAY,archive,check,encode,load,read,sha,midpoint_dev

PREFIX = '{\n  "answer": '
HELPER = "9888f6f9867273eaf7d292cdf4cfa6891b072f0199bd8b47ebeb7e6d8731837e"


def training_mix():
    from train_mask_v6 import inputs
    groups = dict(full=inputs()[2]["full"],local=read(V8/"data/manifest.jsonl"),extra=read(V12/"data/both.jsonl"))
    check(sha(V8/"data/manifest.jsonl")==load(V8/"train/local/train-receipt.json")["manifest_sha256"],
          "changed local training labels")
    result = {}
    for name,items in groups.items():
        result[name] = {}
        for value in (9,10):
            subset = [r for r in items if r["task"]=="difference" and r["expected"]==value]
            result[name][str(value)] = dict(rows=len(subset),distinct_pairs=len({tuple(r["operands"]) for r in subset}),
                no_labels=sum(not r["value_labels"] for r in subset),
                crossing_100=sum(r["operands"][1]<100<=r["operands"][0] for r in subset))
    return result


def sources(root):
    decision = midpoint_dev(root,True)
    check(not decision["may_check_transfer"],"diagnostic only after both failures")
    check(sha(Path(__file__).with_name("measure_gap_digits.py"))==HELPER,"prompt builder drift")
    runs = dict(full=DAY/"mask-v6/dev/full",both=V12/"dev/both",local=V8/"dev/local",
                restart=root/"dev/restart",midpoint=root/"dev/midpoint")
    evidence = {}
    outputs = {}
    reference = load(root/"dev/restart/run-receipt.json")
    for k,path in runs.items():
        rec = load(path/"run-receipt.json")
        for field in ("revision","weight_sha256","manifest_sha256","runner_sha256","software",
                      "generation","model_config","cases"):
            check(rec[field]==reference[field],"changed original setting "+field)
        evidence[k] = dict(run=sha(path/"run-receipt.json"),answers=sha(path/"predictions.jsonl"),
                           adapter=rec["adapter_sha256"])
        outputs[k] = {r["case_id"]:r for r in read(path/"predictions.jsonl")}
    cases = read(V3/"data/dev/manifest.jsonl")
    selected = [c for c in cases if (c["task"]=="difference" and c["expected"] in (9,10))
                or c["case_id"]=="v3-dev-12-a"]
    check(len(selected)==5, "expected four numeric questions and one schema case")
    tasks = []
    for case in selected:
        key = case["case_id"]
        digit = case["task"]=="difference"
        prefix = PREFIX if digit else ""
        answers = {k:table[key]["output"] for k,table in outputs.items()}
        check(all(value.startswith(prefix) for value in answers.values()), "incompatible prefix")
        count = outputs["both"][key]["input_tokens"]
        check(all(table[key]["input_tokens"]==count for table in outputs.values()),"prompt size drift")
        tasks.append(dict(case_id=key,image_sha256=case["image_sha256"],input_tokens=count,
                          contrast="9 vs 1" if digit else "JSON opening vs bare name",
                          expected=case["expected"],prefix=prefix,answers=answers))
    meta = dict(scope="Post hoc first-token logits in BF16, not sequence probabilities or acceptance data.",
                evidence=evidence,source=sha(root/"scores/midpoint.json"),wrapper=sha(Path(__file__)),helper=HELPER,
                manifest=reference["manifest_sha256"],weight=reference["weight_sha256"],training=training_mix())
    return meta,tasks


def run(meta,tasks,args):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, read_cases
    from measure_gap_digits import query

    manifest = args.dev/"combined.jsonl"
    snapshot = args.model_snapshot.resolve()
    check(sha(manifest)==meta["manifest"] and snapshot.name==MODEL_REVISION and
          sha(snapshot/"model.safetensors")==meta["weight"],"inputs differ from the original run")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"expected CUDA BF16")
    data = {c["case_id"]:(c,p) for c,p in read_cases(manifest)}
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    tok = proc.tokenizer
    def ids(text):
        return tok.encode(text,add_special_tokens=False)
    requests = []
    for row in tasks:
        case,path = data[row["case_id"]]
        check(sha(path)==row["image_sha256"],"image drift")
        if row["prefix"]:
            a,b = "9","1"
        else:
            a,b = (tok.decode([ids(row["answers"][k])[0]],clean_up_tokenization_spaces=False)
                   for k in ("both","restart"))
        check(a!=b,"identical options")
        inp,options = query(proc,dict(prefix=row["prefix"],gold_digit=a,wrong_digit=b),
                            case["question"],path,row["input_tokens"])
        row.update(options=[a,b],token_ids=options,scores={})
        requests.append((row,inp))
    folders = dict(full=args.full,both=args.both,local=args.local,restart=args.root/"train/restart/adapter",
                   midpoint=args.root/"blend/adapter")
    for name,folder in folders.items():
        check(all(sha(folder/f)==h for f,h in meta["evidence"][name]["adapter"].items()),"adapter mismatch")
        base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                     attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        model = PeftModel.from_pretrained(base,folder,local_files_only=True).eval()
        with torch.inference_mode():
            for row,inp in requests:
                batch = {k:v.to("cuda:0") for k,v in inp.items()}
                logits = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                check(torch.isfinite(logits).all().item(),"nonfinite logits")
                i,j = row["token_ids"]
                prefix,answer = ids(row["prefix"]),ids(row["answers"][name])
                check(answer[:len(prefix)]==prefix,"tokenization boundary")
                chosen = answer[len(prefix)]
                x,y = logits[i].item(),logits[j].item()
                row["scores"][name] = dict(left=x,right=y,margin=x-y,top=int(logits.argmax().item()),
                                            generated=chosen,agrees=int(logits.argmax().item())==chosen)
        del model,base
        gc.collect()
        torch.cuda.empty_cache()


def verify(meta,tasks,result):
    check(meta==result["meta"] and len(tasks)==len(result["tasks"]), "receipt mismatch")
    for expected,row in zip(tasks,result["tasks"],strict=True):
        check(all(row[k]==v for k,v in expected.items()),"changed reference")
        check(len(set(row["token_ids"]))==2 and len(set(row["options"]))==2,"option count")
        if row["prefix"]:
            check(row["options"]==["9","1"],"wrong digit pair")
        check(set(row["scores"])==set(meta["evidence"]),"missing model")
        for arm,record in row["scores"].items():
            x,y = record["left"],record["right"]
            check(math.isfinite(x) and math.isfinite(y) and record["margin"]==x-y,"wrong contrast")
            idx = row["token_ids"].index(record["generated"])
            check(row["answers"][arm].startswith(row["prefix"]+row["options"][idx]),"unexpected emitted token")
            check(record["agrees"]==(record["top"]==record["generated"]),"agreement mismatch")
            if record["top"] in row["token_ids"]:
                check((x,y)[row["token_ids"].index(record["top"])]==max(x,y),"impossible maximum")
        print(row["case_id"],[v["margin"] for v in row["scores"].values()],
              sum(v["agrees"] for v in row["scores"].values()),"agreements")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    for key in ("dev","model-snapshot","full","both","local"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    meta,tasks = sources(args.root)
    if args.replay:
        result = load(args.root/"scores/margins.json")
    else:
        if not all((args.dev,args.model_snapshot,args.full,args.both,args.local)):
            parser.error("expected --dev --model-snapshot --full --both --local")
        result = dict(meta=meta,tasks=[r.copy() for r in tasks])
        run(meta,result["tasks"],args)
    verify(meta,tasks,result)
    archive(args.root/"scores",{"margins.json":encode(result)},args.replay)
