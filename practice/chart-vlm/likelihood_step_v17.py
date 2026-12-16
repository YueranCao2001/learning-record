"""Post-decision likelihood of two complete integer fields under a shared JSON prefix."""
import argparse
import gc
import math
from pathlib import Path
from statistics import median

from build_step_v17 import P, V8, check, encode, lines, load, read, sha
from score_response_v4 import archive
from train_step_v17 import V3, development

PREFIX = '{\n  "answer": '
OPTIONS = ("9,\n","10,\n")
TOKEN_IDS = [[24,345],[16,15,345]]
NAMES = ("local","repeat","paired")


def evidence(root):
    dev = development(root,True)
    sources = {"train":root/"data/paired.jsonl","probe":root/"data/probe.jsonl",
               "dev":V3/"data/dev/manifest.jsonl"}
    cases = {}
    for split,path in sources.items():
        for row in read(path):
            if row["task"]!="difference" or row["expected"] not in (9,10):
                continue
            key = row["case_id"]
            check(key not in cases,"duplicate")
            cases[key] = dict(split=split, case_id=key, scene=row.get("scene"),
                              labelled=row["value_labels"], gap=row["expected"],
                              image_sha256=row["image_sha256"])
    check([sum(r["split"]==k for r in cases.values()) for k in sources]==[32,48,4],"wrong coverage")
    step = load(root/"train/paired/train-receipt.json")
    meta = dict(scope="Post-decision conditional log probabilities through comma + newline. No decoding.",
                prefix=PREFIX,options=list(OPTIONS),token_ids=TOKEN_IDS,script=sha(Path(__file__)),dev=sha(root/"scores/dev.json"),
                manifests={k:sha(path) for k,path in sources.items()},
                revision=step["revision"],weight=step["weight_sha256"],adapters=dev["adapters"],
                setup=dict(dtype="bfloat16",attention="sdpa",batch=1,cache=False))
    return meta,cases,sources


def run(root,meta,cases,sources,args):
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from run_baseline import read_cases, SYSTEM_PROMPT
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name==meta["revision"] and sha(snapshot/"model.safetensors")==meta["weight"],"base model")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    def ids(text):
        return proc.tokenizer.encode(text,add_special_tokens=False)

    suffixes = [ids(s) for s in OPTIONS]
    check(all(ids(PREFIX+s)==ids(PREFIX)+suffix for s,suffix in zip(OPTIONS,suffixes)),"split token")
    check(suffixes==TOKEN_IDS,"unexpected tokenization")
    for s,tokens in zip(OPTIONS,suffixes):
        full = ids(PREFIX+s+'  "unit": "kg"\n}')
        check(full[:len(ids(PREFIX))+len(tokens)]==ids(PREFIX)+tokens,"wrong JSON boundary")
    requests = []
    for split,path in sources.items():
        actual = args.dev/"combined.jsonl" if split=="dev" else path
        for q,image in read_cases(actual):
            key = q["case_id"]
            if key not in cases:
                continue
            row = cases[key]
            check(split==row["split"] and sha(image)==row["image_sha256"],"case drift")
            if split=="dev":
                check(q==next(r for r in read(path) if r["case_id"]==key),"dev drift")
            msgs = [{"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT}]},
                    {"role":"user","content":[{"type":"image"},{"type":"text","text":q["question"]}]}]
            prompt = proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
            with Image.open(image) as img:
                rgb = img.convert("RGB")
                inp = proc(text=[prompt+PREFIX],images=[rgb],return_tensors="pt")
            prefix = ids(PREFIX)
            check(inp.input_ids[0,-len(prefix):].tolist()==prefix,"template boundary")
            check(set(inp.keys())<=set(("input_ids","attention_mask","pixel_values","image_grid_thw",
                                        "mm_token_type_ids","token_type_ids")),"unexpected model input")
            row.update(input_tokens=inp.input_ids.shape[1]-len(prefix),scores={})
            requests.append((row,inp))
    check(len(requests)==len(cases),"missing inputs")
    folders = dict(local=args.parent, repeat=root/"train/repeat/adapter", paired=root/"train/paired/adapter")
    for arm,folder in folders.items():
        check(all(sha(folder/k)==v for k,v in meta["adapters"][arm].items()),"adapter mismatch")
        base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                                    attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        model = PeftModel.from_pretrained(base,folder,local_files_only=True).eval()
        with torch.inference_mode():
            for row,inp in requests:
                parts = {}
                for opt,suffix in zip(OPTIONS,suffixes):
                    batch = dict(inp)
                    n = len(suffix)
                    for k in ("attention_mask","mm_token_type_ids","token_type_ids"):
                        if k in batch:
                            # All text positions in the appended suffix share the last prefix type.
                            batch[k] = torch.cat([batch[k],batch[k][:,-1:].expand(-1,n)],dim=1)
                    batch["input_ids"] = torch.cat([batch["input_ids"],torch.tensor([suffix])],dim=1)
                    batch = {k:v.to("cuda:0") for k,v in batch.items()}
                    logits = model(**batch,use_cache=False,logits_to_keep=n+1).logits[0,:-1].float()
                    check(logits.shape[0]==n,"logit length")
                    lp = logits.log_softmax(-1).gather(1,batch["input_ids"][0,-n:,None]).flatten()
                    parts[opt] = lp.tolist()
                row["scores"][arm] = parts
        print("scored",arm,len(requests),flush=True)
        del model,base,batch,logits,lp
        gc.collect()
        torch.cuda.empty_cache()


def margin(parts):
    check(set(parts)==set(OPTIONS),"missing candidate")
    for opt in OPTIONS:
        check(len(parts[opt])==len(TOKEN_IDS[OPTIONS.index(opt)]) and
              all(math.isfinite(v) and v<=0 for v in parts[opt]),"bad logp")
    return sum(parts[OPTIONS[1]])-sum(parts[OPTIONS[0]])


def summarize(margins):
    result = {}
    for split,n in (("train",8),("probe",12)):
        result[split] = {}
        for labelled,view in ((False,"axis"),(True,"labels")):
            by_scene = {}
            for i in range(1,n+1):
                a,b = (margins[split,i,labelled,g] for g in (9,10))
                by_scene[str(i)] = dict(gap9=a,gap10=b,delta=b-a)
            deltas = [v["delta"] for v in by_scene.values()]
            result[split][view] = dict(n=n,positive=sum(v>0 for v in deltas),zero=deltas.count(0),
                switches=sum(r["gap9"]<0<r["gap10"] for r in by_scene.values()),
                both10=sum(min(r["gap9"],r["gap10"])>0 for r in by_scene.values()),
                both9=sum(max(r["gap9"],r["gap10"])<0 for r in by_scene.values()),
                median_delta=median(deltas),scenes=by_scene)
    return result

def evaluate(root,args):
    meta,cases,sources = evidence(root)
    folder = root/"scores"
    if args.replay:
        tasks = read(folder/"field.jsonl")
        check(len(tasks)==len(cases),"wrong result count")
    else:
        run(root,meta,cases,sources,args)
        tasks = list(cases.values())
    margins = {arm:{} for arm in NAMES}
    dev = {}
    for row,(key,src) in zip(tasks,cases.items(),strict=True):
        check(all(row[k]==v for k,v in src.items()),"changed case or order")
        check(type(row["input_tokens"]) is int and row["input_tokens"]>0 and set(row["scores"])==set(NAMES),
              "missing evidence")
        ratios = {a:margin(row["scores"][a]) for a in NAMES}
        if row["split"]=="dev":
            dev[key] = dict(gap=row["gap"],margins=ratios)
        else:
            for a in NAMES:
                margins[a][row["split"],row["scene"],row["labelled"],row["gap"]] = ratios[a]
    reports = {a:summarize(margins[a]) for a in NAMES}
    report = dict(meta=meta,dev=dev,arms=reports)
    for a in NAMES:
        for split in ("train","probe"):
            print(a,split,[{k:v for k,v in r.items() if k!="scenes"} for r in reports[a][split].values()])
    archive(folder,{"field.json":encode(report),"field.jsonl":lines(tasks)},args.replay)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    for flag in ("model-snapshot","parent","dev"):
        parser.add_argument("--"+flag,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if not args.replay and not all((args.model_snapshot,args.parent,args.dev)):
        parser.error("--model-snapshot, --parent and --dev are required for GPU scoring")
    evaluate(args.root,args)
