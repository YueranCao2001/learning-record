"""Paired-view inference on the v34 diagnostic set. The original gates never see these results."""
import argparse
from hashlib import sha256
from copy import deepcopy
from pathlib import Path
import time

from format_chart_output import format_chart_output
from score_dev import score_answer
from train_paired_v34 import development, scenes
from transfer_layout_v19 import P, REFERENCE, REF_SHA, archive, check, encode, lines, load, read, read_cases, sha


class ShareScores:
    """Two rows have the same text prefix. Give each row the same mean logits."""
    def __call__(self,input_ids,scores):
        import torch
        check(input_ids.size(0)==scores.size(0)==2 and torch.equal(input_ids[0],input_ids[1]),
              "cannot pool divergent prefixes")
        return scores.float().mean(dim=0,keepdim=True).expand_as(scores).contiguous()


def inputs(root):
    report = development(root,True)
    source = root/"data/probe.jsonl"
    check(sha(REFERENCE)==REF_SHA,"reference drift")
    ref = load(REFERENCE)
    adapter = report["adapters"]["joint"]
    cases = read_cases(source)
    pairs = [(g[i],g[i+3]) for g in scenes(list(cases.values())) for i in range(3)]
    check(len(pairs)==48 and all(q["split"]=="diagnostic" for q in cases.values()),"scope drift")
    info = dict(program=sha(Path(__file__)),source=sha(source),dev=sha(root/"scores/dev.json"),
                adapter=adapter,revision=ref["revision"],weights=ref["weight_sha256"],
                generation=ref["generation"],settings=dict(device="cuda:0",dtype="bfloat16",
                attention="sdpa",batch_size=2,control="independent",paired="mean logits before greedy"))
    return info,pairs


def prepare(proc,question,images):
    from PIL import Image
    from run_baseline import SYSTEM_PROMPT
    msg = [{"role":"system","content":[{"type":"text","text":SYSTEM_PROMPT}]},
           {"role":"user","content":[{"type":"image"},{"type":"text","text":question}]}]
    prompt = proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    rgb = []
    for path in images:
        with Image.open(path) as im:
            rgb.append(im.convert("RGB"))
    return proc(text=[prompt,prompt],images=rgb,return_tensors="pt")


def run(root,snapshot):
    import torch
    import peft
    import transformers
    from run_baseline import (AutoProcessor, Qwen3VLForConditionalGeneration, read_cases as image_rows,
                              MAX_NEW_TOKENS, SYSTEM_PROMPT)
    meta,pairs = inputs(root)
    adapter = root/"train/joint/adapter"
    check(not (root/"fusion").exists() and snapshot.name==meta["revision"] and
          sha(snapshot/"model.safetensors")==meta["weights"] and
          all(sha(adapter/k)==v for k,v in meta["adapter"].items()),"weights or destination")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and
          SYSTEM_PROMPT==meta["generation"]["system_prompt"] and
          MAX_NEW_TOKENS==meta["generation"]["max_new_tokens"],"runtime mismatch")
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                                                        attn_implementation="sdpa",device_map={"":"cuda:0"})
    model = peft.PeftModel.from_pretrained(base,adapter,local_files_only=True).eval()
    generation = deepcopy(model.generation_config)
    generation.do_sample = False
    generation.temperature = generation.top_p = generation.top_k = None
    generation.max_new_tokens = MAX_NEW_TOKENS
    images = {q["case_id"]:path for q,path in image_rows(root/"data/probe.jsonl")}
    result = []
    with torch.inference_mode():
        for a,b in pairs:
            ids = [q["case_id"] for q in (a,b)]
            obs = prepare(proc,a["question"],[images[k] for k in ids])
            check(obs.image_grid_thw.tolist()==[[1,30,48]]*2 and
                  torch.equal(obs.input_ids[0],obs.input_ids[1]),"prompt or grid")
            size = obs.input_ids.size(1)
            obs = obs.to("cuda:0")
            record = dict(ids=ids,context=size)
            for tag in ("independent","pooled"):
                hook = [ShareScores()] if tag=="pooled" else []
                torch.cuda.synchronize()
                start = time.perf_counter()
                tokens = model.generate(**obs,generation_config=generation,logits_processor=hook,
                                        use_model_defaults=False)[:,size:]
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                if tag=="pooled":
                    check(torch.equal(tokens[0],tokens[1]),"divergent decoding")
                record[tag] = dict(responses=proc.tokenizer.batch_decode(tokens,skip_special_tokens=True,
                                clean_up_tokenization_spaces=False),steps=tokens.size(1),seconds=round(elapsed,5))
            result.append(record)
            if len(result)%12==0:
                print("paired generation",len(result),flush=True)
    payload = lines(result)
    receipt = dict(meta=meta,digest=sha256(payload).hexdigest(),
                   torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
                   hardware=torch.cuda.get_device_name())
    archive(root/"fusion",{"responses.jsonl":payload,"run.json":encode(receipt)},False)

def grade(text,q):
    check(isinstance(text,str),"answer type")
    try:
        normalized = format_chart_output(text)
    except (ValueError,RecursionError):
        normalized = ""
    status,val,_ = score_answer(normalized,q)
    return dict(status=status,answer=val,correct=status=="correct")


def outcome(pair,obs,raw,cap):
    a,b = pair
    ids = [q["case_id"] for q in pair]
    check(obs["ids"]==ids and all(raw[k]["input_tokens"]==obs["context"] for k in ids)
          and a["expected"]==b["expected"] and a["unit"]==b["unit"],"misaligned inputs")
    check(all(len(obs[k]["responses"])==2 and 0<obs[k]["steps"]<=cap and obs[k]["seconds"]>0
              for k in ("independent","pooled")), "malformed generation")
    shared = obs["pooled"]["responses"]
    check(shared[0]==shared[1],"split pooled output")
    batch = obs["independent"]["responses"]
    prior = [raw[k]["output"] for k in ids]
    record = dict(ids=ids,scene=a["scene"],role=a["role"],expected=a["expected"],
                  unit=a["unit"],changed=sum(x!=y for x,y in zip(prior,batch,strict=True)),
                  pooled=grade(shared[0],a))
    for name,texts in (("independent",batch),("original",prior)):
        record[name] = [grade(x,q) for x,q in zip(texts,pair,strict=True)]
    record["available"] = sum(g["correct"] for g in record["independent"])
    return record


def aggregate(items):
    split = {}
    for n in (0,1,2):
        subset = [r for r in items if r["available"]==n]
        split[str(n)] = dict(pairs=len(subset),pooled_right=sum(r["pooled"]["correct"] for r in subset))
    pooled = sum(r["pooled"]["correct"] for r in items)
    independent = sum(r["available"] for r in items)
    total = sum(sum(v["correct"] for v in r["original"]) for r in items)
    return dict(pairs=len(items),original=total,independent=independent,pooled=pooled,
                delta_over_independent_in_views=2*pooled-independent,by_correct_views=split,
                changed_with_batch=sum(r["changed"] for r in items))


def report(root,replay):
    from transfer_layout_v19 import read_run
    meta,pairs = inputs(root)
    directory = root/"fusion"
    data = directory/"responses.jsonl"
    receipt = load(directory/"run.json")
    check(receipt["digest"]==sha(data) and receipt["meta"]==meta,"fusion trace changed")
    folder = root/"probe/joint"
    source = root/"data/probe.jsonl"
    _,_,stamp = read_run(folder,read_cases(source),load(REFERENCE),meta["adapter"],source)
    raw = read_cases(folder/"predictions.jsonl")
    records = read(data)
    entries = [outcome(p,r,raw,meta["generation"]["max_new_tokens"])
               for p,r in zip(pairs,records,strict=True)]
    result = dict(scope="Exploratory two-view test only. Both colors must be available. No release role.",
                  receipt=sha(directory/"run.json"),original=stamp,
                  by_role={role:aggregate([r for r in entries if r["role"]==role])
                           for role in ("diff","high","low")},
                  total=aggregate(entries),
                  seconds={k:round(sum(r[k]["seconds"] for r in records),4) for k in ("independent","pooled")})
    archive(root/"scores",{"fusion.json":encode(result),"fusion.jsonl":lines(entries)},replay)
    print(result["total"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model-snapshot",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.model_snapshot:
        run(args.root,args.model_snapshot.resolve())
    report(args.root,args.replay)
