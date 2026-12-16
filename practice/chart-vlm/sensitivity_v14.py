"""Post hoc 2x2 question/pixel intervention. No other images or answers enter selection."""
import argparse
from collections import Counter
import gc
import hashlib
import math
from pathlib import Path
from statistics import median

from build_ratio_v14 import check, encode, lines, load, read, sha, verify
from margin_origin_v13 import HELPER, PREFIX
from probe_ratio_v14 import MODELS, score
from train_ratio_v14 import PLAN, archive, development


def scenes(arms):
    for a,b in zip(arms["probe"][:32:2],arms["probe"][1:32:2],strict=True):
        h,i = a["indices"]
        high,j = b["indices"]
        vals = a["values"]
        check(high==h and vals==b["values"] and vals[h]-vals[i]==9 and vals[h]-vals[j]==10,
              "wrong 2x2 comparison")
        changed = vals.copy()
        changed[i],changed[j] = vals[j],vals[i]
        yield a,b,changed


def render_swaps(root,arms,font):
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    size,plot,bg,_ = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (root/"swap/images").mkdir(parents=True,exist_ok=False)
    for a,b,values in scenes(arms):
        layout = Layout(a["template_family"],size,plot,20,160,False,True,bg)
        path = root/"swap"/a["image_path"]
        src = sources[a["source_group"]]
        render(path,a["chart_type"],src,layout,values,a["color"],font)
        # Check that the same renderer still reproduces the original pixel hash.
        reference = path.with_suffix(".original.png")
        render(reference,a["chart_type"],src,layout,a["values"],a["color"],font)
        check(sha(reference)==a["image_sha256"]!=sha(path),"image replay or perturbation failed")
    return {a["image_path"]:sha(root/"swap"/a["image_path"]) for a,_,_ in scenes(arms)}


def design(root,arms,hashes):
    outputs = {r["case_id"]:r for r in read(root/"probe/local/predictions.jsonl")}
    rows = []
    for a,b,values in scenes(arms):
        for swap in (False,True):
            for q in (a,b):
                path = q["image_path"]
                digest = hashes[path] if swap else q["image_sha256"]
                data = values if swap else q["values"]
                h,i = q["indices"]
                rows.append(dict(case_id=q["case_id"], swapped=swap, image_path=path, image_sha256=digest,
                                 values=data, chart_type=q["chart_type"], expected=data[h]-data[i],
                                 question=q["question"], input_tokens=outputs[q["case_id"]]["input_tokens"]))
    check(len(rows)==64 and len(hashes)==16 and len({r["image_sha256"] for r in rows})==32,"image layout")
    return rows


def measure(root,rows,snapshot,local,dev):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION,WEIGHTS_SHA256
    from measure_gap_digits import query
    snapshot = snapshot.resolve()
    check(snapshot.name==MODEL_REVISION and sha(snapshot/"model.safetensors")==WEIGHTS_SHA256,"wrong model")
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    batch_inputs = []
    for r in rows:
        path = root/("swap" if r["swapped"] else "data")/r["image_path"]
        check(sha(path)==r["image_sha256"],"chart pixels changed")
        features,options = query(proc,dict(prefix=PREFIX,gold_digit="9",wrong_digit="1"),
                                 r["question"],path,r["input_tokens"])
        check(options==[24,16],"token change")
        batch_inputs.append(features)
        r["scores"] = {}
    for name in MODELS:
        folder = local if name=="local" else root/"train"/name/"adapter"
        check(all(sha(folder/f)==h for f,h in dev["adapters"][name].items()),"adapter mismatch")
        base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16,
                     attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        model = PeftModel.from_pretrained(base,folder,local_files_only=True).eval()
        with torch.inference_mode():
            for r,inp in zip(rows,batch_inputs,strict=True):
                batch = {k:v.to("cuda:0") for k,v in inp.items()}
                logits = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                check(torch.isfinite(logits).all().item(),"nonfinite logits")
                r["scores"][name] = [logits[24].item(),logits[16].item(),int(logits.argmax().item())]
        del model,base
        gc.collect()
        torch.cuda.empty_cache()


def interaction(margins):
    # Columns are the two fixed questions. Rows are original and position-swapped renderings.
    a,b,c,d = margins
    return dict(mean=(a+b+c+d)/4, original=a-b, swapped=d-c, signal=(a-b+d-c)/2,
                left=a-c, right=d-b, separated=a>0 and b<0 and c<0 and d>0)


def summarize(rows,name):
    groups = []
    for k in range(0,len(rows),4):
        group = rows[k:k+4]
        check([r["expected"] for r in group]==[9,10,10,9],"factor order")
        margins = []
        for r in group:
            a,b,top = r["scores"][name]
            check(math.isfinite(a) and math.isfinite(b) and type(top) is int and top>=0,"bad score")
            check((top!=24 or a>=b) and (top!=16 or a<=b),"impossible top token")
            margins.append(a-b)
        groups.append(dict(case_id=group[0]["case_id"][:-2],chart_type=group[0]["chart_type"],
                           **interaction(margins)))
    stats = {}
    for kind in ("all","bar","line"):
        subset = [g for g in groups if kind=="all" or g["chart_type"]==kind]
        signals = [g["signal"] for g in subset]
        paired = [g[key] for g in subset for key in ("left","right")]
        stats[kind] = dict(n=len(subset), mean_margin=sum(g["mean"] for g in subset)/len(subset),
                           median_signal=median(signals), positive=sum(s>0 for s in signals),
                           negative=sum(s<0 for s in signals), ties=signals.count(0),
                           fixed_prompt_up=sum(s>0 for s in paired), fixed_prompt_down=sum(s<0 for s in paired),
                           fixed_prompt_ties=paired.count(0), separated=sum(g["separated"] for g in subset))
    return dict(stats=stats, scenes=groups, top_tokens=dict(Counter(str(r["scores"][name][2]) for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--local",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    root = args.root
    dev = development(root,True)
    check(not dev["may_check_transfer"],"only after development failure")
    check(sha(Path(__file__).with_name("measure_gap_digits.py"))==HELPER,"builder drift")
    arms,info = verify(root/"data",not args.replay)
    if args.font:
        check(not (args.replay or args.local or args.model_snapshot) and sha(args.font)==info["font"],
              "pass only the registered font for rendering")
        hashes = render_swaps(root,arms,args.font)
        archive(root/"swap",{"images.json":encode(hashes)},False)
        print("Reproduced original and swapped distinct PNGs:",len(hashes))
        return
    score(root,True)
    hashes = load(root/"swap/images.json")
    rows = design(root,arms,hashes)
    if args.replay:
        stored = read(root/"scores/sensitivity.jsonl")
        for row,record in zip(rows,stored,strict=True):
            check(set(record["scores"])==set(MODELS),"missing scores")
            row["scores"] = record["scores"]
    else:
        if not args.local or not args.model_snapshot:
            parser.error("expected --local --model-snapshot")
        measure(root,rows,args.model_snapshot,args.local,dev)
    report = dict(scope="Post hoc BF16 scores under a fixed prefix. No generated answers or model selection.",
                  prefix=PREFIX, token_ids=[24,16], digits=["9","1"], helper=HELPER, wrapper=sha(Path(__file__)),
                  plan=sha(PLAN), dev=sha(root/"scores/dev.json"), probe=sha(root/"scores/probe.json"),
                  images=sha(root/"swap/images.json"), rows_sha256=hashlib.sha256(lines(rows)).hexdigest(),
                  arms={name:summarize(rows,name) for name in MODELS})
    archive(root/"scores",{"sensitivity.json":encode(report),"sensitivity.jsonl":lines(rows)},args.replay)
    for name,item in report["arms"].items():
        print(name,item["stats"]["all"])


if __name__=="__main__":
    main()
