"""Post-hoc numeric rivals at fixed weights. Only actual decoded answers count."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from build_margin_v30 import V29
from train_margin_v30 import development, target, reference, TOKENS, PREFIX, PLAIN
from transfer_layout_v19 import P, REFERENCE, archive, check, encode, lines, load, read_cases, read_run, sha

MODELS = ("parent","plain","margin")
PANELS = ("training","axis","labels")


def source(root):
    report = development(root,True)
    adapters = report["adapters"]
    tasks,runs = {},{}
    for training in (True,False):
        path = root/"data/manifest.jsonl" if training else V29/"transfer/data/combined.jsonl"
        cases = read_cases(path)
        for model in MODELS:
            folder = (V29/"transfer/align" if model=="parent" and not training else
                      root/("fit" if training else "post")/model)
            parsed,sizes,run = read_run(folder,cases,load(REFERENCE),adapters[model],path)
            raw = read_cases(folder/"predictions.jsonl")
            runs[("fit-" if training else "post-")+model] = run
            for k,q in cases.items():
                if q["task"]!="difference":
                    continue
                name = "training" if training else ("labels" if q["value_labels"] else "axis")
                row = tasks.setdefault(k,dict(case_id=k,panel=name,expected=q["expected"],step=q["tick_step"],
                                              input_tokens=sizes[k],observed={}))
                answer = parsed[k]["formatted"]
                check(row["input_tokens"]==sizes[k] and type(answer["observed"]) is int
                      and answer["unit_correct"] is True and answer["observed"]>=0 and
                      raw[k]["output"].startswith(PLAIN+str(answer["observed"])+","),"non-native answer")
                row["observed"][model] = answer["observed"]
    check(Counter(q["panel"] for q in tasks.values())=={k:48 for k in PANELS},"coverage")
    return tasks,dict(adapters=adapters,dev=sha(root/"scores/dev.json"),runs=runs,
                      script=sha(Path(__file__)),helpers={f:sha(P/f) for f in
                          ("measure_gap_digits.py","train_margin_v30.py","run_baseline.py","run_text_v9.py")})


def measure(root,snapshot,parent,pilot):
    import torch
    import peft
    from safetensors.torch import load_file
    from run_baseline import (AutoProcessor, Qwen3VLForConditionalGeneration, SYSTEM_PROMPT,
                              MODEL_REVISION, WEIGHTS_SHA256, read_cases as with_images)
    from run_text_v9 import verify_tensors
    from measure_gap_digits import query as visual_query

    tasks,meta = source(root)
    check(not (root/"boundary").exists() and sha(pilot)==sha(V29/"transfer/data/combined.jsonl"),"source drift")
    check(snapshot.name==MODEL_REVISION and sha(snapshot/"model.safetensors")==WEIGHTS_SHA256
          and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"snapshot or hardware")
    folders = {k:parent if k=="parent" else root/"train"/k/"adapter" for k in MODELS}
    for k,folder in folders.items():
        check(all(sha(folder/file)==digest for file,digest in meta["adapters"][k].items()),"wrong adapter")
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    model = peft.PeftModel.from_pretrained(base,parent,local_files_only=True).eval()
    records = {}
    with torch.inference_mode():
        for arm,folder in folders.items():
            weights = load_file(folder/"adapter_model.safetensors")
            if arm!="parent":
                peft.set_peft_model_state_dict(model,weights,adapter_name="default")
            verify_tensors(peft.get_peft_model_state_dict(model,save_embedding_layers=False),weights,torch.equal)
            model.eval()
            for manifest in (root/"data/manifest.jsonl",pilot):
                for q,image in with_images(manifest):
                    if q["task"]!="difference":
                        continue
                    k = q["case_id"]
                    item = tasks[k]
                    gold = target(item["expected"])
                    n = len(gold)
                    # Causal logits at the space, then each digit. No delimiter or unit supplied.
                    prefix = PLAIN+str(item["expected"])
                    batch,_ = visual_query(proc,dict(prefix=prefix,gold_digit="0",wrong_digit="1"),
                                           q["question"],image,item["input_tokens"])
                    ids = batch.input_ids[0,item["input_tokens"]:].tolist()
                    check(ids==PREFIX+[TOKENS[i] for i in gold[:-1]] and
                          batch.image_grid_thw.tolist()==[[1,30,48]],"unexpected prefix or layout")
                    out = model(**batch.to("cuda:0"),use_cache=False,logits_to_keep=n)
                    scores = out.logits[0].float()
                    check(scores.size(0)==n and torch.isfinite(scores).all().item(),"invalid output")
                    records.setdefault(k,{})[arm] = dict(logits=scores[:,TOKENS].tolist(),
                                                           top=scores.argmax(dim=1).tolist())
            print(arm,len(records),flush=True)
    archive(root/"boundary",{"numeric.json":encode(dict(meta=meta,records=records))},False)


def evaluate(expected,observed,raw):
    gold = target(expected)
    answer = [int(c) for c in str(observed)]+[10]
    n = len(gold)
    mismatch = next((i for i,(g,v) in enumerate(zip(gold,answer)) if g!=v),None)
    check((mismatch is None)==(observed==expected),"bad numeric comparison")
    limit = mismatch+1 if mismatch is not None else n
    check(len(raw["top"])==n and all(type(v) is int and v>=0 for v in raw["top"]),"top token")
    margins,loss = reference(raw["logits"],gold,1.)
    for v,scores in zip(raw["top"],raw["logits"],strict=True):
        check(v not in TOKENS or scores[TOKENS.index(v)]==max(scores),"argmax mismatch")
    errors = [i for i in range(limit) if raw["top"][i]!=TOKENS[answer[i]]]
    if mismatch is None:
        kind = "correct"
    elif gold[mismatch]==10:
        kind = "extra_digit"
    elif answer[mismatch]==10:
        kind = "early_end"
    else:
        kind = "leading" if mismatch==0 else "later"
    return dict(value=observed,kind=kind,first_error=mismatch,margins=margins,hinge=loss,
                checked_prefixes=limit,disagreements=errors)


def summary(rows):
    models = {}
    for arm in MODELS:
        items = [q[arm] for q in rows]
        models[arm] = dict(outcomes=dict(Counter(r["kind"] for r in items)),
                           hinge=mean(r["hinge"] for r in items),
                           first_margin=mean(r["margins"][0] for r in items),
                           all_clear=sum(min(r["margins"])>=1. for r in items),
                           comparable_positions=sum(r["checked_prefixes"] for r in items),
                           disagreements=sum(len(r["disagreements"]) for r in items))
    compare = {}
    for m in ("parent","plain"):
        pairs = [(q[m],q["margin"]) for q in rows]
        compare[m] = dict(lower=sum(b["hinge"]<a["hinge"] for a,b in pairs),
                          higher=sum(b["hinge"]>a["hinge"] for a,b in pairs),
                          changed=sum(b["value"]!=a["value"] for a,b in pairs),
                          gained=sum(a["kind"]!="correct" and b["kind"]=="correct" for a,b in pairs),
                          lost=sum(b["kind"]!="correct" and a["kind"]=="correct" for a,b in pairs))
    return dict(n=len(rows),models=models,margin_vs=compare)


def review(root,replay):
    tasks,meta = source(root)
    path = root/"boundary/numeric.json"
    data = load(path)
    check(data["meta"]==meta and list(tasks)==list(data["records"]),"input drift")
    rows = []
    for k,q in tasks.items():
        raw = data["records"][k]
        check(set(raw)==set(MODELS),"wrong arms")
        values = {m:evaluate(q["expected"],q["observed"][m],raw[m]) for m in MODELS}
        rows.append(dict(case_id=k,panel=q["panel"],expected=q["expected"],step=q["step"],**values))
    report = dict(scope="Post hoc diagnostics. Gold prefixes include positions after the first mistake. "
                        "Only shared prefixes through the first mistake can check actual decoding. "
                        "The scores never replace real answers or change selection.",
                  evidence=sha(path),forwards=len(rows)*3)
    for name in PANELS:
        report[name] = summary([q for q in rows if q["panel"]==name])
    archive(root/"scores",{"boundary.json":encode(report),"boundary.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--model-snapshot",type=Path)
    cli.add_argument("--parent",type=Path)
    cli.add_argument("--pilot",type=Path)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.model_snapshot and args.parent and args.pilot and not args.replay:
        measure(args.root,args.model_snapshot.resolve(),args.parent,args.pilot)
    elif args.model_snapshot or args.parent or args.pilot:
        cli.error("provide all three local inputs only for measurement")
    result = review(args.root,args.replay)
    for part in PANELS:
        print(part,result[part]["margin_vs"]["plain"])
