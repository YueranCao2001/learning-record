"""Measure fixed-weight alignment and first-digit margins, separate from real generations."""
import argparse
from pathlib import Path
from statistics import mean
import math
import re

from build_teacher_v29 import V28
from profile_teacher_v29 import DIGITS, PLAIN, load_targets, query
from train_teacher_v29 import development
from transfer_layout_v19 import P, REFERENCE, archive, check, encode, lines, load, read_cases, read_run, sha

MODELS = ("parent","plain","align")
PANELS = ("training","pilot")


def source(root):
    report = development(root,True)
    adapters = report["adapters"]
    original = load(V28/"scores/controls.json")
    check(original["text"]["parent"]["arithmetic"]==24 and
          sha(V28/"probe/text/predictions.jsonl")==original["runs"]["text"]["predictions"],
          "unverified pilot teacher")
    tasks,runs = {},{}
    for name in PANELS:
        training = name=="training"
        path = root/"data/manifest.jsonl" if training else V28/"pilot/combined.jsonl"
        cases = read_cases(path)
        details = {}
        for model in MODELS:
            if model=="parent":
                folder = root/"pre/visual" if training else V28/"probe/parent"
            else:
                folder = root/("fit" if training else "post")/model
            parsed,sizes,run = read_run(folder,cases,load(REFERENCE),adapters[model],path)
            raw = read_cases(folder/"predictions.jsonl")
            runs[name+"-"+model] = run
            for k,q in cases.items():
                if q["task"]!="difference":
                    continue
                row = details.setdefault(k,dict(case_id=k,expected=q["expected"],input_tokens=sizes[k],observed={}))
                answer = parsed[k]["formatted"]
                check(row["input_tokens"]==sizes[k] and type(answer["observed"]) is int
                      and answer["unit_correct"] is True and
                      raw[k]["output"].startswith(PLAIN+str(answer["observed"])+","),"non-native generation")
                row["observed"][model] = answer["observed"]
        check(len(details)==48,"direct coverage")
        tasks[name] = details
    return tasks,dict(adapters=adapters,dev=sha(root/"scores/dev.json"),runs=runs,
                      teacher=sha(root/"teacher/profile.json"),pilot_teacher=original["runs"]["text"],
                      script=sha(Path(__file__)),helpers={f:sha(P/f) for f in
                          ("measure_gap_digits.py","profile_teacher_v29.py","run_baseline.py","run_text_v9.py")})


def measure(root,snapshot,parent,pilot):
    import torch
    import peft
    from safetensors.torch import load_file
    from run_baseline import (AutoProcessor, Qwen3VLForConditionalGeneration, SYSTEM_PROMPT,
                              MODEL_REVISION, WEIGHTS_SHA256, read_cases as with_images)
    from run_text_v9 import verify_tensors
    from measure_gap_digits import query as visual_query
    from controls_palette_v28 import supply

    tasks,meta = source(root)
    check(not (root/"states").exists() and sha(pilot)==sha(V28/"pilot/combined.jsonl"),"source drift")
    check(snapshot.name==MODEL_REVISION and sha(snapshot/"model.safetensors")==WEIGHTS_SHA256
          and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"snapshot or hardware")
    folders = {k:parent if k=="parent" else root/"train"/k/"adapter" for k in MODELS}
    for k,folder in folders.items():
        check(all(sha(folder/file)==digest for file,digest in meta["adapters"][k].items()),"wrong adapter")
    targets = load_targets(root)
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    model = peft.PeftModel.from_pretrained(base,parent,local_files_only=True).eval()
    states = []
    handle = base.lm_head.register_forward_pre_hook(lambda mod,args:states.append(args[0][0,-1].detach()))

    def forward(batch):
        logits = model(**batch.to("cuda:0"),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        check(len(states)==1 and torch.isfinite(logits).all().item(),"bad model output")
        return states.pop().float().cpu(),logits[DIGITS].tolist(),logits.argmax().item()

    original = read_cases(V28/"probe/text/predictions.jsonl")
    teachers,results = {},{name:{} for name in PANELS}
    check(set(targets)==set(tasks["training"]),"expect all 48 eligible")
    try:
        with torch.inference_mode():
            for arm,folder in folders.items():
                weights = load_file(folder/"adapter_model.safetensors")
                if arm!="parent":
                    peft.set_peft_model_state_dict(model,weights,adapter_name="default")
                verify_tensors(peft.get_peft_model_state_dict(model,save_embedding_layers=False),weights,torch.equal)
                model.eval()
                for name,manifest in zip(PANELS,(root/"data/manifest.jsonl",pilot),strict=True):
                    for q,path in with_images(manifest):
                        if q["task"]!="difference":
                            continue
                        key = q["case_id"]
                        item = tasks[name][key]
                        if name=="training":
                            teacher = targets[key]
                        else:
                            scene = q["scene"]
                            if scene not in teachers:
                                check(arm=="parent","pilot teacher must stay frozen")
                                calc = supply(q,q["operands"])[1]
                                pre = original[f"v28-{scene:02d}-arithmetic"]
                                inp,sig = query(proc,calc,SYSTEM_PROMPT,pre["input_tokens"])
                                teacher,_,top = forward(inp)
                                teachers[scene] = (teacher,dict(scene=scene,signature=sig,top=top))
                            teacher = teachers[scene][0]
                        batch,_ = visual_query(proc,dict(prefix=PLAIN,gold_digit="0",wrong_digit="1"),
                                               q["question"],path,item["input_tokens"])
                        check(batch.image_grid_thw.tolist()==[[1,30,48]],"wrong layout")
                        student,logits,top = forward(batch)
                        results[name].setdefault(key,{})[arm] = dict(dot=student.dot(teacher).item(),
                            student_norm=student.norm().item(),teacher_norm=teacher.norm().item(),
                            logits=logits,top=top)
                print(arm,"measured",flush=True)
    finally:
        handle.remove()
    archive(root/"states",{"prefix.json":encode(dict(meta=meta,records=results,
            pilot_teachers=[x[1] for x in teachers.values()]))},False)

def item(task,raw):
    expected = int(str(task["expected"])[0])
    check(set(raw)==set(MODELS) and len({r["teacher_norm"] for r in raw.values()})==1,"teacher mismatch")
    scored = {}
    for arm in MODELS:
        q = raw[arm]
        logits = q["logits"]
        check(len(logits)==10 and min(q["teacher_norm"],q["student_norm"])>0 and
              all(math.isfinite(x) for x in logits+[q["dot"],q["student_norm"],q["teacher_norm"]]),
              "invalid measurement")
        gap = 1-q["dot"]/(q["student_norm"]*q["teacher_norm"])
        check(-1e-5<=gap<=2.00001 and type(q["top"]) is int and q["top"]>=0,"bad cosine or token")
        if q["top"] in DIGITS:
            check(logits[DIGITS.index(q["top"])]==max(logits),"wrong argmax")
        answer = task["observed"][arm]
        scored[arm] = dict(distance=gap,margin=logits[expected]-max(logits[:expected]+logits[expected+1:]),
                           observed=answer,correct=answer==task["expected"],
                           mismatch=q["top"]!=DIGITS[int(str(answer)[0])])
    return dict(case_id=task["case_id"],expected=task["expected"],**scored)


def summarize(rows):
    totals = {}
    for model in MODELS:
        totals[model] = dict(mean_distance=mean(q[model]["distance"] for q in rows),
                             mean_digit_margin=mean(q[model]["margin"] for q in rows),
                             hits=sum(q[model]["correct"] for q in rows),
                             disagreements=[q["case_id"] for q in rows if q[model]["mismatch"]])
    compare = {}
    for rival in ("parent","plain"):
        part = [q for q in rows if q["align"]["distance"]<q[rival]["distance"]]
        compare[rival] = dict(closer=len(part),
            closer_and_larger_margin=sum(q["align"]["margin"]>q[rival]["margin"] for q in part),
            closer_and_smaller_margin=sum(q["align"]["margin"]<q[rival]["margin"] for q in part),
            closer_and_gained=[q["case_id"] for q in part if q["align"]["correct"] and not q[rival]["correct"]],
            closer_and_lost=[q["case_id"] for q in part if not q["align"]["correct"] and q[rival]["correct"]])
    return dict(n=len(rows),models=totals,align_vs=compare)


def review(root,replay):
    tasks,meta = source(root)
    path = root/"states/prefix.json"
    data = load(path)
    check(data["meta"]==meta and set(data["records"])==set(PANELS),"inputs drift")
    text = data["pilot_teachers"]
    check([q["scene"] for q in text]==list(range(1,25)) and
          all(re.fullmatch("[0-9a-f]{64}",q["signature"]) for q in text),"pilot targets drift")
    missing = [q["scene"] for q in text if
               q["top"]!=DIGITS[int(str(list(tasks["pilot"].values())[2*q["scene"]-2]["expected"])[0])]]
    detail = []
    info = load(root/"teacher/profile.json")
    report = dict(scope="Post-hoc only. No weights or selection changed. All hits use generated outputs. "
                        "Margin = first answer digit logit minus best of other nine digits at a fixed prefix.",
                  input=sha(path),extra_pilot_text_forwards=len(text),visual_forwards=288,
                  pilot_teacher_disagreements=missing)
    for name in PANELS:
        panel = tasks[name]
        raw = data["records"][name]
        check(list(raw)==list(panel),"changed keys")
        rows = [item(q,raw[k]) for k,q in panel.items()]
        if name=="training":
            for k in panel:
                check(math.isclose(info["records"][k]["norm"],raw[k]["parent"]["teacher_norm"],rel_tol=2e-5),
                      "teacher changed")
        else:
            for i in range(0,len(panel),2):
                pair = list(raw.values())[i:i+2]
                check(pair[0]["parent"]["teacher_norm"]==pair[1]["parent"]["teacher_norm"],"wrong pair")
        report[name] = summarize(rows)
        detail.extend(dict(panel=name,**r) for r in rows)
    archive(root/"scores",{"states.json":encode(report),"states.jsonl":lines(detail)},replay)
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
        print(part,result[part]["align_vs"]["plain"])
