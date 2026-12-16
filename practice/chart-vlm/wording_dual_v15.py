"""Post-decision 2x2 prompt check on the 8 training and 4 development maximum questions."""
import argparse
from pathlib import Path
from shutil import copyfile

from build_dual_v15 import check, encode, lines, load, read, sha
from score_transfer_v6 import parse
from train_dual_v15 import V3, archive, development, inputs

STEM = "图中哪一项的数量最多？"
LABEL = "用横轴原文回答。"
JSON = "请按要求输出 JSON 对象。"
PROMPTS = {"plain":STEM, "original":STEM+LABEL, "json":STEM+JSON, "combined":STEM+LABEL+JSON}
PAIRS = (("plain","original"),("json","combined"),("plain","json"),("original","combined"))


def requests(arms,dev):
    result = []
    for split,cases,n in (("train",arms["dual"],8),("dev",dev,4)):
        items = [x for x in cases if x["task"]=="highest"]
        check(len(items)==n and (split!="dev" or all(x["question"]==PROMPTS["original"] for x in items)),
              "highest coverage")
        for c in items:
            for name,prompt in PROMPTS.items():
                result.append(dict(c,case_id=c["case_id"]+"-"+name,source_id=c["case_id"],
                                   wording=name,question=prompt))
    check(len({x["image_sha256"] for x in result})==12,"unexpected repeated images")
    return result


def summarize(rows):
    groups = {}
    for split,n in (("train",8),("dev",4)):
        subset = [x for x in rows if x["split"]==split]
        sets = {k:{x["source_id"]:x for x in subset if x["wording"]==k} for k in PROMPTS}
        check(len(subset)==4*n and all(len(xs)==n for xs in sets.values()),"incomplete wording group")
        totals,changes = {},{}
        for k,xs in sets.items():
            totals[k] = dict(n=n,strict=sum(x["status"]=="correct" for x in xs.values()),
                             valid=sum(not x["status"].startswith("invalid_") for x in xs.values()),
                             bare_expected=sum(x["bare_expected"] for x in xs.values()),
                             name_correct=sum(x["answer_correct"] or x["bare_expected"] for x in xs.values()))
        for a,b in PAIRS:
            check(sets[a].keys()==sets[b].keys(),"missing counterpart")
            rec = dict(gained=[],lost=[],same=[],changed_wrong=[])
            for key,x in sets[a].items():
                y = sets[b][key]
                check(x["image_sha256"]==y["image_sha256"] and x["expected"]==y["expected"],"image mismatch")
                old,new = [q["status"]=="correct" for q in (x,y)]
                group = ("same" if x["text"]==y["text"] or (new and old) else
                         "gained" if new else "lost" if old else "changed_wrong")
                rec[group].append(key)
            changes[a+"_to_"+b] = rec
        groups[split] = dict(totals=totals,changes=changes)
    return groups


def run(root,source=None,replay=False):
    dev = development(root,True)
    check(not dev["may_check_transfer"],"not part of original selection")
    _,arms,_ = inputs(root,not replay)
    original = read(V3/"data/dev/manifest.jsonl")
    cases = requests(arms,original)
    data = root/"wording/data"
    if source:
        check(not replay and not data.exists(),"new directory required")
        (data/"images").mkdir(parents=True)
        for c in cases[::4]:
            path = c["image_path"]
            folder = source if c["split"]=="dev" else root/"data"
            check(sha(folder/path)==c["image_sha256"],"source image changed")
            copyfile(folder/path,data/path)
    archive(data,{"manifest.jsonl":lines(cases)},not source)
    if source:
        return
    from revisit_dual_v15 import run as revisit
    revisit(root,replay=True)
    folder = root/"wording/dual"
    receipt,output = folder/"run-receipt.json",folder/"predictions.jsonl"
    ref = load(root/"dev/dual/run-receipt.json")
    rec = load(receipt)
    for field in ("model_id","revision","weight_sha256","runner_sha256","software","model_config",
                  "generation","adapter_sha256"):
        check(rec[field]==ref[field],"run drift "+field)
    check(rec["manifest_sha256"]==sha(data/"manifest.jsonl") and rec["cases"]==48,"wrong manifest")
    previous = {}
    for split,subdir in (("train","revisit"),("dev","dev")):
        for row in read(root/subdir/"dual/predictions.jsonl"):
            previous[row["case_id"]] = row
    preds = read(output)
    check([r["case_id"] for r in preds]==[r["case_id"] for r in cases],"prediction order")
    parsed = parse({r["case_id"]:r for r in cases},{r["case_id"]:r for r in preds})
    rows = []
    for c,r in zip(cases,preds,strict=True):
        prior = c["source_id"]+("-wording" if c["split"]=="train" else "")
        old = previous[prior]
        check(r["image_grid_thw"]==old["image_grid_thw"] and r["input_tokens"]>0 and
              1<=r["generated_tokens"]<=rec["generation"]["max_new_tokens"],"unexpected model input")
        if c["wording"]=="original":
            check(r["input_tokens"]==old["input_tokens"],"unmatched original prompt")
        item = {k:c[k] for k in ("case_id","source_id","image_sha256","split","wording","expected")}
        rows.append(dict(item,**parsed[r["case_id"]]["raw"],text=r["output"],
                         bare_expected=r["output"].strip()==c["expected"],
                         reproduced=(old["output"]==r["output"]) if c["wording"]=="original" else None))
    report = dict(scope="Diagnostic only. Same dual adapter, original system prompt, new user wordings.",
                  prompts=PROMPTS,manifest=sha(data/"manifest.jsonl"),receipt=sha(receipt),predictions=sha(output),
                  dev=sha(root/"scores/dev.json"),revisit=sha(root/"scores/revisit.json"),
                  reproduced=sum(x["reproduced"] is True for x in rows),groups=summarize(rows))
    archive(root/"scores",{"wording.json":encode(report),"wording.jsonl":lines(rows)},replay)
    print(report["reproduced"],"of 12 original outputs reproduced")
    for part,result in report["groups"].items():
        print(part,result["totals"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dev",type=Path)
    group.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(args.root,args.dev,args.replay)
