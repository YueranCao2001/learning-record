"""Check the single-response method on three historical diagram layouts. Diagnostic only."""
import argparse
from pathlib import Path
import re
import shutil

from history_borrow_v33 import audit
from inspect_equation_v33 import AUX
from score_stop_v7 import PANELS
from single_borrow_v33 import PUBLIC, assess
from transfer_layout_v19 import (REFERENCE, REF_SHA, archive, check, encode, lines,
                                 load, read_cases, sha)


FORMS = tuple(re.compile(p) for p in (
    r"按这张图，([一-鿿]+)比([一-鿿]+)多了多少([个人件份张盒])？",
    r"看图回答，([一-鿿]+)的数量比([一-鿿]+)多多少([个人件份张盒])？",
    r"根据图中的数据，([一-鿿]+)比([一-鿿]+)多出多少([个人件份张盒])？",
))


def canonical(question):
    for pattern in FORMS:
        match = pattern.fullmatch(question)
        if match and match[1]!=match[2]:
            return f"请算出「{match[1]}」比「{match[2]}」多出的数量，单位为{match[3]}。"
    return None


def prepare(root,images=None):
    audit(root,True)
    folder = root/"legacy/data"
    chart,cases,grids = {},{},{}
    for name,(d,_) in PANELS.items():
        preds = read_cases(root/"regression"/name/"predictions.jsonl")
        pool = read_cases(d/"manifest.jsonl")
        for key,q in pool.items():
            # Keep the original text for inference. Only parsing uses canonical form.
            check((canonical(q["question"]) is not None)==(q["task"]=="difference"),"unsupported prompt")
            if q["task"]!="difference":
                continue
            check(key not in cases and key in preds,"duplicate or unknown ID")
            cases[key] = q
            grids[key] = preds[key]["image_grid_thw"]
            chart[key] = {k:q[k] for k in PUBLIC}
            src = Path(q["image_path"])
            check(not src.is_absolute() and src.parent==Path("images") and src.suffix==".png","image path")
            if images:
                source = images[name]/src
                dest = folder/src
                check(sha(source)==q["image_sha256"] and not dest.exists(),"invalid original chart")
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(source,dest)
            if (folder/"images").exists():
                check(sha(folder/src)==q["image_sha256"],"pixel drift")
    check(len(chart)==len({q["image_path"] for q in chart.values()})==48,"wrong coverage")
    archive(folder,{"requests.jsonl":lines(list(chart.values()))},images is None)
    return cases,grids


def measure(root,replay=False):
    cases,grids = prepare(root)
    out = root/"scores"
    folder = root/"legacy"
    inputs = folder/"data/requests.jsonl"
    meta = folder/"equation/run-receipt.json"
    answers = folder/"equation/predictions.jsonl"
    ref = load(REFERENCE)
    ref["generation"]["system_prompt"] = AUX
    rec = load(meta)
    check(sha(REFERENCE)==REF_SHA and all(rec[k]==ref[k] for k in ("model_id","revision","weight_sha256",
          "runner_sha256","model_config","software","generation")) and
          rec["manifest_sha256"]==sha(inputs) and rec["cases"]==48 and
          rec["adapter_sha256"]==load(out/"regression.json")["adapter"],"changed historical run")
    preds = read_cases(answers)
    history = read_cases(out/"history.jsonl")
    check(list(cases)==list(preds)==list(history),"row mismatch")
    result = dict(scope="Historical difference questions only. This diagnostic cannot lift a regression veto.",
                  code=sha(Path(__file__)),requests=sha(inputs),history=sha(out/"history.jsonl"),
                  receipt=sha(meta),predictions=sha(answers),panels={})
    rows = []
    for k,q in cases.items():
        h = history[k]
        r = preds[k]
        check(r["image_grid_thw"]==grids[k] and 0<r["generated_tokens"]<=rec["generation"]["max_new_tokens"]
              and r["input_tokens"]>0 and q["operands"]==h["operands"] and q["expected"]==h["expected"],
              "case or response drift")
        old = h["v33"]
        info = dict(strict=old["direct"]==q["expected"] and not old["unit_mismatch"],
                    computed=old["program_correct"],both_reads=old["both_read_exact"])
        entry = assess(dict(q,question=canonical(q["question"])),r["output"],info)
        rows.append(dict(case_id=k,panel=k.split("-")[0],view="labels" if q["value_labels"] else "axis",
                         operands=q["operands"],expected=q["expected"],direct_value=old["direct"],
                         separate_reads=old["reads"],**entry))
    for tag in PANELS:
        block = result["panels"][tag] = {}
        for view in ("axis","labels"):
            group = [r for r in rows if r["panel"]==tag and r["view"]==view]
            check(len(group)==8,"group drift")
            block[view] = {k:sum(r[k] for r in group) for k in (
                "direct","twice","read_both","emitted","both","correct","coincidence","consistent")}
    archive(out,{"legacy.json":encode(result),"legacy.jsonl":lines(rows)},replay)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--images",type=Path,nargs=3,metavar=("V3","V4","V5"))
    flags.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.images:
        prepare(args.root,dict(zip(("v3","v4","v5"),args.images,strict=True)))
    else:
        print(measure(args.root,args.replay)["panels"])
