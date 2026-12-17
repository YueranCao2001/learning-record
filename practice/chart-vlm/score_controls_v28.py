"""Compare explicit operands with raw visual comparisons on a fixed v28 screen."""
import argparse
from pathlib import Path

from base_palette_v28 import compare
from controls_palette_v28 import PILOT, prepare
from score_transfer_v6 import parse
from transfer_layout_v19 import (P, REFERENCE, archive, check, encode, lines, load, read_cases,
                                 read_run, sha)


def read_text(folder, path, adapter):
    receipt,output = folder/"run-receipt.json",folder/"predictions.jsonl"
    rec,ref = load(receipt),load(REFERENCE)
    for k in ("model_id","revision","weight_sha256","model_config","software","generation"):
        check(rec[k]==ref[k],"text inference changed: "+k)
    cases,preds = read_cases(path),read_cases(output)
    check(rec["cases"]==len(cases)==48 and rec["manifest_sha256"]==sha(path) and
          rec["predictions_sha256"]==sha(output) and rec["image_inputs"]==0, "text source mismatch")
    check(rec.get("adapter_sha256")==adapter and rec["exact_loaded_tensors"]==(224 if adapter else 0),
          "text adapter mismatch")
    for key,file in (("runner","run_text_v9.py"),("baseline","run_baseline.py"),
                     ("text_helper","check_operand_text.py")):
        check(rec[key+"_sha256"]==sha(P/file),"text dependency drift")
    sizes = {}
    for k,row in preds.items():
        check(row.get("image_grid_thw") is None and type(row["input_tokens"]) is int and row["input_tokens"]>0
              and type(row["generated_tokens"]) is int and
              1<=row["generated_tokens"]<=rec["generation"]["max_new_tokens"],"text layout")
        sizes[k] = row["input_tokens"]
    parsed = parse({k:dict(q,answer_type="integer") for k,q in cases.items()},preds)
    return parsed,sizes,dict(receipt=sha(receipt),predictions=sha(output),n=len(parsed))


def number(score):
    pred = score["formatted"]
    if type(pred["observed"]) is int and pred["unit_correct"] is True:
        return pred["observed"]
    return None


def compare_rows(rows, arm):
    report = {"n":len(rows)}
    for k in ("direct","given","from_parent_reads","manual"):
        gained,lost,correct = [],[],[]
        for q in rows:
            y = q[arm]
            hit = y[k]==q["expected"]
            if hit:
                correct.append(q["id"])
            if (y["direct"]==q["expected"])!=hit:
                (gained if hit else lost).append(q["id"])
        report[k] = dict(correct=len(correct),gained=gained,lost=lost)
    report["follows_parent_subtraction"] = sum(q[arm]["from_parent_reads"]==q["parent"]["manual"]
                                               and q["parent"]["manual"] is not None for q in rows)
    return report


def contrast(rows,arm):
    return {k:compare_rows(part,arm) for k,part in (
        ("all",rows),("both_read", [r for r in rows if r[arm]["both_reads"]]),
        ("other",[r for r in rows if not r[arm]["both_reads"]]))}


def score(root,replay):
    plan = prepare(root,True)
    baseline = compare(root,True)
    adapters = {"base":None,"parent":load(root/"scores/pilot.json")["parent"]}
    observed,runs = {},{}
    for k in ("given","text"):
        manifest = root/"pilot"/(k+".jsonl")
        layouts = []
        for arm,adapter in adapters.items():
            folder = root/"probe"/(("base-" if arm=="base" else "")+k)
            answers,sizes,runs[folder.name] = (read_text(folder,manifest,adapter) if k=="text" else
                read_run(folder,read_cases(manifest),load(REFERENCE),adapter,manifest))
            layouts.append(sizes)
            observed[arm,k] = {i:number(a) for i,a in answers.items()}
        check(layouts[0]==layouts[1],"base and parent saw different inputs")
    rows,text = [],[]
    for q in plan["links"]:
        i,v = q["scene"],q["view"]
        s = baseline["scenes"][i-1]
        row = dict(id=f"{i:02d}-{v}",expected=s["expected"],operands=s["operands"],parent_reads=q["reads"])
        other = dict(scene=i,expected=s["expected"])
        for arm in adapters:
            g = s[arm][v]
            row[arm] = dict(direct=g["values"]["diff"],manual=g["manual"],both_reads=g["both_reads"],
                            given=observed[arm,"given"][q["given"]],
                            from_parent_reads=observed[arm,"given"][q["from_reads"]])
            other[arm] = {mode:observed[arm,"text"][q["series"]+"-"+mode]
                          for mode in ("given_text","arithmetic")}
        check(row["parent"]["manual"]==q["reads"][0]-q["reads"][1],"subtraction mismatch")
        rows.append(row)
        if v=="a":
            text.append(other)
    check(len(rows)==48 and len(text)==24,"incomplete controls")
    text_summary = {m:{k:sum(r[m][k]==r["expected"] for r in text) for k in ("given_text","arithmetic")}
                    for m in adapters}
    report = dict(pilot=PILOT,script=sha(Path(__file__)),base=sha(root/"scores/base.json"),
                  controls=sha(root/"pilot/controls.json"),runs=runs,
                  scope="Diagnostic only. Replay each image model with the same explicit parent reads. "
                  "Manual uses that model's own independent reads. Text once per scene. Gains/losses vs direct.",
                  visual={m:contrast(rows,m) for m in adapters},text=text_summary,per_scene=text)
    archive(root/"scores",{"controls.json":encode(report),"controls.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--replay",action="store_true")
    args = arg.parse_args()
    result = score(args.root,args.replay)
    print(result["text"])
    for name,parts in result["visual"].items():
        print(name,{k:v["correct"] for k,v in parts["all"].items() if isinstance(v,dict)})
