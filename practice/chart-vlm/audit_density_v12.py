"""Descriptive checks after the v12 decision. These never promote a checkpoint."""
import argparse
from collections import Counter
from pathlib import Path

from build_density_v12 import ARMS, DAY, PANEL, panel, read
from score_density_v12 import archive, check, encode, lines, load, score, sha
from score_operand_v9 import compact, transition
from score_prompt_v10 import read_run
from score_dev import read_cases


def exposure(root):
    # Partition the *same eight training slots*, regardless of which lower category was queried.
    slots = {k:read(root/"data"/(k+".jsonl")) for k in ARMS}
    changed = {a["case_id"]:str(a["tick_step"]) for a,b in zip(slots["control"],slots["both"],strict=True)
               if a!=b}
    check(Counter(changed.values())=={"10":4,"20":4},"changed targets")
    logs,stats = {},{}
    for key in ARMS:
        logs[key] = load(root/"train"/key/"train-receipt.json")["step_logs"]
        stats[key] = {}
        for tick in ("10","20"):
            subset = [x for x in logs[key] if changed.get(x["case_id"])==tick]
            stats[key][tick] = dict(steps=[x["step"] for x in subset],tokens=sum(x["supervised_tokens"] for x in subset),
                                    before_clip_above_one=sum(x["gradient_norm_before_clip"]>1 for x in subset),
                                    mean_loss=sum(x["loss"] for x in subset)/len(subset))
    for left,right,tick in (("control","ten","10"),("control","twenty","20"),
                            ("ten","both","20"),("twenty","both","10")):
        first = min(stats[left][tick]["steps"])
        check(logs[left][:first-1]==logs[right][:first-1], "unexpected training difference before switch")
    def answers(folder):
        return {r["case_id"]:r["output"] for r in read(folder/"predictions.jsonl")}
    full = answers(DAY/"mask-v6/dev/full")
    check(len(full)==48, "parent development count")
    equal = {}
    for arm in ARMS:
        current = answers(root/"dev"/arm)
        check(full.keys()==current.keys(),"changed development IDs")
        equal[arm] = sum(full[k]==current[k] for k in current)
    return dict(slots=stats,equal_to_parent=equal,reference=sha(DAY/"mask-v6/dev/full/predictions.jsonl"))


def endpoints(rows):
    """Separate single-point requests. No statement about the hidden steps of a direct answer."""
    by_id = {r["case_id"]:r for r in rows}
    out = []
    for r in rows:
        if r["task"]!="difference":
            continue
        prefix,edge = r["case_id"].rsplit("-",1)
        high,low = [by_id[prefix+"-"+role] for role in edge]
        check(high["expected"]-low["expected"]==r["expected"],"incorrect edge")
        exact,correct = {},{}
        for model,item in r["outputs"].items():
            exact[model] = all(p["outputs"][model]["correct"] for p in (high,low))
            correct[model] = item["correct"]
        out.append(dict(case_id=r["case_id"],expected=r["expected"],labels=r["value_labels"],
                        short=r["expected"]<r["tick_step"],exact=exact,correct=correct))
    report = {}
    for name,items in (("all",out),("axis",[x for x in out if not x["labels"]]),
                       ("labels",[x for x in out if x["labels"]]),("short",[x for x in out if x["short"]])):
        summary = {}
        common = [r for r in items if all(r["exact"].values())]
        for model in ("base",*ARMS):
            both = [r for r in items if r["exact"][model]]
            summary[model] = dict(endpoints_exact=len(both), also_direct=sum(r["correct"][model] for r in both),
                                  correct_on_common=sum(r["correct"][model] for r in common))
        report[name] = dict(n=len(items),common=len(common),models=summary)
    return report


def stability(rows):
    """Compare base predictions when all three targets move but the correct differences stay fixed."""
    old = DAY/"panel-v11/data/combined.jsonl"
    old_cases = read_cases(old)
    new_cases = read_cases(PANEL/panel.MANIFEST)
    before,_,run = read_run(DAY/"triangle-v11/runs/base",old_cases,
                            load(DAY/"operand-v9/visual/base/run-receipt.json"),None,old)
    check(run==load(DAY/"triangle-v11/transfer/summary.json")["runs"]["base"],"unexpected reference run")
    data = []
    for row in rows:
        if row["task"]!="difference":
            continue
        k = row["case_id"]
        old_k = k.replace("triangle-v12-","triangle-v11-")
        a,b = old_cases[old_k],new_cases[k]
        check(all(a[f]==b[f] for f in ("question","unit","expected","indices","chart_type","tick_step",
                                       "value_labels","color","source_group")) and
              a["operands"]!=b["operands"] and a["image_sha256"]!=b["image_sha256"],"unmatched pair")
        data.append(dict(case_id=k,expected=b["expected"],labels=b["value_labels"],v11=a["operands"],
                         v12=b["operands"],old=compact(before[old_k]),new=row["outputs"]["base"]))
    check(len(data)==96,"comparison count")
    summary = {}
    for label,flag in (("axis",False),("labels",True)):
        sub = [r for r in data if r["labels"]==flag]
        summary[label] = dict(**transition((r["old"],r["new"]) for r in sub),
                              value_changed=sum(r["old"]["observed"]!=r["new"]["observed"] for r in sub))
    return summary,data


def audit(root,replay):
    decision = score(root,True)
    rows = read(root/"scores/panel.jsonl")
    report = dict(scope="After decision, diagnostic only.",decision=sha(root/"scores/panel.json"),
                  training=exposure(root),endpoints=endpoints(rows))
    files = {}
    if decision["transfer"] is not None:
        report["base_same_gap"],pairs = stability(rows)
        files["base-same-gap.jsonl"] = lines(pairs)
    files["audit.json"] = encode(report)
    archive(root/"scores",files,replay)
    print("Development outputs equal to full:",report["training"]["equal_to_parent"])
    print("Base same-gap changes:",report.get("base_same_gap"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
