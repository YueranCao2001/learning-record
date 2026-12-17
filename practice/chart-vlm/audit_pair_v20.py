"""Post-decision attribution. Cross endpoint reads and direct differences by chart ID."""
import argparse
from collections import Counter
from pathlib import Path

from transfer_layout_v19 import (
    MANIFEST, REFERENCE, archive, changes, check, encode, lines, load,
    read, read_cases, read_run, run_panel, sha,
)
from transfer_pair_v20 import panel



def flags(data, arm="pair"):
    index = {(r["image_id"],r["role"]):r for r in data}
    check(len(index)==len(data)==192 and len({k[0] for k in index})==32,"grid")
    out = []
    for row in data:
        if row["task"]!="difference":
            continue
        a,b = [index[row["image_id"],name] for name in row["role"]]
        check(all(q["image_sha256"]==row["image_sha256"] and q["task"]=="read" for q in (a,b))
              and [a["expected"],b["expected"]]==row["operands"]
              and a["expected"]-b["expected"]==row["expected"],"misaligned endpoints")
        info = {k:row[k] for k in ("scene","case_id","role","value_labels","expected","operands")}
        for name in ("base","parent",arm):
            x,y,z = [q["outputs"][name]["formatted"] for q in (a,b,row)]
            both = x["status"]==y["status"]=="correct"
            info[name] = dict(reads=[x["observed"],y["observed"]],direct=z["observed"],
                              both_reads=both,direct_correct=z["status"]=="correct")
        out.append(info)
    check(len(out)==96, "missing differences")
    return out


def summarize(data, table, arm="pair"):
    result = {}
    for labels in (False,True):
        items = [q for q in table if q["value_labels"]==labels]
        reads = [q for q in data if q["value_labels"]==labels and q["task"]=="read"]
        check(len(items)==len(reads)==48,"coverage")
        out = result["labels" if labels else "axis"] = {}
        for name in ("base","parent",arm):
            good = [q for q in items if q[name]["both_reads"]]
            errors = [q for q in items if not q[name]["direct_correct"]]
            out[name] = dict(single_correct=sum(q["outputs"][name]["formatted"]["status"]=="correct"
                                               for q in reads),direct_correct=48-len(errors),
                             both_reads=len(good),joint=sum(q[name]["direct_correct"] for q in good),
                             wrong_despite_reads=[q["case_id"] for q in good if not q[name]["direct_correct"]],
                             wrong_values=dict(Counter(str(q[name]["direct"]) for q in errors)))
        for task,group in (("difference",items),("read",reads)):
            def correct(q,k):
                return (q[k]["direct_correct"] if task=="difference"
                        else q["outputs"][k]["formatted"]["status"]=="correct")
            out[task+"_parent_to_"+arm] = changes(*({q["case_id"]:correct(q,k) for q in group}
                                                    for k in ("parent",arm)))
    return result


def audit(root, replay):
    arm = load(root/"scores/dev.json")["candidate"]
    if arm=="late":
        from transfer_layer_v21 import panel as layer_panel
        audit_info = layer_panel(root)
    else:
        check(arm=="pair", "unknown treatment")
        audit_info = panel(root, arm="pair")
    report = run_panel(root,audit_info,True,arm)
    check(not report["may_check_reload"], "postmortem requires a failed transfer")
    dev = load(root/"scores/dev.json")
    path = root/"transfer/data"/MANIFEST
    source = root/"scores/transfer.jsonl"
    data = read(source)
    scores, sizes, runs = read_run(root/"post/parent",read_cases(path),load(REFERENCE),
                                   dev["adapters"]["parent"],path)
    orig = read_cases(root/"transfer"/arm/"predictions.jsonl")
    check(all(orig[k]["input_tokens"]==sizes[k] for k in orig),"prompt mismatch")
    for q in data:
        q["outputs"]["parent"] = scores[q["case_id"]]
    rows = flags(data,arm)
    info = dict(scope="Previously scored {version} panel only. Independent prompts, formatted strict. "
                      "Never combine predictions to replace the direct answer.".format(version="v20" if arm=="pair" else "v21"),
                source=sha(source), parent_run=runs, groups=summarize(data,rows,arm))
    archive(root/"scores", {"attribution.json":encode(info),"attribution.jsonl":lines(rows)},replay)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
