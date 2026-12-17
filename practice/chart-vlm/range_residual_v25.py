"""Exploratory comparison against v21 on identical images. Does not select an adapter."""
import argparse
from pathlib import Path
from audit_triad_v23 import summarize
from transfer_layout_v19 import (MANIFEST, REFERENCE, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)
from transfer_residual_v25 import panel,score

ARMS = ("base","parent","residual")


def coverage(q):
    if q["task"]=="read":
        values = [q["expected"]]
    else:
        check(q["task"]=="difference" and len(q["operands"])==2, "invalid endpoints")
        values = q["operands"]
    # The training frame is eight intervals tall, regardless of the current render.
    return sum(value>8*q["tick_step"] for value in values)


def compare(rows):
    flags = {m:{q["case_id"]:q["outputs"][m]["formatted"]["status"]=="correct"
                for q in rows} for m in ARMS}
    check(len(rows)==len(flags["base"]), "duplicate ids")
    return dict(n=len(rows),correct={m:sum(d.values()) for m,d in flags.items()},
                relative_to_base=changes(flags["base"],flags["residual"]),
                relative_to_parent=changes(flags["parent"],flags["residual"]))


def split(rows):
    report = {}
    for task in ("difference","read"):
        for flag in (False,True):
            part = [q for q in rows if q["task"]==task and q["value_labels"] is flag]
            check(len(part)==48,"missing stratum")
            cuts = {str(n):[q for q in part if coverage(q)==n]
                    for n in range(3 if task=="difference" else 2)}
            check(sum(map(len,cuts.values()))==48,"incomplete split")
            report[task+("_labels" if flag else "_axis")] = dict(
                all=compare(part),out_of_frame={n:compare(group) for n,group in cuts.items() if group},
                by_step={str(step):compare([q for q in part if q["tick_step"]==step]) for step in (10,20)})
    return report


def run(root,replay):
    data = panel(root)
    decision = score(root,data,True)
    dev = load(root/"scores/dev.json")
    manifest = root/"transfer/data"/MANIFEST
    check(data["intervals"]==10 and data["manifest"]==
          "0758bf14cb1b41ff6a48a6095944210af0b72678aaaa0353fe16b345c1725972","wrong panel")
    cases = read_cases(manifest)
    scores,runs = {},{}
    for arm in ARMS:
        folder = root/("extra" if arm=="parent" else "transfer")/arm
        scores[arm],size,runs[arm] = read_run(folder,cases,load(REFERENCE),dev["adapters"].get(arm),manifest)
        if arm=="base":
            ref = size
        check(ref==size,"unequal prompts")
        if arm!="parent":
            check(runs[arm]==decision["runs"][arm],"decision inputs changed")
    rows = [dict(q,outputs={arm:scores[arm][k] for arm in ARMS}) for k,q in cases.items()]
    original = [dict(q,outputs={arm:q["outputs"][arm] for arm in ("base","residual")}) for q in rows]
    archive(root/"scores",{"transfer.jsonl":lines(original)},True)
    report = dict(scope="Post-hoc only. Count operands above the original eight-interval frame. "
                        "Do not infer an isolated effect of scale from these data.",
                  decision=sha(root/"scores/transfer.json"),script=sha(Path(__file__)),
                  runs=runs,range_check=split(rows),**summarize(rows))
    archive(root/"scores",{"range.json":encode(report),"range.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    for name,part in run(args.root,args.replay)["range_check"].items():
        print(name,part["all"]["correct"])
