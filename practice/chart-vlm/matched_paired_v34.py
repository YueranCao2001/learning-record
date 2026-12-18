"""Matched re-evaluation on a frozen transfer panel. Never feeds the gate."""
import argparse
from pathlib import Path

from route_shift_v31 import evaluate
from matched_borrow_v33 import flags, compare, routes
from transfer_paired_v34 import panel, score
from transfer_layout_v19 import REFERENCE, archive, check, encode, lines, load, read_cases, read_run, sha

ARMS = ("base","parent","direct","joint")


def group(part):
    summary = dict(n=len(part),correct={},joint_vs={})
    for m in ARMS:
        summary["correct"][m] = sum(flags(part,m).values())
        if m!="joint":
            summary["joint_vs"][m] = compare(flags(part,m),flags(part,"joint"))
    return summary


def review(root,replay):
    result = score(root,panel(root),True)
    sub = root/"scores"
    dev = load(sub/"dev.json")
    adapters = dict(base=None,parent=dev["adapters"]["parent"],direct=dev["adapters"]["direct"],
                    joint=dev["adapters"]["joint"])
    src = root/"transfer/data/combined.jsonl"
    cases = read_cases(src)
    settings = load(REFERENCE)
    all_rows = {k:dict(case_id=k,scene=q["scene"],view="labels" if q["value_labels"] else "axis",
                       task=q["task"],expected=q["expected"],unit=q["unit"]) for k,q in cases.items()}
    info = dict(scope="Retrospective only. The frozen transfer decision uses direct responses. "
                      "The two-read alternative uses the v31 parser and only the model's own read predictions.",
                sources={f.name:sha(f) for f in (Path(__file__),Path(__file__).with_name("route_shift_v31.py"),
                                                sub/"transfer.json",src,Path(__file__).with_name("matched_borrow_v33.py"))},runs={},models={},groups={},routing={})
    for m in ARMS:
        primary = m in ("base","joint")
        folder = root/("transfer" if primary else "extra")/m
        scores,layout,stamp = read_run(folder,cases,settings,adapters[m],src)
        if primary:
            check(result["runs"][m]==stamp,"primary answer drift")
        if m=="base":
            reference = layout
        check(layout==reference and list(scores)==list(cases),"changed model input")
        info["runs"][m] = stamp
        stat,computed = evaluate(cases,read_cases(folder/"predictions.jsonl"),scores)
        check(stat["matched"]==96,"unmatched question")
        info["models"][m] = stat
        for k,q in cases.items():
            answer = scores[k]["formatted"]
            obs = all_rows[k][m] = dict(value=answer["observed"],strict=answer["status"]=="correct")
            if k in computed:
                r = computed[k]
                obs.update(computed=r["formatted"]["correct"],value_from_reads=r["formatted"].get("output"),
                           both_reads=all(scores[i]["formatted"]["status"]=="correct" for i in r["reads"]),
                           reads=r["reads"])
    rows = list(all_rows.values())
    for name in ("axis","labels","probes"):
        part = [r for r in rows if ("probes" if r["task"]=="read" else r["view"])==name]
        check(len(part)==(96 if name=="probes" else 48),"bad group size")
        block = info["groups"][name] = group(part)
        check(all(result["metrics"][name]["formatted"]["correct"][m]==block["correct"][m]
                  for m in ("base","joint")),"gating drift")
        if name!="probes":
            info["routing"][name] = {m:routes(part,m) for m in ARMS}
    archive(sub,{"matched.json":encode(info),"matched.jsonl":lines(rows)},replay)
    return info


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    info = review(args.root,args.replay)
    for name,block in info["groups"].items():
        print(name,block["correct"])
    for m in ARMS:
        print(m,info["models"][m]["formatted"]["correct"])
