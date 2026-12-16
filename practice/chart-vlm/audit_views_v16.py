"""Replay v12 by annotation status for v16. Never used to rank or select adapters."""
import argparse
from itertools import combinations
from pathlib import Path

from audit_dual_v15 import STATES, V13
from build_ratio_v14 import DAY, PANEL, check, encode, lines, load, panel, sha
from frequency_v13 import analyze
from score_operand_v9 import transition
from score_origin_v13 import paired
from score_response_v4 import archive

V15 = DAY/"dual-v15"
PIN = "7b3a38c6289b0fd74a624b694e686cb8d2634b2beefbf2a64a582b31471c5e78"
MODELS = ("local", "dual", "fixed", "switch")
ROLES = {"difference": ("hl", "hm", "ml"), "read": ("h", "m", "l")}


def view_pairs(rows, task):
    """Extend the v15 scene/role join to reads as well as differences."""
    selected = [r for r in rows if r["task"]==task]
    index = {(r["scene"],r["role"],r["value_labels"]):r for r in selected}
    check(len(index)==len(selected)==96,"missing or duplicate "+task+" view")
    pairs = {}
    for scene in range(1,17):
        for role in ROLES[task]:
            key = f"{scene:02d}-{role}"
            a,b = (index.get((scene,role,view)) for view in (False,True))
            check(a and b and all(a[k]==b[k] for k in ("unit","expected","tick_step","chart_type")),
                  "unmatched views: "+key)
            answers = {}
            for arm in MODELS:
                x,y = (r["outputs"][arm] for r in (a,b))
                for out in (x,y):
                    check(type(out["correct"]) is bool and out["correct"]==(out["status"]=="correct"),
                          "inconsistent strict status")
                    check(not out["correct"] or (out["observed"],out["observed_unit"])==(a["expected"],a["unit"]),
                          "incorrect success: "+key)
                answers[arm] = dict(axis=x["observed"],labels=y["observed"],
                                    state=STATES[x["correct"]+2*y["correct"]])
            pairs[key] = dict(expected=a["expected"],unit=a["unit"],axis=a["case_id"],
                              labels=b["case_id"],answers=answers)
    return pairs


def tables(pairs):
    states = {arm:{k:p["answers"][arm]["state"] for k,p in pairs.items()} for arm in MODELS}
    counts = {arm:{s:list(table.values()).count(s) for s in STATES} for arm,table in states.items()}
    matrices = {}
    for a,b in combinations(MODELS,2):
        matrix = matrices[a+"_to_"+b] = {s:{t:[] for t in STATES} for s in STATES}
        for key in pairs:
            matrix[states[a][key]][states[b][key]].append(key)
    return counts,matrices


def summarize(rows):
    rows = list(rows)
    check(all(set(r["outputs"])==set(MODELS) for r in rows),"unexpected model names")
    differences = view_pairs(rows,"difference")
    reads = view_pairs(rows,"read")
    views,transitions = tables(differences)
    read_views,read_transitions = tables(reads)
    comparisons = {}
    for a,b in combinations(MODELS,2):
        groups = comparisons[a+"_to_"+b] = analyze(rows,a,b)
        for label,view in ((False,"axis"),(True,"labels")):
            subset = [r["outputs"] for r in rows if r["task"]=="read" and r["value_labels"]==label]
            counts = transition((out[a],out[b]) for out in subset)
            counts.update(correct={k:sum(out[k]["correct"] for out in subset) for k in (a,b)},
                          net=counts["gained"]-counts["lost"])
            groups[view+"_reads"] = counts
            for arm in (a,b):
                for part,states in ((view,views),(view+"_reads",read_views)):
                    check(groups[part]["correct"][arm]==states[arm]["both"]+states[arm][view+"_only"],
                          "unreconciled totals")
    scene07 = {k[3:]:v for k,v in (differences|reads).items() if k.startswith("07-")}
    return dict(views=views,transitions=transitions,read_views=read_views,read_transitions=read_transitions,
                comparisons=comparisons,scene07=scene07)


def seen(root,replay=False):
    from train_views_v16 import development
    dev = development(root,True)
    prior = V15/"scores/seen.json"
    check(sha(prior)==PIN,"changed v15 panel results")
    ref = load(prior)
    manifest = PANEL/panel.MANIFEST
    check(sha(manifest)==ref["panel"] and sha(V15/"scores/dev.json")==ref["dev"],"old inputs changed")
    previous = load(V15/"scores/dev.json")["adapters"]
    adapters = dev["adapters"]
    check(adapters["local"]==previous["local"],"different v8 parent")
    folders = dict(local=(V13/"post/local",previous["local"]),dual=(V15/"post/dual",previous["dual"]))
    folders.update({k:(root/"post"/k,adapters[k]) for k in ("fixed","switch")})
    rows,runs = paired(manifest,folders)
    check(all(runs[k]==ref["runs"][k] for k in ("local","dual")),"archived runs changed")
    report = dict(scope="Known v12 panel only. 48 paired differences and 48 paired reads. No selection.",
                  dev=sha(root/"scores/dev.json"),panel=sha(manifest),prior=PIN,runs=runs,**summarize(rows))
    archive(root/"scores",{"seen.json":encode(report),"seen.jsonl":lines(rows)},replay)
    for arm in MODELS:
        print(arm,"differences",report["views"][arm],"reads",report["read_views"][arm])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    seen(args.root,args.replay)
