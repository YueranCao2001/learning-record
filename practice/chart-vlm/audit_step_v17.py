"""Replay the known v16 panel and track spillover outside 9/10. Never used for selection."""
import argparse
from itertools import combinations
from pathlib import Path

from build_views_v16 import DAY, check, encode, lines, load, read, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive
from score_views_v16 import groups, results

V16 = DAY/"views-v16"
PIN = "a4164e922946f61cd6a1c98102c611402bf0a3dab37ca4dc0138b3cbea4292f5"
HISTORY = ("local", "switch")
MODELS = HISTORY + ("repeat", "paired")
TARGETS = (9, 10)


def split_counts(triples, arm, outside):
    # Count only direct answers. The endpoint probes are not separate differences.
    direct = {q["case_id"]:q["outputs"][arm]["raw"] for q,_,_ in triples}
    flags = {k:x["status"]=="correct" for k,x in direct.items()}
    row = dict(n=len(flags),correct=sum(flags.values()))
    if outside:
        ids = {str(target):[k for k,x in direct.items() if x["observed"]==target] for target in TARGETS}
        changed = {k:x["observed"] in TARGETS for k,x in direct.items()}
        check(not any(flags[k] and changed[k] for k in flags),"impossible outside success")
        row.update(answered_9_or_10=sum(changed.values()),by_answer=ids)
    return row, flags


def movement(a,b):
    stats = changes(a,b)
    return dict(stats,net=stats["gained"]-stats["lost"])


def summarize(rows):
    parts = groups(rows)
    triples = parts["axis"]+parts["labels"]
    sets = {"inside":[t for t in triples if t[0]["expected"] in TARGETS],
            "outside":[t for t in triples if t[0]["expected"] not in TARGETS]}
    check((len(sets["inside"]),len(sets["outside"]))==(8,40),"v16 split drift")
    summaries,flags,shifts = {},{},{}
    for arm in MODELS:
        summary,flag,_ = results(parts,arm,"raw")
        for name,items in sets.items():
            summary[name],flag[name] = split_counts(items,arm,name=="outside")
        check(summary["inside"]["correct"]+summary["outside"]["correct"]==
              sum(summary[v]["diff"]["correct"] for v in parts),"unreconciled direct scores")
        summaries[arm],flags[arm] = summary,flag
    for a,b in combinations(MODELS,2):
        shift = {k:movement(f,flags[b][k]) for k,f in flags[a].items()}
        # Separate a new 9/10 response that loses a correct answer from one replacing another error.
        def hits(arm):
            return {k for ids in summaries[arm]["outside"]["by_answer"].values() for k in ids}
        entered = hits(b)-hits(a)
        left = hits(a)-hits(b)
        shift["outside_9_or_10"] = dict(entered=sorted(entered),left=sorted(left),
            from_correct=sorted(k for k in entered if flags[a]["outside"][k]),
            to_correct=sorted(k for k in left if flags[b]["outside"][k]))
        shifts[a+"_to_"+b] = shift
    return dict(arms=summaries,comparisons=shifts)


def seen(root,replay=False):
    from train_step_v17 import development
    dev = development(root,True)
    prior = V16/"scores/probe.json"
    check(sha(prior)==PIN and sha(REFERENCE)==REF_SHA,"changed reference")
    ref = load(prior)
    manifest = V16/"data/probe.jsonl"
    check(sha(manifest)==ref["manifest"] and sha(V16/"scores/dev.json")==ref["dev"],"old input drift")
    old = load(V16/"scores/dev.json")["adapters"]
    check(old["local"]==dev["adapters"]["local"],"different v8 parent")
    adapters = {k:old[k] if k in HISTORY else dev["adapters"][k] for k in MODELS}
    check(len({a["adapter_model.safetensors"] for a in adapters.values()})==4,"duplicate adapters")
    cases = {r["case_id"]:r for r in read(manifest)}
    scores,layouts,runs = {},{},{}
    for arm in MODELS:
        folder = (V16/"probe" if arm in HISTORY else root/"post")/arm
        scores[arm],layouts[arm],runs[arm] = read_run(folder,cases,load(REFERENCE),adapters[arm],manifest)
        check(layouts[arm]==layouts["local"],"input tokens changed")
    rows = [dict(case,outputs={arm:scores[arm][k] for arm in MODELS}) for k,case in cases.items()]
    summary = summarize(rows)
    for arm in HISTORY:
        expected = ref["arms"][arm]["raw"]
        check(runs[arm]==ref["runs"][arm] and all(summary["arms"][arm][k]==v for k,v in expected.items()),
              "changed historical result")
    report = dict(scope="Known v16 panel. Raw strict. Inside means true gap 9 or 10. No selection.",
                  dev=sha(root/"scores/dev.json"),manifest=sha(manifest),prior=PIN,runs=runs,**summary)
    for r in rows:
        r["outputs"] = {k:v["raw"] for k,v in r["outputs"].items()}
    archive(root/"scores",{"seen.json":encode(report),"seen.jsonl":lines(rows)},replay)
    for arm,t in summary["arms"].items():
        print(arm,t["states"],"inside",t["inside"]["correct"],"outside",t["outside"]["correct"],
              "outside answered 9/10",t["outside"]["answered_9_or_10"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    seen(args.root,args.replay)
