"""After a veto only, measure both frozen adapters on identical charts. No gate is changed."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from transfer_layout_v19 import (REFERENCE, REF_SHA, archive, check, encode, lines, load,
                                  read_cases, read_run, sha)

DAY = Path(__file__).resolve().parent / "results/2026-12-21"
PREVIOUS = DAY/"endpoints-v61"
FIXED_MANIFEST = "238e157ba7119924773bb32493742524e3963ebe4f96e6671f080de0edcaecaf"


def eligibility(root):
    check(root.name=="optics-v62", "unknown diagnostic")
    prev = load(PREVIOUS/"scores/transfer.json")
    check(not prev["may_check_reload"] and not (PREVIOUS/"scores/reload.json").exists(), "v61 stop")
    scores = root/"scores"
    stop = scores/"transfer.json"
    if load(stop)["may_check_reload"]:
        check(load(scores/"reload.json")["may_check_regression"], "reload mismatch")
        stop = scores/"regression.json"
        check(not load(stop)["may_open_fresh"], "cannot compare before formal gates finish")
    else:
        check(not (scores/"reload.json").exists(), "evidence after transfer veto")
    check(not (root/"independent").exists(), "unexpected independent set")
    manifest = root/"transfer/data/combined.jsonl"
    check(sha(manifest)==FIXED_MANIFEST and sha(REFERENCE)==REF_SHA,"changed inputs")
    adapters = {}
    for source,arm in ((PREVIOUS,"endpoints"),(root,"optics")):
        dev = load(source/"scores/dev.json")
        check(dev["checkpoint"]=="s032" and dev["candidate"]==arm and dev["may_check_transfer"],
              "not the originally selected adapter")
        adapters[arm] = dev["adapters"][arm]
        check(adapters[arm]==load(source/"train/s032/train-receipt.json")["artifact_sha256"]
              ==load(source/"scores/transfer.json")["adapter"], "adapter identity mismatch")
    check(adapters["endpoints"] != adapters["optics"], "expected two distinct adapters")
    return manifest,adapters,stop


def paired(rows):
    check(len(rows)==192 and len({q["case_id"] for q in rows})==192, "unexpected case inventory")
    results = {}
    for task, marked in (("difference",False), ("difference",True), ("read",False), ("read",True)):
        part = [q for q in rows if q["task"]==task and q["value_labels"] is marked]
        check(len(part)==48 and len({q["scene"] for q in part})==16,"unbalanced panel")
        counts = Counter()
        by_scene = defaultdict(int)
        for row in part:
            a,b = (row["outputs"][k]["formatted"] for k in ("endpoints","optics"))
            left,right = a["status"]=="correct", b["status"]=="correct"
            counts["v61"] += left
            counts["v62"] += right
            counts["gained"] += right and not left
            counts["lost"] += left and not right
            counts["kept"] += left and right
            counts["missed"] += not left and not right
            counts["same_number_and_unit"] += (a["observed"],a["observed_unit"])==(b["observed"],b["observed_unit"])
            by_scene[row["scene"]] += int(right)-int(left)
        difference = counts["v62"]-counts["v61"]
        check(difference==counts["gained"]-counts["lost"]==sum(by_scene.values()),"paired count mismatch")
        rest = [difference-delta for delta in by_scene.values()]
        results[task+("_marked" if marked else "_plain")] = dict(counts,net=difference,
                 omit_one_scene=[min(rest),max(rest)],by_scene=dict(sorted(by_scene.items())))
    return results


def compare(root,replay=False):
    manifest,adapters,stop = eligibility(root)
    cases=read_cases(manifest)
    tables, proofs = {}, {}
    reference=load(REFERENCE)
    lengths=None
    for arm,folder in (("base",root/"transfer/base"),("optics",root/"transfer/optics"),
                       ("endpoints",root/"matched/endpoints")):
        table,layout,proof=read_run(folder,cases,reference,adapters.get(arm),manifest)
        if lengths is None:
            lengths=layout
        check(layout==lengths,"unequal prompts")
        tables[arm]=table
        proofs[arm]=proof
    official=read_cases(root/"scores/transfer.jsonl")
    pairs=[]
    for key,case in cases.items():
        outputs={k:t[key] for k,t in tables.items()}
        check(official[key]==dict(case,outputs={k:outputs[k] for k in ("base","optics")}),
              "changed official record")
        pairs.append(dict(case_id=key,scene=case["scene"],task=case["task"],value_labels=case["value_labels"],
                          expected=case["expected"],unit=case["unit"],outputs=outputs))
    report=dict(scope="Only a matched diagnostic after veto. No candidate selection or release decision.",
                manifest=FIXED_MANIFEST,adapters=adapters,runs=proofs,v62_stop=sha(stop),
                v61_stop=sha(PREVIOUS/"scores/transfer.json"),script=sha(Path(__file__)),results=paired(pairs))
    archive(root/"matched",{"summary.json":encode(report),"paired.jsonl":lines(pairs)},replay)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,default=DAY/"optics-v62")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--before",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.before:
        print(eligibility(args.root)[-1].name)
    else:
        for key,metrics in compare(args.root,args.replay)["results"].items():
            print(key,metrics["v61"],metrics["v62"],metrics["gained"],metrics["lost"],metrics["omit_one_scene"])
