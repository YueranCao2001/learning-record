"""Frozen comparison of the 200-step checkpoint with an additional 32 read updates."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from build_offset import encode
from build_short_contrast import check, lines, sha
from build_stop_v7 import DAY, P, verify
from score_dev import read_cases
from score_follow_v4 import compare, regression_ok, verify_inputs
from score_mask_v6 import archive, change, load, score, verify_training
from score_motion_v5 import PANEL, PAST
from score_response_v4 import eligibility
from score_short_contrast import exact_reload
from score_transfer_v6 import groups, parse, summarize

DATA = DAY/"panel-v7/data"
MASK = DAY/"mask-v6"
PLAN = P/"stop-plan-v7.json"
PIN = "12e0af810adb59e1c0fd43378b9bfa64eee5c8ebbca47b9f21564eeabedbb467"
PANELS = {**PAST,"v5":(PANEL/"data/holdout",DAY/"motion-v5/independent/base")}


def preflight():
    check(sha(PLAN)==PIN, "changed protocol")
    plan = load(PLAN)
    check(sha(DATA/"audit.json")==plan["panel"] and
          verify(DATA)["files"]["combined.jsonl"]==plan["combined"], "changed input")
    dev = score(MASK,True)
    check(sha(MASK/"scores/dev.json")==plan["development"], "changed development")
    records, _ = verify_training(MASK,True)
    adapters = {}
    for key,digest in plan["model_receipts"].items():
        check(sha(MASK/"train"/key/"train-receipt.json")==digest, "wrong checkpoint")
        adapters[key] = records[key]["artifact_sha256"]
    candidate = plan["candidate"]
    ranking = dict(dev["original"],dev_ranking=[candidate])
    check(eligibility(ranking,dev["protection"])==candidate, "gate failure")
    return plan,adapters


def aggregate(cases, probes, scores):
    # Each block has 12 matched annotation pairs and 48 probes, as in transfer-v6.
    blocks = {}
    for side in ("on","off"):
        main = {k:r for k,r in cases.items() if r["lower_tick"]==side}
        extra = {k:r for k,r in probes.items() if r["lower_tick"]==side}
        sets = groups(main,extra)
        check(len(main)==24 and len(extra)==48 and len(sets["axis"])==len(sets["labels"])==12,
              "unbalanced block")
        blocks[side] = summarize(main,sets,scores)
    total = {k:{field:value+blocks["off"][k][field] for field,value in row.items()}
             for k,row in blocks["on"].items()}
    return dict(all=total,**blocks)


def measure(folder, key, artifact, cases, probes, digest):
    path = folder/key
    if key!="base":
        args = SimpleNamespace(manifest=DATA/"manifest.jsonl",protocol=P/"release-protocol-v1.json",
                               base=folder/"base",candidate=path)
        info = verify_inputs(args,DATA/"probes.jsonl",144)
        check(info["combined_manifest_sha256"]==digest and info["adapter_sha256"]==artifact,"wrong run")
    source = path/"predictions.jsonl"
    predictions = read_cases(source)
    signature = [(k,r["input_tokens"],r["image_grid_thw"]) for k,r in predictions.items()]
    scores = parse(cases|probes,predictions)
    stats = aggregate(cases,probes,scores)
    evidence = dict(predictions=sha(source),receipt=sha(path/"run-receipt.json"))
    return stats,scores,evidence,signature


def delta(before,after,cases,probes):
    result = {}
    for key,ids in (("difference",cases),("probes",probes)):
        result[key] = change(*[{k:tab[k]["formatted"] for k in ids} for tab in (before,after)])
        breakdown = {}
        for group in ("short","equal","long"):
            entries = [event for event in result[key]["changes"] if ids[event["case_id"]]["gap_kind"]==group]
            breakdown[group] = {kind:sum(e["kind"]==kind for e in entries) for kind in ("gain","loss","other")}
        result[key]["by_gap"] = breakdown
    return result


def checks(metrics,key):
    return {k:metrics[key]["all"][k]["strict"] >= metrics["base"]["all"][k]["strict"]
            for k in ("axis","labels","probes")}


def run(root,replay):
    plan,adapters = preflight()
    cases,probes = (read_cases(DATA/f) for f in ("manifest.jsonl","probes.jsonl"))
    metrics,tables,sources = {},{},{}
    for key in ("base",plan["candidate"],plan["control"]):
        m,tab,source,signature = measure(root/"transfer",key,adapters.get(key),cases,probes,plan["combined"])
        if key=="base":
            reference = signature
        check(signature==reference,"grid or token length mismatch")
        metrics[key],tables[key],sources[key] = m,tab,source
        print(key,[m["all"][x]["strict"] for x in ("axis","labels","difference","probes")],
              "joint",m["all"]["difference"]["joint"])
    comparisons = {a+"_to_"+b:delta(tables[a],tables[b],cases,probes)
                   for a,b in (("base","full"),("base","rehearsed"),("full","rehearsed"))}
    gates = checks(metrics,plan["candidate"])
    report = dict(scope="Development replication only. Do not use as release evidence.",
                  plan=PIN,manifest=plan["combined"],candidate=plan["candidate"],adapters=adapters,dev_pass=True,
                  evidence=sources,metrics=metrics,changes=comparisons,transfer_checks=gates,
                  may_check_regression=all(gates.values()))
    paired = [dict(case_id=k,expected=r["expected"],unit=r["unit"],value_labels=r["value_labels"],
                   lower_tick=r["lower_tick"],gap_kind=r["gap_kind"],outputs={arm:t[k] for arm,t in tables.items()})
              for k,r in (cases|probes).items()]
    archive(root/"scores",{"transfer.json":encode(report),"transfer.jsonl":lines(paired)},replay)
    print("May check regression",report["may_check_regression"],gates)
    return report


def regression(root,replay):
    screen = run(root,True)
    check(screen["may_check_regression"],"transfer failed")
    adapter = screen["adapters"]["full"]
    repeat = exact_reload(MASK/"dev/full",root/"repeat",adapter)
    checks_by_panel,output = {},{}
    for name,(panel,base) in PANELS.items():
        info,paired,gaps = compare(panel,base,root/"regression"/name,adapter)
        checks_by_panel[name] = regression_ok(info)
        output.update({name+".json":encode(info),name+".jsonl":lines(paired),name+"-gaps.jsonl":lines(gaps)})
    result = dict(scope="Previously seen regression panels only.",plan=PIN,adapter=adapter,repeat=repeat,
                  transfer=sha(root/"scores/transfer.json"),regression=checks_by_panel,
                  may_open_fresh=not repeat["changed"] and all(checks_by_panel.values()))
    output["regression.json"] = encode(result)
    archive(root/"scores",output,replay)
    print("Regression",result["regression"],"may open fresh",result["may_open_fresh"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--regression",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    (regression if args.regression else run)(args.root,args.replay)
