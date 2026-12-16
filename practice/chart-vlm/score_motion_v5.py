"""Verify development and intervention scores, then use a single frozen adapter for regression."""
import argparse
import hashlib
from collections import Counter
from pathlib import Path

from build_balanced_v4 import isolation
from build_motion_v5 import PREV
from build_offset import encode
from build_short_contrast import P, V3, check, lines, read, sha
from check_neighbour_v4 import verify
from format_chart_output import format_chart_output
from review_chart_gaps import parse
from score_difference_v2 import group_cases, read_cases
from score_short_contrast import exact_reload
from score_response_v4 import DAY, FRESH, archive, check_training, load, screen
from score_follow_v4 import compare, regression_ok
from train_motion_v5 import PLAN, PARENT, verify_data

PIN = "c9e2f94b395e19c584441ca6015d7705fc9df383677f01dfae4fff6f101c9478"
PANEL = DAY/"fresh-v5"
PAST = {"v3": (V3/"data/holdout", DAY/"independent/base"),
        "v4": (FRESH/"data/holdout", PREV/"independent/base")}


def check_inputs(root):
    check(sha(PLAN)==PIN, "protocol changed")
    plan, training = verify_data(root/"data")
    check(sha(PANEL/"input-freeze.json")==plan["fresh"], "fresh metadata")
    fr = load(PANEL/"input-freeze.json")
    history = fr["isolation"]
    for path, hashes in ((P,fr["sources_sha256"]), (P,history["manifests_sha256"]),
                         (P/"results/2026-12-15",history["derived_receipts_sha256"])):
        for f,digest in hashes.items():
            check(sha(path/f)==digest, "altered source: "+f)
    parts = [PANEL/"data/holdout"/f for f in ("manifest.jsonl","probes.jsonl")]
    cases, probes = map(read_cases,parts)
    group_cases(cases,probes)
    check(len(cases)==48 and len(probes)==32, "fresh count")
    files = fr["files_sha256"]
    check(all(files[k.name]==sha(k) for k in parts) and
          hashlib.sha256(b"".join(f.read_bytes() for f in parts)).hexdigest()==files["combined.jsonl"], "panels")
    check(all(files[r["image_path"]]==r["image_sha256"] for r in (cases|probes).values()), "image drift")
    isolation(training, list((cases|probes).values()))
    return plan, training


def report_blocks(blocks, outputs):
    summary = Counter()
    details = {}
    for name,group in blocks.items():
        answers = {}
        correct = {}
        for k,r in group.items():
            try:
                obs = parse(format_chart_output(outputs[r["case_id"]]["output"]))
            except (ValueError, RecursionError):
                obs = {"answer":None, "unit":None}
            answers[k] = obs["answer"]
            correct[k] = answers[k]==r["expected"] and obs["unit"]==r["unit"]
        tick = group[0,0]["tick"]
        def delta(left, right):
            a,b = answers[left],answers[right]
            return None if a is None or b is None else b-a
        target = [delta((0,i),(1,i)) for i in range(2)]
        neighbour = [delta((i,0),(i,1)) for i in range(2)]
        summary.update(dict(questions=4, correct=sum(correct.values()), target_pairs=2,
            target_change=target.count(tick), target_both=sum(correct[0,i] and correct[1,i] for i in range(2)),
            neighbour_pairs=2, neighbour_stable=neighbour.count(0),
            neighbour_both=sum(correct[i,0] and correct[i,1] for i in range(2)),
            neighbour_stable_wrong=sum(neighbour[i]==0 and not (correct[i,0] or correct[i,1]) for i in range(2))))
        details[name] = dict(target=target, neighbour=neighbour,
                             answers={group[k]["case_id"]:answers[k] for k in answers})
    return dict(summary=summary, blocks=details)


def diagnose(folder, expected):
    manifest = PREV/"neighbour/manifest.jsonl"
    receipt = load(folder/"run-receipt.json")
    original = load(PREV/"neighbour/model/run-receipt.json")
    check(all(receipt[k]==original[k] for k in ("weight_sha256","model_id","revision","runner_sha256","software",
                                                 "generation","model_config","cases")), "inference settings")
    check(receipt.get("adapter_sha256")==expected and receipt["manifest_sha256"]==sha(manifest), "inputs")
    outputs = read_cases(folder/"predictions.jsonl")
    old = read_cases(PREV/"neighbour/model/predictions.jsonl")
    check(list(outputs)==list(old)==list(read_cases(manifest)) and len(old)==48, "diagnostic order")
    check(all(outputs[k][f]==old[k][f] for k in old for f in ("input_tokens","image_grid_thw")), "grid")
    result = report_blocks(verify(read(manifest)),outputs)
    return dict(**result, adapter=expected, predictions=sha(folder/"predictions.jsonl"),
                receipt=sha(folder/"run-receipt.json"))


def trace(root):
    stages = {"base": (root/"control/base", None),
              "names": (root/"control/names", PREV/"follow/train/names"),
              "anchor": (root/"control/anchor", PREV/"anchor/train/original"),
              "read": (PREV/"neighbour/model", PREV/"reads/train/read")}
    return {k:diagnose(folder, load(train/"train-receipt.json")["artifact_sha256"] if train else None)
            for k,(folder,train) in stages.items()}


def verify_run(root, name, plan, rows, replay):
    config = dict(steps=plan["steps"], seed=plan["seed"], lr=plan["lr"][name],
                  manifest_sha256={name:plan["manifest"]})
    run = check_training(root,name,config,[r["case_id"] for r in rows],{"arms":{}},replay)
    parent = load(PARENT)
    check(run["parameter_sha256_before"]==parent["parameter_sha256_after"] and run["plan"]==PIN and
          run["parent"]==parent["artifact_sha256"] and run["arm"]==name and run["optimizer_restarted"] and
          run["response"]=="multiline", "resume")
    check(all(run[k]==parent[k] for k in ("model_id","revision","weight_sha256","execution",
                                           "trainable_parameters","lora")), "changed model")
    return dict(digest=sha(root/"train"/name/"train-receipt.json"), adapter=run["artifact_sha256"],
                seconds=run["load_and_train_seconds"], tokens=run["supervised_tokens"])


def pick(result, diagnostics):
    for name in result["original"]["dev_ranking"]:
        stats = diagnostics[name]["summary"]
        guard = result["protection"][name]
        if (result["original"]["checks"][name]["eligible"] and guard["schema"]>=23 and
                guard["highest"]>=result["protection"]["base"]["highest"] and
                stats["target_both"]>4 and stats["correct"]>23):
            return name
    return None


def select(root,replay):
    plan,rows = check_inputs(root)
    history = trace(root)
    records = {n:verify_run(root,n,plan,rows,replay) for n in plan["lr"]}
    folders = {"base": V3/"dev/base", **{n: root/"dev"/n for n in records}}
    adapters = {n:r["adapter"] for n,r in records.items()}
    diagnostics = {n:diagnose(root/"diagnostic"/n,a) for n,a in adapters.items()}
    result, paired = screen(folders,adapters,plan)
    chosen = pick(result,diagnostics)
    result.update(plan=PIN, training=records, motion_selection=chosen)
    archive(root/"scores", {"selection.json":encode(result), "dev.jsonl":paired,
                            "motion.json":encode({**history,**diagnostics})}, replay)
    for name,row in result["original"]["checks"].items():
        print(name, sum(v["passed"] for v in row["changes"].values()), "/7", row["rank"],
              diagnostics[name]["summary"]["target_both"], diagnostics[name]["summary"]["correct"])
    print("Selected",chosen)
    return result


def regression(root,replay):
    result = select(root,True)
    chosen = result["motion_selection"]
    check(chosen is not None, "ineligible")
    adapter = result["training"][chosen]["adapter"]
    repeat = exact_reload(root/"dev"/chosen,root/"repeat",adapter)
    outputs = {}
    passes = {}
    for k,(panel,base) in PAST.items():
        info, paired, gaps = compare(panel,base,root/"regression"/k,adapter)
        passes[k]=regression_ok(info)
        outputs.update({k+".json":encode(info), k+".jsonl":lines(paired), k+"-gaps.jsonl":lines(gaps)})
    result = dict(plan=PIN, chosen=chosen, adapter=adapter, repeat=repeat, regression=passes,
                  selection=sha(root/"scores/selection.json"),fresh=load(PLAN)["fresh"],
                  may_open_fresh=not repeat["changed"] and all(passes.values()))
    outputs["freeze.json"]=encode(result)
    archive(root/"scores",outputs,replay)
    print("Safeguards",passes,"can run",result["may_open_fresh"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--regression",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    (regression if args.regression else select)(args.root,args.replay)
