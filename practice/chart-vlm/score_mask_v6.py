"""Reconstruct training controls, checkpoint attribution and original dev checks."""
import argparse
from pathlib import Path
from statistics import median

from audit_motion_v5 import transitions
from build_offset import encode
from build_short_contrast import check, lines, read, sha
from score_motion_v5 import PANEL, compare
from score_response_v4 import DAY, P, V3, archive, check_training, load, screen
from train_mask_v6 import inputs, PREV, PIN

V5 = DAY/"motion-v5"
DEV = dict(names="follow/dev/names", anchor="anchor/dev/original", read="reads/dev/read")


def change(before, after):
    check(list(before) == list(after), "case order")
    result = transitions(before, after)
    result["unchanged"] = len(before) - len(result["changes"])
    return result


def trace(root, controls):
    paths = dict(names=V5/"post/names", anchor=root/"history/anchor", read=V5/"post/read")
    tables, stats = {}, {}
    for key, folder in paths.items():
        report, paired, _ = compare(PANEL/"data/holdout", V5/"independent/base", folder,
                                    controls[key]["artifact_sha256"])
        tables[key] = {r["case_id"]:r["candidate"]["formatted"] for r in paired}
        metrics = report["metrics"]["candidate"]
        stats[key] = dict(strict={k:metrics["formatted"][k]["strict_correct"] for k in
                                  ("all","axis_only_difference","difference","read","highest","probes")},
                          predictions=sha(folder/"predictions.jsonl"), receipt=sha(folder/"run-receipt.json"))
    cases = [dict(case_id=r["case_id"], expected=r["expected"], unit=r["expected_unit"],
                  **{k:tab[r["case_id"]] for k,tab in tables.items()}) for r in paired]
    check(len(cases)==80 and len(tables["anchor"])==80, "all 80 needed")
    results = {}
    for a,b in (("names","anchor"),("anchor","read")):
        parts = {}
        for split, group in (("main", cases[:48]), ("probes", cases[48:])):
            parts[split] = change({r["case_id"]:r[a] for r in group}, {r["case_id"]:r[b] for r in group})
        results[a+"_to_"+b] = parts
    return dict(scope="Seen v5, historical checkpoints only. Not used to rank or select.",
                scores=stats, changes=results), lines(cases)


def gradients(logs):
    values = [row["gradient_norm_before_clip"] for row in logs]
    return dict(steps=len(values), tokens=sum(row["supervised_tokens"] for row in logs),
                median_norm=median(values), above_one=sum(x>1 for x in values))


def match(records, data):
    focus = {r["case_id"] for r in data["full"] if "scene" in r}
    check(len(focus)==128, "short differences")
    stats = {}
    for old,new in (("anchor","full"),("read","rehearsed")):
        a,b = records[old],records[new]
        check(all(a[k]==b[k] for k in ("model_id","revision","weight_sha256","optimizer","execution",
                  "trainable_parameters","lora","trainer_sha256","seed","manifest_sha256","steps")), "training setup")
        for x,y in zip(a["step_logs"], b["step_logs"], strict=True):
            check(x["case_id"]==y["case_id"] and x["step"]==y["step"], "order mismatch")
            if x["case_id"] in focus:
                check(1 < x["supervised_tokens"] < 5 and y["supervised_tokens"]>10, "short mask")
            else:
                check(x["supervised_tokens"]==y["supervised_tokens"], "unmatched supervision")
        for key in (old,new):
            logs = records[key]["step_logs"]
            stats[key] = dict(total=gradients(logs))
            if old=="anchor":
                stats[key].update(short=gradients([r for r in logs if r["case_id"] in focus]),
                                  other=gradients([r for r in logs if r["case_id"] not in focus]))
    return stats


def verify_training(root, replay):
    plan, controls, data = inputs()
    records = dict(controls)
    for key, spec in plan["stages"].items():
        parent = records[spec["parent"]]
        conf = dict(seed=plan["seed"], steps=spec["steps"], lr=spec["lr"], manifest_sha256={key:spec["manifest"]})
        run = check_training(root,key,conf,[r["case_id"] for r in data[key]],{"arms":{}},replay)
        check(run["arm"]==key and run["plan"]==PIN and run["parent"]==parent["artifact_sha256"] and
              run["parameter_sha256_before"]==parent["parameter_sha256_after"] and run["response"]=="multiline"
              and run["optimizer_restarted"] and run["wrapper"]==sha(P/"train_mask_v6.py")
              and run["target"]==sha(P/"train_response_v4.py"), "different training lineage")
        records[key] = run
    return records, match(records, data)


def score(root, replay):
    records, stats = verify_training(root, replay)
    history, examples = trace(root, records)
    paths = {"base": V3/"dev/base", **{k:PREV/v for k,v in DEV.items()},
             "full":root/"dev/full", "rehearsed":root/"dev/rehearsed"}
    adapters = {k:r["artifact_sha256"] for k,r in records.items()}
    result, paired = screen(paths, adapters, load(P/"response-plan-v4.json"))
    # A rank across historical arms is descriptive only. Test the single terminal arm directly.
    outcome, _ = screen({"base":paths["base"],"rehearsed":paths["rehearsed"]},
                        {"rehearsed":adapters["rehearsed"]}, load(P/"response-plan-v4.json"))
    result.pop("selected")
    result.update(terminal_eligible=outcome["selected"]=="rehearsed", plan=PIN, training=stats,
                  training_receipts={k:sha(root/"train"/k/"train-receipt.json") for k in ("full","rehearsed")},
                  scope="Development experiment. Eligibility is not a release decision.")
    archive(root/"scores", {"history.json":encode(history),"history.jsonl":examples,
                           "dev.jsonl":paired, "dev.json":encode(result)}, replay)
    for name, trial in result["original"]["checks"].items():
        print(name,sum(v["passed"] for v in trial["changes"].values()),"/7",trial["rank"],
              "schema",result["protection"][name]["schema"])
    print("Full then read, development eligible:",result["terminal_eligible"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    score(args.root,args.replay)
