"""Recheck matched controls and show answer changes on completed, scored panels only."""
from pathlib import Path
from collections import Counter
import json

from compare_sprint_v54 import common_outputs, compare
from audit_operands_v59 import diagnose

DAY = Path(__file__).resolve().parent / "results/2026-12-21"
CONTROL = DAY/"fractions-v60"
CANDIDATE = DAY/"endpoints-v61"


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    return [json.loads(line) for line in file.read_bytes().splitlines()]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fixed_updates(root):
    ref = read(CONTROL/"train/s032/train-receipt.json")
    run = read(root/"train/s032/train-receipt.json")
    for key in ("seed","model_id","revision","weight_sha256","steps","parent","parameter_sha256_before"):
        check(run[key] == ref[key], "control mismatch "+key)
    for pair, current in zip(ref["step_logs"],run["step_logs"],strict=True):
        for key in ("tokens","ids"):
            check(pair[key] == current[key][:4], "changed prefix "+key)
    check(ref["step_logs"][0]["ce"] == run["step_logs"][0]["ce"][:4],"initial losses differ")
    if root.name == CANDIDATE.name:
        check(ref["optimizer"] == run["optimizer"], "optimizer mismatch")
    else:
        twin = read(CANDIDATE/"train/s032/train-receipt.json")
        check((CANDIDATE/"data/manifest.jsonl").read_bytes() == (root/"data/manifest.jsonl").read_bytes(),
              "different training manifest")
        check(run["factors_before"]["language"] == run["factors_after"]["language"] and
              run["factors_before"]["vision"] != run["factors_after"]["vision"],"freeze failed")
        for old,new in zip(twin["step_logs"],run["step_logs"],strict=True):
            check(old["ids"] == new["ids"] and old["tokens"] == new["tokens"],"batch mismatch")
    return run["steps"]


def changes(left, right, step):
    raw = common_outputs(left/"dev"/step,right/"dev"/step)
    a,b = (rows(d/"scores/checkpoints.jsonl") for d in (left,right))
    changed = []
    for first,second in zip(a,b,strict=True):
        for field in ("case_id","expected","unit","task","probe","value_labels"):
            check(first[field] == second[field], "different dev panel")
        if first["case_id"] in raw["changed"]:
            x,y = (r["outputs"][step] for r in (first,second))
            changed.append(dict(case=first["case_id"],expected=first["expected"],
                                before=[x["answer"],x["unit"],x["strict"]],
                                after=[y["answer"],y["unit"],y["strict"]]))
    check({r["case"] for r in changed} == set(raw["changed"]), "missing raw change")
    return dict(identical=raw["same"],differences=changed)


def unseen(root):
    scores = read(root/"scores/transfer.json")
    panel = rows(root/"scores/transfer.jsonl")
    arm = root.name.split("-")[0]
    profile = compare(root)
    plain = [q for q in panel if q["task"] == "difference" and not q["value_labels"]]
    half = [q for q in plain if q["expected"]*2 == q["tick_step"]]
    report = {}
    for model in ("base",arm):
        def correct(row):
            return row["outputs"][model]["formatted"]["status"] == "correct"
        counts,_ = diagnose(panel,model)
        check(counts["direct"] == scores["metrics"]["labels"]["formatted"]["correct"][model],
              "marked totals mismatch")
        report[model] = dict(read=profile["reads"][model],labelled=counts,
                             exact_half=[sum(map(correct,half)),len(half)],
                             plain=[sum(map(correct,plain)),len(plain)])
    return report


def report(root):
    comp = CONTROL if root.name == CANDIDATE.name else CANDIDATE
    result = dict(steps=fixed_updates(root),versus=comp.name,
                  matched={k:changes(comp,root,k) for k in ("s008","s032")})
    verdict = read(root/"scores/dev.json")
    if verdict["may_check_transfer"]:
        selected = root/"dev"/verdict["checkpoint"]
        result["same_as_v48"] = common_outputs(DAY/"contrast-v48/dev/contrast",selected)["same"]
        result["same_as_v57"] = common_outputs(DAY/"replay-v57/dev/replay",selected)["same"]
        if (root/"scores/transfer.json").exists():
            result["new_panel"] = unseen(root)
    return result


if __name__ == "__main__":
    for trial in (CANDIDATE,DAY/"optics-v62"):
        if (trial/"scores/dev.json").exists():
            print(trial.name)
            print(json.dumps(report(trial),ensure_ascii=False,indent=2))
