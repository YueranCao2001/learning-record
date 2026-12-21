"""Post-selection comparisons on completed chart runs. Does not change release decisions."""
import json
from collections import Counter
from pathlib import Path
from compare_sprint_v54 import common_outputs
from trace_optics_v62 import four_audit, paired_answers

DAY = Path(__file__).resolve().parent / "results/2026-12-21"
TRIAL = DAY/"range-v63"
REFERENCE = DAY/"contrast-v48"
CONTROL = DAY/"optics-v62"


def rows(file):
    return [json.loads(line) for line in file.read_bytes().splitlines()]


def inventory(trial, steps=None):
    items = rows(trial/"data/manifest.jsonl")
    if steps is not None:
        receipt = json.loads((trial/"train"/steps/"train-receipt.json").read_bytes())
        items = items[:receipt["training_cases"]]
        ids = [k for step in receipt["step_logs"] for k in step["ids"]]
        if ids != [r["case_id"] for r in items]:
            raise ValueError("the checkpoint did not consume the expected prefix")
    result = Counter()
    for row in items:
        if row["task"] != "difference" or row["value_labels"]:
            continue
        gap,tick = row["expected"],row["tick_step"]
        if gap <= 0 or tick <= 0 or row["split"] != "train":
            raise ValueError("unexpected training row")
        result["below" if gap < tick else "whole" if gap % tick == 0 else "long_fraction"] += 1
    return dict(result)


def summarize():
    trials = [DAY/"pairs-v49", CONTROL, TRIAL]
    result = dict(training={p.name: inventory(p) for p in trials})
    answers = rows(TRIAL/"scores/checkpoints.jsonl")
    reference = rows(REFERENCE/"scores/dev.jsonl")
    for step in ("s008","s032"):
        audit = common_outputs(REFERENCE/"dev/contrast",TRIAL/"dev"/step)
        changed = []
        for a,b in zip(reference,answers,strict=True):
            if a["case_id"] != b["case_id"] or a["expected"]!=b["expected"]:
                raise ValueError("misaligned comparisons")
            if a["case_id"] in audit["changed"]:
                changed.append([a["case_id"],a["expected"],a["outputs"]["contrast"]["answer"],
                                b["outputs"][step]["answer"]])
        result[step] = dict(consumed=inventory(TRIAL,step),same=audit["same"],changes=changed)
    if (TRIAL/"scores/transfer.json").exists():
        result["four"] = four_audit(TRIAL)
    for panel in ("v3","v4","v5"):
        if (TRIAL/"scores"/(panel+".jsonl")).exists():
            result[panel] = paired_answers(TRIAL,REFERENCE,panel)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(),ensure_ascii=False,indent=2))
