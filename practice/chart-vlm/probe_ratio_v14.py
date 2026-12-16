"""Seen training charts only. The 64 responses here never select or release a model."""
import argparse
from collections import Counter
from pathlib import Path

from build_ratio_v14 import ARMS, DAY, V8, check, encode, lines, load, sha
from score_prompt_v10 import read_run
from score_response_v4 import archive
from train_ratio_v14 import compare, inputs, receipt

MODELS = ("local", *ARMS)
REFERENCE = DAY/"operand-v9/visual/base/run-receipt.json"
LOCAL = V8/"train/local/train-receipt.json"
REF_SHA = "bf4f401d1fbe70e63a142ce034b0ab0dd0d32c62f00d3b7af20e7dae53be4354"


def groups(rows):
    check(len(rows) == 64 and len({r["case_id"] for r in rows}) == 64, "probe coverage")
    for a, b in zip(rows[:32:2], rows[1:32:2], strict=True):
        check(a["case_id"].endswith("-9") and b["case_id"] == a["case_id"][:-2]+"-10" and
              a["image_sha256"] == b["image_sha256"] and a["unit"] == b["unit"] and
              a["task"] == b["task"] == "difference" and (a["expected"], b["expected"]) == (9, 10),
              "probe pair mismatch")
    shared = rows[32:]
    check(Counter(r["task"] for r in shared) == {"difference": 8, "read": 16, "highest": 8},
          "shared tasks")
    return dict(all=rows, nine=rows[:32:2], ten=rows[1:32:2],
                other=[r for r in shared if r["task"] == "difference"],
                read=[r for r in shared if r["task"] == "read"],
                highest=[r for r in shared if r["task"] == "highest"])


def summarize(parts, arm, view):
    values = {k: [row["outputs"][arm][view] for row in rows] for k, rows in parts.items()}
    counts = {k: dict(n=len(group), correct=sum(x["status"] == "correct" for x in group),
                      valid=sum(not x["status"].startswith("invalid_") for x in group),
                      answer=sum(x["answer_correct"] for x in group),
                      unit=sum(x["unit_correct"] for x in group)) for k, group in values.items()}
    pairs = dict(n=16, both=0, only_9=0, only_10=0, neither=0, both_9=0, both_10=0, same_answer=0)
    outcomes = {(True, True): "both", (True, False): "only_9",
                (False, True): "only_10", (False, False): "neither"}
    for x, y in zip(values["nine"], values["ten"], strict=True):
        # Correctness requires the right unit. Repetition measures numeric answers alone.
        a, b = x["status"] == "correct", y["status"] == "correct"
        pairs[outcomes[a, b]] += 1
        if x["observed"] is not None and x["observed"] == y["observed"]:
            pairs["same_answer"] += 1
            if x["observed"] in (9, 10):
                pairs["both_" + str(x["observed"])] += 1
    return dict(pairs=pairs, **counts)


def score(root, replay=False):
    data = root/"data"
    parent, arms, info = inputs(root, not replay)
    records = {arm: receipt(root, arm, replay) for arm in ARMS}
    compare(records, arms)
    adapters = {a: r["artifact_sha256"] for a, r in dict(local=parent, **records).items()}
    check(len({a["adapter_model.safetensors"] for a in adapters.values()}) == 3, "duplicate weights")
    training = {"local": sha(LOCAL), **{a: sha(root/"train"/a/"train-receipt.json") for a in ARMS}}
    cases = {c["case_id"]: c for c in arms["probe"]}
    check(sha(REFERENCE) == REF_SHA, "frozen reference drift")
    ref = load(REFERENCE)
    check(all(parent[k] == ref[k] for k in ("model_id", "revision", "weight_sha256")), "base drift")
    runs, scores, layouts = {}, {}, {}
    # All 48 training images use 752 x 480 pixels and the same [1, 30, 48] grid as v10.
    for arm in MODELS:
        scores[arm], layouts[arm], runs[arm] = read_run(
            root/"probe"/arm, cases, ref, adapters[arm], data/"probe.jsonl")
        check(layouts[arm] == layouts["local"], "probe token counts differ: " + arm)
    rows = []
    for key, case in cases.items():
        row = {k: case[k] for k in ("case_id", "image_sha256", "task", "expected", "unit")}
        row["outputs"] = {a: scores[a][key] for a in MODELS}
        rows.append(row)
    parts = groups(rows)
    report = dict(scope="Seen training charts. Diagnostic only.", manifest=info["manifests"]["probe"],
                  training=training, runs=runs, arms={
                      a: {v: summarize(parts, a, v) for v in ("raw", "formatted")} for a in MODELS})
    archive(root/"scores", {"probe.json": encode(report), "probe.jsonl": lines(rows)}, replay)
    for arm, result in report["arms"].items():
        print(arm, "raw", result["raw"]["pairs"], "formatted", result["formatted"]["pairs"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
