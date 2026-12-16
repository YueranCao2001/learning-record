"""Check digit spans, replay every development arm and enforce the v3 veto."""
import argparse
import hashlib
from pathlib import Path

from build_offset import encode
from build_short_contrast import check, sha, lines
from compose_response_v4 import evaluate
from score_response_v4 import archive, screen, inputs, load, V3, DAY, check_training
from score_follow_v4 import compare, regression_ok, diagnose
from score_short_contrast import exact_reload
from train_anchor_v4 import check_inputs, CONFIG, pool, RATES, SEED

PIN = "02422a73c603ff7f8e5bd8d6730d78a95933fb57c574a09b10f4782a9d8cb07c"


def audit(root, replay):
    plan = check_inputs(root)
    rows = pool()
    check(sha(CONFIG) == PIN and hashlib.sha256(lines(rows)).hexdigest() == plan["manifest"], "plan")
    parent = load(root/"follow/train/names/train-receipt.json")
    complete = {r["case_id"]: r["supervised_tokens"] for r in load(root/"train/pretty/train-receipt.json")["step_logs"]}
    counts = {x["case_id"]: len(str(x["expected"])) + 1 if "scene" in x else complete[x["case_id"]] for x in rows}
    records = {}
    for name, rate in RATES.items():
        spec = dict(steps=200, seed=SEED, lr=rate, manifest_sha256={name: plan["manifest"]})
        r = check_training(root/"anchor", name, spec, list(counts), {"arms": {}}, replay)
        check(r["parameter_sha256_before"] == parent["parameter_sha256_after"] and r["arm"] == name and
              r["parent"] == parent["artifact_sha256"] and r["plan"] == PIN and r["optimizer_restarted"],
              "parent mismatch")
        check(all(r[k] == parent[k] for k in ("lora", "model_id", "revision", "weight_sha256", "execution",
                                               "trainable_parameters")), "training drift")
        check(all(step["supervised_tokens"] == counts[step["case_id"]] for step in r["step_logs"]), "loss span")
        records[name] = dict(adapter=r["artifact_sha256"], seconds=r["load_and_train_seconds"],
                             train_sha256=sha(root/"anchor/train"/name/"train-receipt.json"),
                             supervised_tokens=r["supervised_tokens"])
    return records


def select(root, replay):
    check(evaluate(root, True)["selected"] is None, "composition decision")
    check(not diagnose(root, True)["may_open_fresh"], "unexpected earlier selection")
    records = audit(root, replay)
    folders = {"base": V3/"dev/base", **{n: root/"anchor/dev"/n for n in records}}
    result, paired = screen(folders, {n: r["adapter"] for n, r in records.items()}, inputs()[0])
    result.update(plan=PIN, training=records)
    archive(root/"anchor/scores", {"selection.json": encode(result), "dev.jsonl": paired}, replay)
    for name, row in result["original"]["checks"].items():
        print(name, sum(v["passed"] for v in row["changes"].values()), "/7", row["rank"],
              "schema", result["protection"][name]["schema"])
    print("Anchor selection", result["selected"])
    return result


def regression(root, replay):
    result = select(root, True)
    key = result["selected"]
    check(key is not None, "ineligible")
    folder = root/"anchor"
    adapter = result["training"][key]["adapter"]
    repeat = exact_reload(folder/"dev"/key, folder/"repeat", adapter)
    info, paired, gaps = compare(V3/"data/holdout", DAY/"independent/base", folder/"regression", adapter)
    info.update(selected=key, dev_reload=repeat, may_open_fresh=not repeat["changed"] and regression_ok(info),
                scope="Previously observed v3 holdout, regression only")
    archive(folder/"scores", {"regression.json": encode(info), "regression.jsonl": lines(paired),
                              "gaps.jsonl": lines(gaps)}, replay)
    print("May open fresh:", info["may_open_fresh"])
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    (regression if args.regression else select)(args.root, args.replay)
