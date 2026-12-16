"""Check exact parent and training order, then apply the same development and regression policy."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import hashlib

from build_offset import encode
from build_short_contrast import check, sha, lines
from score_response_v4 import archive, inputs, check_training, screen, load, PLAN, DAY, V3, P, score
from score_short_contrast import exact_reload
from score_difference_v2 import group_cases, read_cases, score_run, verify_inputs, original_gates
from score_independent import additional, by_gap
from train_follow_v4 import samples, REPAIRS, PARENT, SEED

FOLLOW = P/"follow-plan-v4.json"
PIN = "40edbf44a5864909fb7f5dedfdc3d1cf980bd82b685d977a0af5d52666917965"


def verify_training(root, replay):
    plan = load(FOLLOW)
    check(sha(FOLLOW) == PIN and sha(PLAN) == plan["plan"] and
          sha(P/"train_follow_v4.py") == plan["trainer"] and sha(P/"score_response_v4.py") == plan["scorer"],
          "follow-up plan changed")
    check(PARENT == plan["parent"] and plan["order"] == {k: list(v) for k, v in REPAIRS.items()}, "schedule")
    before = root/"train"/PARENT/"train-receipt.json"
    check(sha(before) == plan["parent_receipt"], "parent receipt")
    parent = load(before)
    receipts = {}
    for name, (steps, lr) in REPAIRS.items():
        data = samples(name)
        digest = hashlib.sha256(lines(data)).hexdigest()
        check(digest == plan["data"]["names" if name == "names" else "joint"], "manifest")
        params = dict(steps=steps, lr=lr, seed=SEED, manifest_sha256={name: digest})
        run = check_training(root/"follow", name, params, [r["case_id"] for r in data], {"arms": {}}, replay)
        check(run["parent"] == parent["artifact_sha256"] and
              run["parameter_sha256_before"] == parent["parameter_sha256_after"], "resume mismatch")
        check(run["wrapper_sha256"] == plan["trainer"] and run["variant"] == name and
              run["optimizer_restarted"] and run["response_format"] == "multiline", "wrapper")
        check(all(run[k] == parent[k] for k in ("lora", "model_id", "revision", "weight_sha256", "execution",
                                                "trainable_parameters")), "training configuration")
        receipts[name] = dict(adapter=run["artifact_sha256"], digest=sha(root/"follow/train"/name/"train-receipt.json"),
                              supervised_tokens=run["supervised_tokens"], seconds=run["load_and_train_seconds"])
    return receipts


def choose(root, replay):
    first = score(root, True)
    check(first["selected"] is None, "unexpected first-stage selection")
    plan, _ = inputs()
    records = verify_training(root, replay)
    folders = {"base": V3/"dev/base", **{n: root/"follow/dev"/n for n in records}}
    result, paired = screen(folders, {n: r["adapter"] for n, r in records.items()}, plan)
    result.update(training=records, plan=PIN)
    result["diagnostic"] = result["selected"] or max(records, key=lambda n: result["protection"][n]["raw"])
    archive(root/"follow/scores", {"selection.json": encode(result), "dev.jsonl": paired}, replay)
    for n, row in result["original"]["checks"].items():
        print(n, sum(v["passed"] for v in row["changes"].values()), "/7", row["rank"],
              "schema", result["protection"][n]["schema"])
    print("Selected", result["selected"], "diagnostic", result["diagnostic"])
    return result


def compare(data, base, candidate, adapter):
    main, extra = data/"manifest.jsonl", data/"probes.jsonl"
    cases, probes = read_cases(main), read_cases(extra)
    _, groups = group_cases(cases, probes)
    args = SimpleNamespace(manifest=main, protocol=P/"release-protocol-v1.json", base=base, candidate=candidate)
    verified = verify_inputs(args, extra, 80)
    check(verified["adapter_sha256"] == adapter, "regression adapter mismatch")
    scores, metrics = {}, {}
    for name, path in (("base", base), ("candidate", candidate)):
        scores[name], metrics[name] = score_run(path, cases, probes, groups)
    gates = original_gates(load(args.protocol), groups, scores["base"], scores["candidate"],
                           metrics["candidate"]["raw_pairs"])
    changes = additional(metrics)
    rows = [dict(case_id=k, expected=c["expected"], expected_unit=c["unit"],
                 base=scores["base"][k], candidate=scores["candidate"][k]) for k, c in (cases | probes).items()]
    return dict(verified=verified, metrics=metrics, original=gates, additional=changes), rows, by_gap(cases, scores)


def regression_ok(report):
    formal = report["metrics"]
    return report["original"]["strict_schema"]["observed"] >= 46 and all(
        formal["candidate"]["formatted"][k]["strict_correct"] >= formal["base"]["formatted"][k]["strict_correct"]
        for k in ("axis_only_difference", "highest", "all"))


def diagnose(root, replay):
    result = choose(root, True)
    key = result["diagnostic"]
    adapter = result["training"][key]["adapter"]
    folder = root/"follow"
    repeat = exact_reload(folder/"dev"/key, folder/"repeat", adapter)
    info, paired, gaps = compare(V3/"data/holdout", DAY/"independent/base", folder/"regression", adapter)
    ready = not repeat["changed"] and result["selected"] == key and regression_ok(info)
    info.update(selected=result["selected"], diagnostic=key, dev_reload=repeat, may_open_fresh=ready,
                scope="Already seen v3 holdout. Diagnostic only. Never count this as release evidence.")
    archive(folder/"scores", {"regression.json": encode(info), "regression.jsonl": lines(paired),
                              "gaps.jsonl": lines(gaps)}, replay)
    print("May open fresh:", ready)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    (diagnose if args.regression else choose)(args.root, args.replay)
