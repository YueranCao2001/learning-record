"""Replay fixed development gates, separately checking the reload and regression panel."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from build_short_contrast import P, V3, check, gap_for, lines, read, sha
from compare_release import load_json
from score_dev import read_cases
from score_difference_v2 import score_run, verify_inputs
from select_difference_v3 import check_training, rank_candidates
from select_gap_study import ARCHIVE, contrast, describe, gap_groups
from select_lr_study import paired_rows, prediction_signature
from train_short_contrast import HEAD, PLAN, STOP, fixed

PIN = "9622f09d2bb3b72be24a9d4b3615dd9bef58272696c62cd717e1ddad8880f127"


def training(root, name, replay):
    plan, manifest, spec = fixed(root/"data", name)
    cases = read_cases(manifest)
    config = dict(steps=plan["steps"], seed=plan["seed"], lr=spec["lr"],
                  manifest_sha256={name: sha(manifest)})
    run = check_training(root, name, config, list(cases), {"arms": {}}, replay)
    reference = load_json(V3 / "train/original/train-receipt.json")
    for field in ("parameter_sha256_before", "model_id", "revision", "weight_sha256", "trainable_parameters",
                  "lora", "execution"):
        check(run[field] == reference[field], "different initialization or model: " + field)
    check(run["parameter_sha256_before"] == plan["initial"] and run["plan_sha256"] == PIN and
          run["wrapper_sha256"] == sha(P/"train_short_contrast.py") and run["arm"] == name and
          run["context"] == HEAD and run["suffix"] == STOP, "training mismatch")
    for step, tokens in zip(run["step_logs"], run["token_labels"], strict=True):
        c = cases[step["case_id"]]
        check(c["split"] == "train" and c["task"] in ("read", "difference"), "non-training row")
        if c["case_id"].startswith("short-"):
            i = int(c["case_id"][-2:])
            check(c["expected"] == c["operands"][0] - c["operands"][1] ==
                  gap_for(spec["pool"], c["tick_step"], i), "gap drift")
        expected = [15+int(d) for d in str(c["expected"])] + [345]
        check(tokens == expected and len(tokens) == step["supervised_tokens"], "label drift")
    return dict(adapter=run["artifact_sha256"], train_sha256=sha(root/"train"/name/"train-receipt.json"),
                tokens=run["supervised_tokens"], seconds=run["load_and_train_seconds"],
                peak_allocated=run["cuda_peak_allocated_bytes"])


def paired_panel(folders, adapters, digest, fresh=False):
    data = ARCHIVE/"data/fresh" if fresh else V3/"data/dev"
    manifest, extra = data/"manifest.jsonl", data/"probes.jsonl"
    cases, probes = read_cases(manifest), read_cases(extra)
    groups = gap_groups(cases, probes, fresh)
    signature = prediction_signature(folders["base"])
    scores, metrics, runs = {}, {}, {}
    for name, folder in folders.items():
        if name != "base":
            args = SimpleNamespace(manifest=manifest, protocol=P/"release-protocol-v1.json",
                                   base=folders["base"], candidate=folder)
            verified = verify_inputs(args, extra, len(cases) + len(probes))
            check(verified["combined_manifest_sha256"] == digest and
                  verified["adapter_sha256"] == adapters[name], "adapter or inputs mismatch")
        check(prediction_signature(folder) == signature, "input signature changed")
        scores[name], metrics[name] = score_run(folder, cases, probes, groups)
        runs[name] = describe(scores[name], metrics[name], cases, groups, fresh)
        runs[name]["run_sha256"] = sha(folder/"run-receipt.json")
    comparisons = {n: contrast(scores["base"], scores[n], cases, probes, groups) for n in adapters}
    paired = lines(paired_rows(cases, probes, scores))
    return metrics, dict(runs=runs, changes=comparisons, paired_sha256=hashlib.sha256(paired).hexdigest()), paired


def exact_reload(original, repeat, artifact):
    a, b = [load_json(f / "run-receipt.json") for f in (original, repeat)]
    for field in ("model_id", "revision", "weight_sha256", "manifest_sha256", "runner_sha256", "model_config",
                  "generation", "software", "adapter_sha256", "cases"):
        check(a[field] == b[field], "reload configuration: " + field)
    check(a["adapter_sha256"] == artifact, "reload artifact")
    left, right = [read(f/"predictions.jsonl") for f in (original, repeat)]
    check(len(left) == len(right) == a["cases"] == 48, "reload coverage")
    check([r["case_id"] for r in left] == [r["case_id"] for r in right], "reload order")
    drift = [x["case_id"] for x, y in zip(left, right, strict=True) if
             any(x[k] != y[k] for k in ("output", "input_tokens", "generated_tokens", "image_grid_thw"))]
    return dict(count=len(left), changed=drift, sha256=sha(repeat/"predictions.jsonl"),
                run_sha256=sha(repeat/"run-receipt.json"))


def select(root, replay=False):
    check(sha(PLAN) == PIN, "protocol drift")
    plan = load_json(PLAN)
    order = list(plan["arms"])
    trained = {name: training(root, name, replay) for name in order}
    adapters = {n: r["adapter"] for n, r in trained.items()}
    check(len(set(r["adapter_model.safetensors"] for r in adapters.values())) == len(order), "duplicate weight")
    folders = {"base": V3/"dev/base", **{n: root/"dev"/n for n in order}}
    metrics, report, paired = paired_panel(folders, adapters, plan["dev"])
    result = rank_candidates(metrics, order, load_json(P/"difference-protocol-v2.json"))
    target = result["selected"] or result["dev_ranking"][0]
    return dict(**result, rerun_target=target, protocol=PIN, training=trained, panel=report), paired


def score(root, replay):
    selection, dev = select(root, replay)
    target = selection["rerun_target"]
    adapter = selection["training"][target]["adapter"]
    reload_info = exact_reload(root/"dev"/target, root/"repeat", adapter)
    _, other, fresh = paired_panel({"base": ARCHIVE/"fresh/base", target: root/"fresh"}, {target: adapter},
                                   load_json(PLAN)["diagnostic"], fresh=True)
    diagnostics = dict(target=target, repeat=reload_info, regression=other, used_for_selection=False)
    files = {"dev.jsonl": dev, "fresh.jsonl": fresh}
    for name, obj in (("selection", selection), ("diagnostics", diagnostics)):
        files[name + ".json"] = (json.dumps(obj, indent=2, ensure_ascii=False)+"\n").encode()
    dest = root/"scores"
    if not replay:
        dest.mkdir(exist_ok=False)
    for name, data in files.items():
        if replay:
            check((dest/name).read_bytes() == data, "replay drift: " + name)
        else:
            (dest/name).write_bytes(data)
    return selection


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true")
    modes.add_argument("--target", action="store_true", help="Return the predeclared reload target before scoring")
    args = cli.parse_args()
    if args.target:
        print(select(args.root)[0]["rerun_target"])
    else:
        summary = score(args.root, args.replay)
        for arm, checks in summary["checks"].items():
            print(arm, sum(x["passed"] for x in checks["changes"].values()), "/7", checks["rank"])
        print("Selected:", summary["selected"])
