"""Recompute the A-side adjacent-digit study from the two free-generation panels."""
import argparse
import math
import re
from hashlib import sha256 as digest
from pathlib import Path
from statistics import mean

from build_offset import PROJECT, check, check_hash, encode, lines, load_json, sha256
from opening_motion import EVENTS, result
from run_live_switch import frozen, read
from run_switch_transfer import inputs, receipt
from score_mirror import SIDES
from score_small_fit import nonnegative
from small_fit_metrics import observe, side_metrics
from train_adjacent import PROBE, REFERENCE, REFERENCE_SHA256, WEIGHT, prepare

REGRESSION = REFERENCE.parents[2] / "live-switch/transfer/A_e4.jsonl"
REG_SHA256 = "80b578c99e84fd914b35db712b50092ebc0c1e5dbb8387cb7a8ce66aec511451"
MODES = ("previous", "adjacent")


def pair_loss(row, partner):
    check(row["other_id"] == partner, "wrong adjacent question")
    current, other = row["scores"]
    delta = other - current
    check(math.isfinite(delta), "invalid logits")
    value = max(0, delta) + math.log1p(math.exp(-abs(delta)))
    check(math.isclose(row["pair_loss"], value, rel_tol=1e-5, abs_tol=1e-9), "wrong pair loss")
    return value


def audit_logs(run, fit, ref, targets):
    check(run["score_order"] == ["current", "other"] and run["pair_weight"] == WEIGHT, "pair policy")
    check([p["case_id"] for p in run["probes"]] == list(PROBE), "probe order")
    for row in run["probes"]:
        k = row["case_id"]
        loss = pair_loss(row, targets[k])
        x, y = row["score_grad"]
        check(x == -y < 0 and math.isclose(y, -math.expm1(-loss), rel_tol=1e-5), "probe derivative")
        for group in ("lora_A", "lora_B"):
            count, norm = row[group]["nonzero"], row[group]["norm"]
            check(0 <= count <= 112 and nonnegative(norm) and (count > 0) == (norm > 0), "probe gradient")
        check(row["lora_B"]["nonzero"] > 0, "missing probe gradient")

    logs = run["step_logs"]
    check(len(logs) == len(ref["step_logs"]) == 128, "step count")
    for row, old in zip(logs, ref["step_logs"], strict=True):
        k = row["case_id"]
        check(all(row[f] == old[f] for f in ("step", "case_id", "supervised_tokens")) and k in fit,
              "order or supervision drift")
        check(nonnegative(row["full_ce"]) and nonnegative(row["gradient_norm_before_clip"]), "invalid step")
        fields = {"other_id", "scores", "pair_loss"}
        check(fields.intersection(row) == (fields if k in targets else set()), "ranking on wrong target")
        penalty = pair_loss(row, targets[k]) if k in targets else 0
        check(math.isclose(row["loss"], row["full_ce"] + WEIGHT * penalty, rel_tol=1e-5), "combined loss")
    stats = []
    for start in range(0, len(logs), len(fit)):
        block = logs[start:start+len(fit)]
        ranked = [r for r in block if "scores" in r]
        stats.append(dict(epoch=len(stats)+1, full_ce=mean(r["full_ce"] for r in block),
                          pair_loss=mean(r["pair_loss"] for r in ranked), ranked=len(ranked),
                          current_higher=sum(r["scores"][0] > r["scores"][1] for r in ranked),
                          clipped=sum(r["gradient_norm_before_clip"] > 1 for r in block)))
    return stats


def training(root, replay):
    meta, fit, pf, ref, targets = prepare()
    path = root / "train/train-receipt.json"
    run = load_json(path)
    for k in ("seed", "manifest_sha256", "model_id", "revision", "weight_sha256", "trainable_parameters",
              "parameter_sha256_before", "optimizer", "torch", "peft"):
        check(run[k] == ref[k], "training drift: " + k)
    check(run["trainer_sha256"] == sha256(PROJECT / "train_adjacent.py") and
          run["reference_sha256"] == REFERENCE_SHA256 and run["reference_protocol_sha256"] == ref["protocol_sha256"]
          and run["after_probe_sha256"] == ref["parameter_sha256_before"], "training provenance")
    stats = audit_logs(run, fit, ref, targets)
    ck = run["checkpoints"]["e4"]
    artifacts = ck["artifact_sha256"]
    previous = ref["checkpoints"]["e4"]
    check(ck["step"] == previous["step"] == 128 and ck["parameter_sha256"] not in
          (run["parameter_sha256_before"], previous["parameter_sha256"]), "checkpoint mismatch")
    check(set(artifacts) == {"adapter_config.json", "adapter_model.safetensors"} and
          all(re.fullmatch("[a-f0-9]{64}", v) for v in artifacts.values()) and
          artifacts["adapter_model.safetensors"] != previous["artifact_sha256"]["adapter_model.safetensors"],
          "invalid adapter")
    if not replay:
        for name, sha in artifacts.items():
            check_hash(root / "train/e4/adapter" / name, sha)
    return dict(receipt_sha256=sha256(path), adapter_sha256=artifacts, steps=ck["step"], epochs=stats,
                probe=run["probes"]), pf, meta["manifest_sha256"]["combined.jsonl"]


def regression_reference():
    cases, refs, _ = inputs()
    ref = refs["A_e4"]
    check_hash(REGRESSION, REG_SHA256)
    check(load_json(REGRESSION.with_suffix(".json")) ==
          dict(receipt("A_e4", cases, ref), rows_sha256=REG_SHA256), "prior regression receipt")
    rows = read(REGRESSION)
    check([r["case_id"] for r in rows] == list(cases) and
          all(r["free"]["ids"] == r["free"]["greedy"] for r in rows), "previous free-path coverage")
    return cases, {r["case_id"]: r["free"]["output"] for r in rows}


def generation(folder, cases, ref, pf, adapter):
    run = load_json(folder / "run-receipt.json")
    for field in ("model_id", "revision", "weight_sha256", "runner_sha256", "model_config", "generation", "software"):
        check(run[field] == ref[field], "changed generation: " + field)
    check(run["adapter_sha256"] == adapter, "wrong inference adapter")
    check(run["cases"] == len(cases) and run["manifest_sha256"] == digest(lines(cases.values())).hexdigest(),
          "wrong inference panel")
    path = folder / "predictions.jsonl"
    rows = read(path)
    check([r["case_id"] for r in rows] == list(cases), "prediction order")
    for row in rows:
        k = row["case_id"]
        check(row["input_tokens"] == pf["input_tokens_by_case"][k] - pf["supervised_tokens_by_case"][k] - 1
              and row["image_grid_thw"] == [1, 32, 48] and nonnegative(row["generation_seconds"])
              and 0 < row["generated_tokens"] <= run["generation"]["max_new_tokens"], "inference metadata")
    return {r["case_id"]: r["output"] for r in rows}, dict(receipt_sha256=sha256(folder / "run-receipt.json"),
           predictions_sha256=sha256(path), manifest_sha256=run["manifest_sha256"])


def paired(cases, values):
    """Hold the distractor fixed and vary the target, once per scene and physical side."""
    rows = []
    for scene in sorted({r["scene_id"] for r in cases.values()}):
        for d, side in enumerate(SIDES):
            stems = [f"{scene}-{t}{d}-" for t in (0, 1)]
            moving = cases[stems[0]+"high"]["target_role"]
            fixed = "low" if moving == "high" else "high"
            mids, fids = [[s+role for s in stems] for role in (moving, fixed)]
            truth, anchor = [[cases[k]["expected"] for k in keys] for keys in (mids, fids)]
            check(abs(truth[0]-truth[1]) == 1 and anchor[0] == anchor[1], "wrong target or fixed value")
            row = dict(scene=scene, side=side, moving_ids=mids, fixed_ids=fids, expected=truth, fixed_truth=anchor)
            for mode in MODES:
                x, y = [[values[mode][k]["value"] for k in keys] for keys in (mids, fids)]
                row[mode] = result(dict(expected=truth, observed=x, fixed_values=y,
                                        moving_both=x == truth, fixed_both=y == anchor,
                                        fixed_changed=None not in y and y[0] != y[1],
                                        invalid=None in x + y, all_four=x == truth and y == anchor))
            rows.append(row)
    check(sorted(k for r in rows for k in r["moving_ids"] + r["fixed_ids"]) == sorted(cases), "pair coverage")
    return rows


def compare(cases, previous, adjacent):
    check(previous.keys() == adjacent.keys() == cases.keys(), "case coverage")
    values = {mode: {k: observe(c, texts[k]) for k, c in cases.items()}
              for mode, texts in zip(MODES, (previous, adjacent), strict=True)}
    pairs = paired(cases, values)
    changes = []
    for k, c in cases.items():
        if previous[k] != adjacent[k]:
            changes.append(dict(case_id=k, side=SIDES[int(c["variant"][1])], expected=c["expected"],
                                unit=c["unit"], previous=values["previous"][k], adjacent=values["adjacent"][k]))
    report = dict(pairs=pairs, changes=changes)
    for side in (*SIDES, "all"):
        subset = [p for p in pairs if side == "all" or p["side"] == side]
        keys = [k for p in subset for k in p["moving_ids"] + p["fixed_ids"]]
        stats = report[side] = dict(n_pairs=len(subset))
        for mode in MODES:
            metrics = side_metrics(keys, cases, values[mode], values["previous"])
            metrics.update({event: sum(p[mode][event] for p in subset) for event in EVENTS})
            stats[mode] = metrics
        stats["changed_values"] = sum(values["previous"][k]["value"] != values["adjacent"][k]["value"]
                                      for k in keys)
        stats["new_fixed_changes"] = [p["fixed_ids"] for p in subset if p["adjacent"]["fixed_changed"]
                                      and not p["previous"]["fixed_invalid"] and not p["previous"]["fixed_changed"]]
        stats["new_invalid"] = [k for k in keys if values["previous"][k]["value"] is not None
                                and values["adjacent"][k]["value"] is None]
    return report


def criteria(side):
    old, new = side["previous"], side["adjacent"]
    return dict(moving_gain=new["moving_both"] > old["moving_both"],
                fixed_preserved=new["fixed_both"] >= old["fixed_both"],
                no_new_fixed_changes=not side["new_fixed_changes"],
                no_new_invalid=not side["new_invalid"] and new["new_raw_invalid"] == 0)


def score(root, replay=False):
    train, pf, manifest = training(root, replay)
    _, cases, refs, free, _ = frozen()
    old = {k: r["output"] for k, r in free["A_e4"].items()}
    ref = refs["A_e4"]
    check(ref["manifest_sha256"] == manifest, "different reference manifest")
    extra, previous = regression_reference()
    main_text, main_run = generation(root / "run/e4", cases, ref, pf, train["adapter_sha256"])
    reg_text, reg_run = generation(root / "regression", extra, ref, pf, train["adapter_sha256"])
    main, regression = compare(cases, old, main_text), compare(extra, previous, reg_text)
    watch = regression["watch"] = []
    for row in regression["pairs"]:
        k = row["fixed_ids"][0]
        if row["scene"] in ("train-point-10", "train-point-14"):
            watch.append(dict(label=extra[k]["read_label"], side=row["side"], expected=row["fixed_truth"],
                              case_ids=row["fixed_ids"], **{m: row[m]["fixed_values"] for m in MODES}))
    check([r["expected"] for r in watch] == [[34, 34]]*2 + [[36, 36]]*2, "watch list drift")
    checks = criteria(main["B"])
    summary = dict(training=train, main_run=main_run, regression_run=reg_run, main=main, regression=regression,
                   checks=checks, b_passed=all(checks.values()), release_candidate=False)
    path = root / "scores/adjacent.json"
    data = encode(summary)
    if replay:
        check(path.read_bytes() == data, "adjacent replay mismatch")
    else:
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    report = score(args.root, args.replay)
    for name, section in (("A", report["main"]["A"]), ("B", report["main"]["B"]),
                          ("regression", report["regression"]["all"])):
        print(name, {k: [section[m][k] for m in MODES]
                     for k in ("correct", "moving_both", "fixed_both", "fixed_changed", "all_four")})
    print("B checks:", report["checks"])
