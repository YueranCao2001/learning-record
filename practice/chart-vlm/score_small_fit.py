"""Rebuild the 32-question study from text receipts only. No model or pixels on replay."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from build_offset import OUT, PROJECT, check, check_hash, encode, lines, load_json, sha256
from build_small_fit import PLAN, SEED, frozen, order
from run_small_digits import HEADERS, pairs, signatures
from small_fit_metrics import ARMS, SIDES, summarize
from small_rain import audit as audit_rain

PROTOCOL_SHA = "ba94af06fbfaea4e2916073b5a1c515203c69de539c2388db0995f626606a198"


def read(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines()]


def nonnegative(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def training(root, meta, fit, ref, pf, replay):
    run = load_json(root / "train/train-receipt.json")
    for k in ("revision", "model_id", "weight_sha256", "trainable_parameters", "optimizer",
              "parameter_sha256_before"):
        check(run[k] == ref[k], "training drift: " + k)
    check(run["seed"] == SEED and run["protocol_sha256"] == PROTOCOL_SHA and
          run["trainer_sha256"] == sha256(PROJECT / "train_small_fit.py") and
          run["manifest_sha256"] == meta["manifest_sha256"]["train.jsonl"] and
          all(pf["software"][k] == run[k] for k in ("peft", "torch")), "training provenance")
    checkpoints = run["checkpoints"]
    digests = {run["parameter_sha256_before"]}
    weights = set()
    check(set(checkpoints) == set(ARMS[1:]), "checkpoint names")
    for name, item in checkpoints.items():
        hashes = item["artifact_sha256"]
        check(item["step"] == int(name[1:]) * len(fit) and
              set(hashes) == {"adapter_config.json", "adapter_model.safetensors"}, "wrong checkpoint")
        digests.add(item["parameter_sha256"])
        weights.add(hashes["adapter_model.safetensors"])
        if not replay:
            for path, signature in hashes.items():
                check_hash(root / "train" / name / "adapter" / path, signature)
    check(len(digests) == 4 and len(weights) == 3, "reused adapter")
    logs = run["step_logs"]
    check([r["case_id"] for r in logs] == list(order(fit)), "wrong order or control used")
    for i, row in enumerate(logs, 1):
        k = row["case_id"]
        digits = len(str(fit[k]["expected"]))
        check(row["step"] == i and row["supervised_tokens"] == pf["supervised_tokens_by_case"][k]+1 and
              nonnegative(row["loss"]) and nonnegative(row["gradient_norm_before_clip"]) and
              len(row["digit_ce"]) == len(row["digit_hit"]) == digits and
              all(nonnegative(v) for v in row["digit_ce"]) and all(type(v) is bool for v in row["digit_hit"]),
              "step or token mismatch")
        check(("digit_only" in row) == (i in (1, 32, 64, 96, 128)), "wrong gradient sample")
        if "digit_only" in row:
            g = row["digit_only"]
            check(math.isclose(g["loss"], mean(row["digit_ce"]), rel_tol=1e-4, abs_tol=1e-5),
                  "mask mismatch")
            for name in ("lora_A", "lora_B"):
                count = g[name]["nonzero"]
                val = g[name]["norm"]
                check(0 <= count <= 112 and nonnegative(val) and (val > 0) == (count > 0),
                      "bad gradient evidence")
    stats = []
    for start in range(0, len(logs), len(fit)):
        block = logs[start:start+len(fit)]
        stats.append(dict(epoch=len(stats)+1, mean_step_loss=mean(r["loss"] for r in block),
                          supervised=sum(r["supervised_tokens"] for r in block),
                          digits=sum(len(r["digit_ce"]) for r in block),
                          digit_ce=mean(x for r in block for x in r["digit_ce"]),
                          last_ce=mean(r["digit_ce"][-1] for r in block),
                          last_hits=sum(r["digit_hit"][-1] for r in block),
                          clip_steps=sum(r["gradient_norm_before_clip"] > 1 for r in block)))
    return checkpoints, stats


def generations(root, cases, meta, checkpoints, pf):
    reference = load_json(OUT / "dev/offset/run-receipt.json")
    saved, records = {}, {}
    for arm in (*ARMS, "repeat"):
        path = root / "run" / arm
        run = load_json(path / "run-receipt.json")
        for name in ("model_id", "revision", "weight_sha256", "software", "model_config",
                     "generation", "runner_sha256"):
            check(run[name] == reference[name], "inference mismatch: " + name)
        check(run["cases"] == len(cases) and run["manifest_sha256"] == meta["manifest_sha256"]["combined.jsonl"],
              "wrong inference panel")
        source = "e4" if arm == "repeat" else arm
        expected = None if source == "base" else checkpoints[source]["artifact_sha256"]
        check(run.get("adapter_sha256") == expected, "inference adapter mismatch")
        rows = records[arm] = read(path / "predictions.jsonl")
        check([r["case_id"] for r in rows] == list(cases), "prediction order")
        for a, b in zip(rows, records["base"], strict=True):
            k = a["case_id"]
            check(a["input_tokens"] == pf["input_tokens_by_case"][k] - pf["supervised_tokens_by_case"][k] - 1
                  and a["image_grid_thw"] == [1, 32, 48], "prompt length or image grid")
            check(a["input_tokens"] == b["input_tokens"] and a["image_grid_thw"] == b["image_grid_thw"] and
                  0 < a["generated_tokens"] <= run["generation"]["max_new_tokens"] and
                  nonnegative(a["generation_seconds"]), "unexpected inference metadata")
        saved[arm] = {r["case_id"]: r["output"] for r in rows}
    check(saved.pop("repeat") == saved["e4"] and
          all(a["generated_tokens"] == b["generated_tokens"] for a, b in
              zip(records["e4"], records["repeat"], strict=True)), "e4 reload changed answers")
    return saved


def last_digits(root, meta, cases, checkpoints, ref):
    path = root / "digits"
    receipt = load_json(path / "receipt.json")
    check(receipt["protocol_sha256"] == PROTOCOL_SHA and receipt["scripts"] == signatures() and
          receipt["headers"] == HEADERS and receipt["weights"] == ref["weight_sha256"] and
          receipt["e4"] == checkpoints["e4"]["artifact_sha256"], "digit provenance")
    check_hash(path / "pairs.jsonl", receipt["pairs_sha256"])
    expected = [(arm, keys, side, prefix, a, b, mode)
                for arm in ("base", "e4") for keys, side, prefix, a, b in pairs(meta, cases)
                for mode in HEADERS]
    rows = read(path / "pairs.jsonl")
    check(len(rows) == len(expected), "digit row count")
    details, totals = [], {}
    for item, row in zip(expected, rows, strict=True):
        arm, keys, side, prefix, a, b, mode = item
        check((arm, keys, side, prefix, [a, b], mode) == tuple(row[k] for k in
              ("arm", "case_ids", "side", "prefix", "choices", "mode")), "mismatched digit pair")
        x, y = row["scores"]
        for score in (x, y):
            digits = score["digits"]
            check(len(digits) == 10 and all(math.isfinite(v) for v in digits) and
                  (not 15 <= score["top"] < 25 or digits[score["top"]-15] == max(digits)), "digit logits")
        before, after = [s["digits"][b] - s["digits"][a] for s in (x, y)]
        details.append(dict(arm=arm, case_ids=keys, side=side, mode=mode, before=before, after=after,
                            change=after-before, switched=before < 0 < after,
                            both=x["top"] == 15+a and y["top"] == 15+b))
    for mode in HEADERS:
        totals[mode] = {}
        for arm in ("base", "e4"):
            totals[mode][arm] = {}
            for side in SIDES:
                group = [r for r in details if (r["arm"], r["side"], r["mode"]) == (arm, side, mode)]
                totals[mode][arm][side] = dict(n=len(group), positive=sum(r["change"] > 0 for r in group),
                    tied=sum(r["change"] == 0 for r in group), switched=sum(r["switched"] for r in group),
                    both=sum(r["both"] for r in group))
    return totals, details


def score(root, replay):
    check_hash(PLAN, PROTOCOL_SHA)
    meta, _, cases, fit, ref, pf = frozen()
    checkpoints, stats = training(root, meta, fit, ref, pf, replay)
    outputs = generations(root, cases, meta, checkpoints, pf)
    summary, rows = summarize(cases, outputs)
    conditional, details = last_digits(root, meta, cases, checkpoints, ref)
    summary.update(train=stats, identical_e4_reload=len(cases), last_digit=conditional,
                   raw_status={a: dict(Counter(r[s]["raw"] for r in rows if r["arm"] == a for s in SIDES))
                               for a in ARMS})
    summary["changed_from_base"] = {}
    for arm in ARMS[1:]:
        report = {}
        for d, side in enumerate(SIDES):
            keys = [k for k in cases if cases[k]["variant"][-1] == str(d)]
            values = {a: {r["case_ids"][d]: r[side]["value"] for r in rows if r["arm"] == a}
                      for a in ("base", arm)}
            report[side] = dict(text=sum(outputs[arm][k] != outputs["base"][k] for k in keys),
                                value=sum(values[arm][k] != values["base"][k] for k in keys))
        summary["changed_from_base"][arm] = report
    changes = []
    for arm in ARMS[1:]:
        previous = {r["case_ids"][0]: r for r in rows if r["arm"] == "base"}
        for r in rows:
            if r["arm"] != arm:
                continue
            for side, k in zip(SIDES, r["case_ids"], strict=True):
                b = previous[r["case_ids"][0]][side]
                if outputs[arm][k] != outputs["base"][k]:
                    changes.append(dict(arm=arm, case_id=k, side=side, expected=r["expected"],
                                        before=b, after=r[side], base_text=outputs["base"][k],
                                        new_text=outputs[arm][k]))
    files = {"rain.json": encode(audit_rain(root, read)),
             "summary.json": encode(summary), "pairs.jsonl": lines(rows), "changes.json": encode(changes),
             "last-digit.jsonl": lines(details)}
    dest = root / "scores"
    if replay:
        for name, data in files.items():
            check((dest / name).read_bytes() == data, "changed scores: " + name)
    else:
        dest.mkdir(exist_ok=False)
        for name, data in files.items():
            (dest / name).write_bytes(data)
    print("Free generation, original and control:",
          {a: [summary["arms"][a][s]["correct"] for s in SIDES] for a in ARMS})
    print("e4 repeat identical:", len(cases), "Expand:", summary["expand"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
