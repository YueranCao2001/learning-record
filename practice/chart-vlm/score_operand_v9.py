"""Replay the frozen v9 operand controls. Do not use these scores for selection."""
import argparse
from pathlib import Path

from build_offset import encode
from build_operand_v9 import DAY, P, check, lines, load, sha, verify
from score_dev import read_cases
from score_difference_v2 import diagnose
from score_response_v4 import archive
from score_transfer_v6 import parse

PIN = "3b625446840d4ab5860216a7a5cdb73ba139481bfef8c60ddf7f3b5fcff9bc7b"
DATA = DAY/"panel-v9/data"
PRIOR = DAY/"local-gaps-v8"
ARMS = ("base", "local")
VIEWS = ("axis", "labels")
METRICS = ("correct", "value_exact", "unit_exact", "raw_valid", "raw_correct")


def inputs():
    plan = P/"operand-plan-v9.json"
    check(sha(plan) == PIN, "v9 plan drift")
    frozen = load(plan)
    receipt = PRIOR/"train/local/train-receipt.json"
    for field, file in (("panel", DATA/"audit.json"), ("model_receipt", receipt),
                        ("development", PRIOR/"scores/dev.json"), ("visual_runner", P/"run_baseline.py")):
        check(sha(file) == frozen[field], "v9 input drift: "+field)
    verify(DATA)
    cases = {name: read_cases(DATA/(name+".jsonl")) for name in ("visual", "text")}
    settings = load(DAY/"halfstep-v8/runs/base/run-receipt.json")
    return cases, settings, load(receipt)["artifact_sha256"]


def read_run(folder, kind, cases, settings, adapter):
    receipt = folder/"run-receipt.json"
    output = folder/"predictions.jsonl"
    rec = load(receipt)
    for key in ("model_id", "revision", "weight_sha256", "model_config", "software", "generation"):
        check(rec[key] == settings[key], "unexpected setting: "+key)
    check(rec.get("adapter_sha256") == adapter and rec["cases"] == len(cases), "wrong arm or count")
    check(rec["manifest_sha256"] == sha(DATA/(kind+".jsonl")), "wrong input")
    runner = "run_text_v9.py" if kind == "text" else "run_baseline.py"
    check(rec["runner_sha256"] == sha(P/runner), "runner changed")
    if kind == "text":
        check(rec["predictions_sha256"] == sha(output) and rec["image_inputs"] == 0
              and rec["exact_loaded_tensors"] == (224 if adapter else 0), "text output or weights")
        check(rec["baseline_sha256"] == sha(P/"run_baseline.py")
              and rec["text_helper_sha256"] == sha(P/"check_operand_text.py"), "text dependencies")
    predictions = read_cases(output)
    check(list(predictions) == list(cases), "wrong order or missing predictions")
    layout = {}
    for key, row in predictions.items():
        grid = row.get("image_grid_thw")
        check(grid == ([1, 30, 48] if kind == "visual" else None), "input grid mismatch")
        check(type(row["input_tokens"]) is int and row["input_tokens"] > 0 and
              type(row["generated_tokens"]) is int and
              1 <= row["generated_tokens"] <= rec["generation"]["max_new_tokens"], "invalid token count")
        layout[key] = (row["input_tokens"], grid)
    parsed = parse({k: dict(c, answer_type="integer") for k,c in cases.items()}, predictions)
    return parsed, layout, {"receipt": sha(receipt), "predictions": sha(output), "n": len(parsed)}


def compact(score):
    raw, fmt = score["raw"], score["formatted"]
    return dict(observed=fmt["observed"], observed_unit=fmt["observed_unit"], status=fmt["status"],
                correct=fmt["status"] == "correct", value_exact=fmt["answer_correct"],
                unit_exact=fmt["unit_correct"], raw_valid=not raw["status"].startswith("invalid_"),
                raw_correct=raw["status"] == "correct")


def pair(cases, scores):
    rows = []
    for key, case in cases.items():
        if case["condition"] != "direct" or case["value_labels"]:
            continue
        series = case["series_id"]
        row = {k: case[k] for k in ("series_id", "tick_step", "offset", "chart_type", "operands", "expected", "unit")}
        for arm, s in scores.items():
            out = dict(named=compact(s[series+"-text"]), calc=compact(s[series+"-calc"]))
            for view, suffix in zip(VIEWS, ("-a", "-b"), strict=True):
                k = series+suffix
                out[view] = dict(direct=compact(s[k]), given=compact(s[k+"-given"]),
                                 high=compact(s[k+"-high"]), low=compact(s[k+"-low"]),
                                 probes=diagnose(k, cases[k], s))
            row[arm] = out
        rows.append(row)
    check(len(rows) == len({r["series_id"] for r in rows}) == 24, "unmatched series")
    return rows


def count(items):
    return dict(n=len(items), **{k:sum(int(item[k]) for item in items) for k in METRICS})


def transition(pairs):
    """Count all four cells, always before -> after, including empty strata."""
    states = [(a["correct"], b["correct"]) for a,b in pairs]
    return dict(n=len(states), kept=states.count((True, True)), gained=states.count((False, True)),
                lost=states.count((True, False)), missed=states.count((False, False)))


def visual(items):
    probes = [item["probes"] for item in items]
    stats = {name:count([item[name] for item in items]) for name in ("direct", "given", "high", "low")}
    for name in ("both_read_exact", "program_correct", "cancellation", "unit_mismatch"):
        stats[name] = sum(d[name] for d in probes)
    stats["refusals"] = sum(d["refusal"] is not None for d in probes)
    stats["direct_to_given"] = transition((x["direct"], x["given"]) for x in items)
    for key, flag in (("both_exact", True), ("other", False)):
        stats[key] = transition((x["direct"], x["given"]) for x in items
                                if x["probes"]["both_read_exact"] == flag)
    return stats


def summarize(rows):
    summary = {}
    for arm in ARMS:
        series = [r[arm] for r in rows]
        stats = {k:count([item[k] for item in series]) for k in ("named", "calc")}
        stats["named_to_calc"] = transition((item["named"], item["calc"]) for item in series)
        stats["visual"] = visual([item[v] for item in series for v in VIEWS])
        for view in VIEWS:
            stats[view] = visual([item[view] for item in series])
            stats[view]["given_to_named"] = transition((i[view]["given"], i["named"]) for i in series)
        for key in ("direct", "given"):
            stats[key+"_axis_to_labels"] = transition((i["axis"][key], i["labels"][key]) for i in series)
        summary[arm] = stats
    delta = {k:transition((r["base"][k], r["local"][k]) for r in rows) for k in ("named", "calc")}
    for view in VIEWS:
        delta[view] = {k:transition((r["base"][view][k], r["local"][view][k]) for r in rows)
                       for k in ("direct", "given", "high", "low")}
    return dict(**summary, base_to_local=delta)


def score(root, replay):
    cases, settings, adapter = inputs()
    runs, layouts, scores = {}, {}, {}
    for arm in ARMS:
        scores[arm] = {}
        for kind, manifest in cases.items():
            name = kind+"/"+arm
            parsed, layout, runs[name] = read_run(root/name, kind, manifest, settings,
                                                  adapter if arm == "local" else None)
            check(layouts.setdefault(kind, layout) == layout, "different prompts or grids between arms")
            check(not scores[arm].keys() & parsed.keys(), "duplicate request")
            scores[arm].update(parsed)
    rows = pair(cases["visual"], scores)
    result = dict(plan=PIN, runs=runs, generations=sum(r["n"] for r in runs.values()),
                  all=summarize(rows), by_tick={str(step):summarize([r for r in rows if r["tick_step"] == step])
                                                for step in (10, 20)})
    archive(root/"scores", {"summary.json":encode(result), "paired.jsonl":lines(rows)}, replay)
    for arm in ARMS:
        s = result["all"][arm]
        print(arm, "direct, supplied (48), named, arithmetic (24):",
              s["visual"]["direct"]["correct"], s["visual"]["given"]["correct"],
              s["named"]["correct"], s["calc"]["correct"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    score(args.root, args.replay)
