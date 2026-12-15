"""Matched strict direct answers, changes and regressions for selective label variants."""
import argparse
from hashlib import sha256 as bytes_sha
import json
from pathlib import Path
from audit_unit_pixels import pairs
from build_unit_shift import PROJECT, lines
from format_chart_output import format_chart_output
from prepare_operand_labels import MODES, PLAN, manifests
from run_digit_shift import ARMS, check, check_hash, load_json, read_rows, sha256, sources
from score_difference_v2 import parse_output

PIN = "6135eca6ba1131213d2888775662c580cb15a16693f387aa6a0ba752cab4ec3f"
FIELDS = ("output", "input_tokens", "generated_tokens", "image_grid_thw")


def load_answers(root, arm, listings, reference, old):
    runs = {}
    for kind, listing in listings.items():
        folder = root / kind / arm
        info = load_json(folder / "run-receipt.json")
        for field in ("model_id", "revision", "weight_sha256", "runner_sha256", "software", "model_config",
                      "generation", "gpu", "adapter_sha256"):
            check(info.get(field) == reference.get(field), "mismatch: " + field)
        check(info["cases"] == len(listing) and info["manifest_sha256"] == bytes_sha(lines(listing)).hexdigest(),
              "manifest")
        check_hash(PROJECT / "run_baseline.py", info["runner_sha256"])
        records = read_rows(folder / "predictions.jsonl")
        check([r["case_id"] for r in records] == [m["case_id"] for m in listing], "question order")
        for r in records:
            source = old[r["case_id"].rsplit("-", 1)[0]]
            check(r["input_tokens"] == source["input_tokens"] and r["image_grid_thw"] == source["image_grid_thw"],
                  "grid or question length mismatch")
        runs[kind] = {r["case_id"]: r for r in records}
    for key, r in runs["repeat"].items():
        check(all(r[f] == runs["run"][key][f] for f in FIELDS), "repeat mismatch: " + key)
    return runs["run"]


def parse(case, output):
    try:
        formatted = format_chart_output(output)
    except (ValueError, RecursionError):
        formatted = ""
    item = parse_output(case, formatted)
    ok = (item["status"] in ("correct", "wrong_numeric") and type(item["observed"]) is int
          and item["unit_correct"] and item["observed_unit"] == case["unit"])
    return item["observed"] if ok else None


def score_pair(question, a, b, mode):
    x, y = (question[k][mode] for k in (a, b))
    u, v = (question[k]["truth"] for k in (a, b))
    valid = x is not None and y is not None
    return dict(observed=[x, y], exact=valid and y - x == v - u, both=x == u and y == v,
                unchanged=valid and y == x, invalid=not valid)


def summarize(questions, rows):
    edits = [r for r in rows if r["kind"] != "distractor"]
    controls = [r for r in rows if r["kind"] == "distractor"]
    result = {}
    for mode in ("plain", *MODES):
        hit = {k for k, q in questions.items() if q[mode] == q["truth"]}
        original = {k for k, q in questions.items() if q["plain"] == q["truth"]}
        result[mode] = dict(n=len(questions), correct=len(hit),
                            invalid=sum(q[mode] is None for q in questions.values()),
                            gained=sorted(hit - original), lost=sorted(original - hit),
                            pairs=len(edits), both=sum(r[mode]["both"] for r in edits),
                            exact=sum(r[mode]["exact"] for r in edits),
                            unchanged=sum(r[mode]["unchanged"] for r in edits),
                            controls=len(controls), stable=sum(r[mode]["unchanged"] for r in controls),
                            control_both=sum(r[mode]["both"] for r in controls))
    return result


def consistent(summary):
    total = summary["all"]
    return all(total["both"][key] > total[mode][key] for key in ("correct", "exact")
               for mode in ("plain", "other")) and all(
        scene["both"]["correct"] >= scene[mode]["correct"]
        for scene in summary["scene"].values() for mode in ("plain", "other"))


def describe_errors(questions, cases):
    """Post hoc descriptive buckets for the two-operand condition, never a selection metric."""
    groups = {k: [] for k in ("invalid", "operand_value", "off_by_one", "other")}
    for key, row in questions.items():
        value = row["both"]
        if value == row["truth"]:
            continue
        if value is None:
            group = "invalid"
        elif value in cases[key]["operands"]:
            group = "operand_value"
        elif abs(value - row["truth"]) == 1:
            group = "off_by_one"
        else:
            group = "other"
        groups[group].append(key)
    return groups


def evaluate(cases, answers, old):
    questions = {}
    for k, case in cases.items():
        values = {mode: parse(case, answers[k + "-" + mode]["output"]) for mode in MODES}
        questions[k] = dict(case_id=k, truth=case["expected"], plain=parse(case, old[k]["output"]), **values)
    # Validate all eight scenes before restricting to the four unlabelled ones.
    panel = {k: v for k, v in sources()[1].items() if v["task"] == "difference"}
    rows = [dict(kind=kind, case_ids=[a, b], truth=[cases[a]["expected"], cases[b]["expected"]],
                 **{m: score_pair(questions, a, b, m) for m in ("plain", *MODES)})
            for kind, a, b in pairs(panel) if a in cases and b in cases]
    scenes = sorted({c["scene_id"] for c in cases.values()})
    by_scene = {}
    for scene in scenes:
        items = {k: q for k, q in questions.items() if cases[k]["scene_id"] == scene}
        subset = [r for r in rows if all(k in items for k in r["case_ids"])]
        check(len(items) == 6 and len(subset) == 7, "scene structure")
        by_scene[scene] = summarize(items, subset)
    summary = dict(all=summarize(questions, rows), scene=by_scene)
    summary["consistent"] = consistent(summary)
    summary["posthoc_both_errors"] = describe_errors(questions, cases)
    check(len(scenes) == 4 and len(rows) == 28 and summary["all"]["plain"]["pairs"] == 16, "design")
    return list(questions.values()), rows, summary


def score(root, replay):
    check_hash(PLAN, PIN)
    meta = root / "data/labels.json"
    check_hash(meta, load_json(PLAN)["labels_sha256"])
    cases, refs, free, listings = manifests(load_json(meta))
    report = dict(protocol=PIN, scorer=sha256(Path(__file__)), files={}, repeated_per_arm=len(listings["repeat"]))
    blobs, texts = {}, {}
    for arm in ARMS:
        for kind in listings:
            for f in ("predictions.jsonl", "run-receipt.json"):
                path = root / kind / arm / f
                report["files"][path.relative_to(root).as_posix()] = sha256(path)
        predictions = load_answers(root, arm, listings, refs[arm], free[arm])
        texts[arm] = {k: r["output"] for k, r in predictions.items()}
        questions, rows, report[arm] = evaluate(cases, predictions, free[arm])
        blobs[arm + "-questions.jsonl"] = lines(questions)
        blobs[arm + "-pairs.jsonl"] = lines(rows)
    report["posthoc_different_replies"] = [k for k in texts["base"] if texts["base"][k] != texts["unit"][k]]
    blobs["summary.json"] = (json.dumps(report, indent=1) + "\n").encode()
    folder = root / "scores"
    if not replay:
        folder.mkdir(exist_ok=False)
    for name, blob in blobs.items():
        path = folder / name
        if not replay:
            path.write_bytes(blob)
        check(path.read_bytes() == blob, "score mismatch: " + name)
    return {a: report[a]["consistent"] for a in ARMS}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    print("Matched label benefit:", score(args.root, args.replay))
