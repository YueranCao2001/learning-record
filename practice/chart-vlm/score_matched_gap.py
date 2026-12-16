"""Lock the development choice and report the matched triples separately."""
import argparse
from collections import Counter
from pathlib import Path

from build_matched_gap import ORDER, validate
from build_offset import check, encode, load_json, sha256
from build_short_contrast import V3, read
from format_chart_output import format_chart_output
from score_difference_v2 import parse_output
from score_strength import CONFIG, META, evaluate

DATA = "0432cdd005a32336b8377171bc93db23b6c79ffeb945b264b8f004b74b99ca11"
STUDY = "9d992305437d8f5316e6d1216fc7c886ee87eb9dd10363becce3bb1ba14347f8"
ARMS = ("base", "candidate")


def freeze(root, local=None):
    check(sha256(CONFIG) == STUDY, "strength plan")
    path = root/"strength"
    report, _ = evaluate(path, root/"contrast", replay=True)
    check(load_json(path/"scores/selection.json") == report, "selection drift")
    name = report["selected"]
    checks = report["checks"][name]["changes"]
    check(len(checks) == 7 and all(rule["passed"] for rule in checks.values()), "ineligible")
    hashes = report["adapters"][name]
    if local is not None:
        for filename, digest in hashes.items():
            check(sha256(local/filename) == digest, "incorrect local artifact")
    config = load_json(path/"variants"/name/META)
    diagnostics = load_json(path/"scores/diagnostics.json")
    check(diagnostics["target"] == name and diagnostics["repeat"]["count"] == 48 and
          not diagnostics["repeat"]["changed"], "reload drift")
    return dict(scope="Development selection only. Independent evaluation pending. No publication.",
                selected=name, model=config["base_model_name_or_path"], revision=config["revision"],
                r=config["r"], alpha=config["lora_alpha"], adapter_sha256=hashes, strength_plan=STUDY,
                training=sha256(root/"contrast/train/halves/train-receipt.json"),
                selection=sha256(path/"scores/selection.json"), diagnostics=sha256(path/"scores/diagnostics.json"),
                dev_predictions=sha256(path/"dev"/name/"predictions.jsonl"),
                repeat_predictions=sha256(path/"repeat/predictions.jsonl"), gates=checks)


def aggregate(groups, prediction):
    counts = Counter()
    records = {}
    for key, seq in groups.items():
        answers = [prediction[r["case_id"]] for r in seq]
        correct = [o["status"] == "correct" for o in answers]
        observed = [o["observed"] for o in answers]
        for tag, ok in zip(ORDER, correct, strict=True):
            counts[tag] += ok
        counts["adjacent_both"] += all(correct[:2])
        counts["all_three"] += all(correct)
        counts["first_two_equal"] += None not in observed[:2] and observed[0] == observed[1]
        counts["first_two_plus_one"] += all(type(i) is int for i in observed[:2]) and observed[1]-observed[0] == 1
        counts["invalid"] += sum(o["status"].startswith("invalid_") for o in answers)
        records[key] = dict(observed=observed, expected=[r["expected"] for r in seq], correct=correct)
    return dict(n=len(groups), counts=dict(counts), records=records)


def score(root, replay, local=None):
    lock = freeze(root, local)
    folder = root/"trio"
    path = folder/"data/matched.jsonl"
    check(sha256(path) == DATA, "matched series")
    data = read(path)
    groups = validate(data)
    for pool in ("uniform", "boundary", "below", "halves"):
        old = read(root/"contrast/data"/(pool+".jsonl"))
        for field in ("image_sha256", "values"):
            check(not {tuple(r[field]) for r in data} & {tuple(r[field]) for r in old}, field)
    ref = load_json(V3/"dev/base/run-receipt.json")
    scores = {}
    for arm in ARMS:
        run = folder/arm
        receipt = load_json(run/"run-receipt.json")
        check(receipt["manifest_sha256"] == DATA and receipt["cases"] == len(data) and
              all(receipt[f] == ref[f] for f in ("model_id", "revision", "weight_sha256", "software",
                                                "runner_sha256", "generation", "model_config")), "runner drift")
        check(receipt.get("adapter_sha256") == (lock["adapter_sha256"] if arm == "candidate" else None),
              "adapter drift")
        outputs = read(run/"predictions.jsonl")
        check([r["case_id"] for r in outputs] == [r["case_id"] for r in data], "missing observations")
        grid = [(r["input_tokens"], r["image_grid_thw"]) for r in outputs]
        if arm == "base":
            first = grid
        check(grid == first, "prompt drift")
        guesses = {}
        for c, row in zip(data, outputs, strict=True):
            try:
                normalized = format_chart_output(row["output"])
            except (ValueError, RecursionError):
                normalized = ""
            guesses[c["case_id"]] = parse_output(c, normalized)
        scores[arm] = aggregate(groups, guesses)
        scores[arm]["predictions"] = sha256(run/"predictions.jsonl")
        print(arm, scores[arm]["counts"])
    for f, content in ((root/"candidate.json", lock), (folder/"scores.json", dict(used_for_selection=False,
                       order=list(ORDER), manifest=DATA, results=scores))):
        if replay:
            check(f.read_bytes() == encode(content), "report drift")
        else:
            with f.open("xb") as out:
                out.write(encode(content))
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--adapter", type=Path)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    if not args.replay and args.adapter is None:
        cli.error("first run requires the selected local adapter")
    score(args.root, args.replay, args.adapter)
