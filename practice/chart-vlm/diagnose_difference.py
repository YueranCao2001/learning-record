"""Probe both operands of every first-holdout difference with the original images."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

from score_dev import read_cases, score_answer
from score_offgrid_difference import guarded_subtraction, score_output


PROJECT = Path(__file__).resolve().parent
ARCHIVE = PROJECT / "results/2026-12-08/release"
ORIGINAL = ARCHIVE / "holdout-manifest.jsonl"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def operand_questions():
    import build_release_data as generator

    receipt = json.loads((ARCHIVE / "data-receipt.json").read_bytes())
    if digest(Path(generator.__file__)) != receipt["generator_sha256"]:
        raise ValueError("original chart generator changed")
    if digest(ORIGINAL) != receipt["splits"]["holdout"]["manifest_sha256"]:
        raise ValueError("original chart manifest changed")
    sources = {s.group: s for group in generator.SOURCES["holdout"].values() for s in group}
    layouts = {layout.family: layout for layout in generator.LAYOUTS["holdout"]}
    rng = random.Random(generator.SEEDS["holdout"])
    cases = iter(read_cases(ORIGINAL).values())
    # Replay each original RNG draw, including pairs for the two other tasks.
    for first in cases:
        second = next(cases)
        source = sources[first["source_group"]]
        layout = layouts[first["template_family"]]
        question, initial, changed, answer, changed_answer = generator.make_pair(
            rng, "holdout", source, layout, first["task"]
        )
        if first["pair_kind"] == "palette_change":
            changed, changed_answer = initial, answer
        for row, data, expected in ((first, initial, answer), (second, changed, changed_answer)):
            if row["question"] != question or row["expected"] != expected:
                raise ValueError(f"could not replay {row['case_id']}")
            if row["task"] != "difference":
                continue
            labels = re.findall("「([^」]+)」", question)
            high, low = [data[source.labels.index(label)] for label in labels]
            if high - low != expected:
                raise ValueError(f"operand mismatch for {row['case_id']}")
            for role, label, value in zip(("high", "low"), labels, (high, low), strict=True):
                yield {
                    "case_id": f"{row['case_id']}-{role}", "parent_id": row["case_id"],
                    "question": f"图中「{label}」的读数是多少{row['unit']}？",
                    "expected": value, "unit": row["unit"], "answer_type": "integer",
                    "image_path": row["image_path"], "image_sha256": row["image_sha256"],
                }


def prepare(holdout, output):
    probes = list(operand_questions())
    if output.exists():
        raise FileExistsError(output)
    (output / "images").mkdir(parents=True, exist_ok=False)
    for row in probes:
        source = holdout / row["image_path"]
        if digest(source) != row["image_sha256"]:
            raise ValueError(f"input image changed for {row['case_id']}")
        if row["case_id"].endswith("-high"):
            shutil.copyfile(source, output / row["image_path"])
    write_rows(output / "manifest.jsonl", probes)


def read_run(root, arm, probes):
    receipt = json.loads((root / arm / "run-receipt.json").read_bytes())
    prefix = f"first-holdout-{arm}"
    original = json.loads((ARCHIVE / f"{prefix}-run-receipt.json").read_bytes())
    freeze = json.loads((ARCHIVE / "freeze.json").read_bytes())
    expected_adapter = freeze["adapter_sha256"] if arm == "candidate" else None
    if (receipt.get("adapter_sha256") != expected_adapter
            or receipt["runner_sha256"] != freeze["runner_sha256"]
            or original["manifest_sha256"] != digest(ORIGINAL)):
        raise ValueError(f"{arm} does not match the first-holdout freeze")
    for key in ("model_id", "revision", "weight_sha256", "runner_sha256", "software",
                "model_config", "generation", "adapter_sha256"):
        if original.get(key) != receipt.get(key):
            raise ValueError(f"{arm} identity mismatch: {key}")
    if receipt["manifest_sha256"] != digest(root / "inputs/manifest.jsonl"):
        raise ValueError("probe manifest hash mismatch")
    operands = read_cases(root / arm / "predictions.jsonl")
    if operands.keys() != probes.keys() or receipt["cases"] != len(probes):
        raise ValueError("incomplete operand predictions")
    archived = read_cases(ARCHIVE / f"{prefix}-predictions.jsonl")
    if archived.keys() != read_cases(ORIGINAL).keys():
        raise ValueError(f"incomplete {arm} direct predictions")
    return archived | operands


def diagnose(direct, probes, predictions):
    key = direct["case_id"]
    answers = {}
    for name, question in (("direct", direct), ("high", probes[f"{key}-high"]), ("low", probes[f"{key}-low"])):
        raw = predictions[question["case_id"]]["output"]
        answers[name] = score_output(question, raw)
        answers[name]["raw_status"] = score_answer(raw, question)[0]
    high, low = answers["high"], answers["low"]
    value, unit, refusal = guarded_subtraction(high, low)
    both_read = high["numeric_correct"] and low["numeric_correct"]
    answers["both_operands_exact"] = both_read
    answers["program_correct"] = value == direct["expected"] and unit == direct["unit"]
    answers["program_refusal"] = refusal
    answers["equal_errors_cancel"] = answers["program_correct"] and not both_read
    return answers


def summarize(rows):
    return {
        "scenarios": len(rows),
        "raw_direct_status": dict(Counter(row["direct"]["raw_status"] for row in rows)),
        "formatted_direct_status": dict(Counter(row["direct"]["status"] for row in rows)),
        "formatted_operand_status": dict(Counter(row[role]["status"] for row in rows for role in ("high", "low"))),
        "both_operands_exact": sum(row["both_operands_exact"] for row in rows),
        "wrong_direct_number_with_exact_operands": sum(
            row["direct"]["status"] == "wrong_numeric" and row["both_operands_exact"] for row in rows
        ),
        "program_correct": sum(row["program_correct"] for row in rows),
        "equal_errors_cancel": sum(row["equal_errors_cancel"] for row in rows),
    }


def score(root, output):
    probes = read_cases(root / "inputs/manifest.jsonl")
    if len(probes) != 32 or list(probes.values()) != list(operand_questions()):
        raise ValueError("probes differ from the original chart reconstruction")
    release = json.loads((ARCHIVE / "hf-release.json").read_bytes())
    formatter_hash = digest(PROJECT / "format_chart_output.py")
    if formatter_hash != release["downloaded_file_sha256"]["format_chart_output.py"]:
        raise ValueError("formatter differs from the published artifact")
    predictions = {arm: read_run(root, arm, probes) for arm in ("base", "candidate")}
    rows = []
    for key, case in read_cases(ORIGINAL).items():
        if case["task"] != "difference":
            continue
        row = {name: case[name] for name in ("case_id", "chart_type", "value_labels", "unit", "expected")}
        row["expected_high"] = probes[f"{key}-high"]["expected"]
        row["expected_low"] = probes[f"{key}-low"]["expected"]
        for arm, responses in predictions.items():
            row[arm] = diagnose(case, probes, responses)
        rows.append(row)
    summary = {
        "scope": "Visible first-holdout diagnosis. Independent point probes do not reveal internal calculations.",
        "original_manifest_sha256": digest(ORIGINAL),
        "probe_manifest_sha256": digest(root / "inputs/manifest.jsonl"),
        "formatter_sha256": formatter_hash,
        "new_generations": len(probes) * len(predictions),
        "direct_sources": {
            arm: digest(ARCHIVE / f"first-holdout-{arm}-predictions.jsonl") for arm in predictions
        },
    }
    for arm in predictions:
        summary[arm] = summarize([row[arm] for row in rows])
        summary[arm]["direct_correct_by_annotation"] = {
            label: sum(row[arm]["direct"]["strict_correct"] for row in rows if row["value_labels"] is enabled)
            for label, enabled in (("axis_only", False), ("value_labels", True))
        }
    for name, original, candidate in (("lost", True, False), ("gained", False, True)):
        summary[name] = [
            row["case_id"] for row in rows
            if row["base"]["direct"]["strict_correct"] == original
            and row["candidate"]["direct"]["strict_correct"] == candidate
        ]
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "paired.jsonl", rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--holdout", type=Path, help="Original holdout image folder to prepare probes")
    mode.add_argument("--runs", type=Path, help="Folder containing inputs, base and candidate runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.holdout is not None:
        prepare(args.holdout, args.output)
    else:
        score(args.runs, args.output)
