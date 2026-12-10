"""Compare direct chart difference answers with unit-guarded subtraction."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median

from format_chart_output import format_chart_output
from score_dev import CHART_TYPES, read_cases, score_answer


TASKS = ("operand_high", "operand_low", "difference")
TICKS = (10, 20)
OFFSETS = ("midpoint", "nonmidpoint")


def validate_manifest(manifest, predictions):
    if manifest.keys() != predictions.keys():
        missing = sorted(manifest.keys() - predictions.keys())
        extra = sorted(predictions.keys() - manifest.keys())
        raise ValueError(f"prediction IDs differ: missing={missing}, unexpected={extra}")
    if len(manifest) != 48:
        raise ValueError("the experiment requires 48 input rows")

    scenarios = defaultdict(dict)
    for case_id, case in manifest.items():
        if (any(not isinstance(case.get(key), str) or not case[key].strip()
                for key in ("scenario_id", "question", "unit", "image_path"))
                or case.get("chart_type") not in CHART_TYPES
                or type(case.get("tick_step")) is not int or case["tick_step"] not in TICKS
                or case.get("offset_kind") not in OFFSETS or case.get("task") not in TASKS
                or case.get("answer_type") != "integer" or type(case.get("expected")) is not int
                or not isinstance(case.get("image_sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", case["image_sha256"])):
            raise ValueError(f"invalid manifest case {case_id}")
        prediction = predictions[case_id]
        elapsed = prediction.get("generation_seconds")
        if (not isinstance(prediction.get("output"), str) or type(elapsed) not in (float, int)
                or elapsed < 0 or not math.isfinite(elapsed)):
            raise ValueError(f"invalid prediction output or generation_seconds in {case_id}")
        tasks = scenarios[case["scenario_id"]]
        if case["task"] in tasks:
            raise ValueError(f"duplicate scenario task in {case_id}")
        tasks[case["task"]] = case

    balance = Counter()
    image_hashes = set()
    fixed = ("chart_type", "tick_step", "offset_kind", "unit", "image_path", "image_sha256")
    for scenario, tasks in scenarios.items():
        if tasks.keys() != set(TASKS):
            raise ValueError(f"incomplete scenario {scenario}")
        high, low, diff = (tasks[task] for task in TASKS)
        if any(high[key] != case[key] for case in (low, diff) for key in fixed):
            raise ValueError(f"scenario {scenario} changes a fixed field")
        if high["expected"] <= low["expected"] or high["expected"] - low["expected"] != diff["expected"]:
            raise ValueError(f"reference subtraction is inconsistent in {scenario}")
        step = high["tick_step"]
        remainders = (high["expected"] % step, low["expected"] % step)
        if not all(remainders) or any(
            (remainder == step // 2) != (high["offset_kind"] == "midpoint")
            for remainder in remainders
        ):
            raise ValueError(f"reference operands do not match the declared offset in {scenario}")
        if high["image_sha256"] in image_hashes:
            raise ValueError(f"image reused across scenarios in {scenario}")
        image_hashes.add(high["image_sha256"])
        balance[high["chart_type"], step, high["offset_kind"]] += 1
    if balance != {cell: 2 for cell in product(CHART_TYPES, TICKS, OFFSETS)}:
        raise ValueError(f"the experiment requires two scenarios per chart/tick/offset cell: {dict(balance)}")
    return scenarios


def score_output(case, raw):
    try:
        cleaned = format_chart_output(raw)
    except (ValueError, RecursionError):
        status, value, unit = "formatter_rejected", None, None
    else:
        status, value, unit = score_answer(cleaned, case)
    return {
        "case_id": case["case_id"], "status": status, "observed": value, "observed_unit": unit,
        "numeric_correct": value == case["expected"], "strict_correct": status == "correct",
    }


def guarded_subtraction(high, low):
    """Decide only from the two formatted responses, independent of benchmark gold."""
    if type(high["observed"]) is not int or type(low["observed"]) is not int:
        return None, None, "invalid_operand"
    high_unit, low_unit = high["observed_unit"], low["observed_unit"]
    if any(not isinstance(unit, str) or not unit.strip() for unit in (high_unit, low_unit)):
        return None, None, "missing_unit"
    if high_unit != low_unit:
        return None, None, "unit_conflict"
    return high["observed"] - low["observed"], high_unit, None


def score_scenario(scenario_id, cases, predictions):
    scored = {
        task: score_output(case, predictions[case["case_id"]]["output"])
        for task, case in cases.items()
    }
    high, low, direct = (scored[task] for task in TASKS)
    value, unit, refusal = guarded_subtraction(high, low)
    reference = cases["difference"]
    status = refusal
    if refusal is None:
        status, _, _ = score_answer(json.dumps({"answer": value, "unit": unit}), reference)
    unguarded = (
        high["observed"] - low["observed"]
        if high["observed"] is not None and low["observed"] is not None else None
    )
    return {
        "scenario_id": scenario_id,
        **{key: reference[key] for key in ("chart_type", "tick_step", "offset_kind")},
        "expected_difference": reference["expected"], "expected_unit": reference["unit"],
        "operand_high": {**high, "expected": cases["operand_high"]["expected"]},
        "operand_low": {**low, "expected": cases["operand_low"]["expected"]},
        "direct": direct,
        "guarded_program": {
            "status": status, "observed": value, "observed_unit": unit, "refusal": refusal,
            "numeric_correct": value == reference["expected"], "strict_correct": status == "correct",
        },
        "unguarded_program_numeric": {"observed": unguarded, "numeric_correct": unguarded == reference["expected"]},
    }


def paired(rows, metric):
    counts = Counter((row["direct"][metric], row["guarded_program"][metric]) for row in rows)
    return {
        "both_correct": counts[True, True], "direct_only_correct": counts[True, False],
        "program_only_correct": counts[False, True], "neither_correct": counts[False, False],
    }


def totals(rows):
    def arm(name):
        return {
            "answered": sum(row[name]["observed"] is not None for row in rows),
            "numeric_correct": sum(row[name]["numeric_correct"] for row in rows),
            "strict_correct": sum(row[name]["strict_correct"] for row in rows),
            "status_counts": dict(sorted(Counter(row[name]["status"] for row in rows).items())),
        }

    return {
        "scenarios": len(rows),
        "direct": arm("direct"),
        "guarded_program": {
            **arm("guarded_program"),
            "refused": sum(row["guarded_program"]["refusal"] is not None for row in rows),
            "by_refusal": {reason: sum(row["guarded_program"]["refusal"] == reason for row in rows)
                           for reason in ("invalid_operand", "missing_unit", "unit_conflict")},
        },
        "unguarded_program_numeric": {
            "answered": sum(row["unguarded_program_numeric"]["observed"] is not None for row in rows),
            "correct": sum(row["unguarded_program_numeric"]["numeric_correct"] for row in rows),
        },
        "paired": {name: paired(rows, metric) for name, metric in (
            ("numeric", "numeric_correct"), ("strict", "strict_correct"),
        )},
        "operand_numeric_correct": {
            task: sum(row[task]["numeric_correct"] for row in rows) for task in TASKS[:2]
        },
    }


def score_experiment(manifest, predictions):
    scenarios = validate_manifest(manifest, predictions)
    rows = [score_scenario(name, cases, predictions) for name, cases in scenarios.items()]
    timings = [
        tuple(predictions[cases[task]["case_id"]]["generation_seconds"] for task in TASKS)
        for cases in scenarios.values()
    ]

    def slice_field(field, values):
        return {str(value): totals([row for row in rows if row[field] == value]) for value in values}

    def time_summary(samples):
        return {"median": round(median(samples), 6), "min": round(min(samples), 6), "max": round(max(samples), 6)}

    summary = {
        "overall": totals(rows),
        "by_chart_type": slice_field("chart_type", CHART_TYPES),
        "by_offset_kind": slice_field("offset_kind", OFFSETS),
        "by_tick_step": slice_field("tick_step", TICKS),
        "latency_seconds": {
            "scope": "Model generation only. Two-read latency is the per-scenario sum of sequential operand calls.",
            "scenarios": len(timings),
            "direct": time_summary([direct for _, _, direct in timings]),
            "two_sequential_operands": time_summary([high + low for high, low, _ in timings]),
            "paired_two_minus_direct": time_summary([high + low - direct for high, low, direct in timings]),
        },
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "predictions", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    try:
        rows, summary = score_experiment(read_cases(args.manifest), read_cases(args.predictions))
        summary["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                    for name, path in (("manifest", args.manifest), ("predictions", args.predictions))}
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8", newline="\n")
        (args.output / "scored.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                                   encoding="utf-8", newline="\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
