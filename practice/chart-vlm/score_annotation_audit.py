"""Score paired chart renderings and independent operand questions."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from format_chart_output import format_chart_output
from score_dev import CHART_TYPES, read_cases, score_answer


CONDITIONS = ("axis_only", "value_labels")
TASKS = ("operand_high", "operand_low", "difference")
CELLS = {(condition, task) for condition in CONDITIONS for task in TASKS}
METRICS = ("raw_schema_valid", "raw_strict_correct", "formatted_schema_valid", "formatted_strict_correct", "numeric_correct")
INVALID_STATUSES = {"invalid_json", "invalid_schema", "invalid_type", "formatter_rejected"}


def validate_manifest(manifest, predictions):
    if manifest.keys() != predictions.keys():
        raise ValueError(f"prediction IDs differ: missing={sorted(manifest.keys() - predictions.keys())}, "
                         f"unexpected={sorted(predictions.keys() - manifest.keys())}")
    if len(manifest) != 72:
        raise ValueError("the audit requires exactly 72 input rows")
    scenarios = defaultdict(dict)
    for case_id, case in manifest.items():
        if (any(not isinstance(case.get(key), str) or not case[key].strip()
                for key in ("scenario_id", "question", "unit", "image_path"))
                or case.get("chart_type") not in CHART_TYPES or case.get("condition") not in CONDITIONS
                or case.get("task") not in TASKS or case.get("answer_type") != "integer"
                or type(case.get("expected")) is not int
                or not isinstance(case.get("image_sha256"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", case["image_sha256"])):
            raise ValueError(f"invalid audit manifest case {case_id}")
        if not isinstance(predictions[case_id].get("output"), str):
            raise ValueError(f"prediction {case_id} is missing string output")
        cells = scenarios[case["scenario_id"]]
        key = case["condition"], case["task"]
        if key in cells:
            raise ValueError(f"duplicate scenario condition/task at {case_id}")
        cells[key] = case

    chart_counts = Counter()
    image_hashes = set()
    for scenario, cells in scenarios.items():
        if cells.keys() != CELLS:
            raise ValueError(f"incomplete set of six questions in {scenario}")
        for task in TASKS:
            axis, labels = (cells[condition, task] for condition in CONDITIONS)
            if any(axis[key] != labels[key] for key in ("question", "expected", "unit", "chart_type")):
                raise ValueError(f"paired {task} changed a fixed field in {scenario}")
        whole_scenario = list(cells.values())
        chart = whole_scenario[0]["chart_type"]
        if len({(row["chart_type"], row["unit"]) for row in whole_scenario}) != 1:
            raise ValueError(f"tasks do not share a chart type and unit in {scenario}")
        for condition in CONDITIONS:
            high, low, diff = (cells[condition, task] for task in TASKS)
            if high["expected"] <= low["expected"] or diff["expected"] != high["expected"] - low["expected"]:
                raise ValueError(f"reference subtraction is inconsistent in {scenario}/{condition}")
            if len({(row["image_path"], row["image_sha256"]) for row in (high, low, diff)}) != 1:
                raise ValueError(f"questions do not share a single image in {scenario}/{condition}")
            if high["image_sha256"] in image_hashes:
                raise ValueError(f"reused figure across scenario/condition in {scenario}/{condition}")
            image_hashes.add(high["image_sha256"])
        chart_counts[chart] += 1
    if chart_counts != {"bar": 6, "line": 6}:
        raise ValueError(f"the audit requires six scenarios per chart type: observed {dict(chart_counts)}")
    return scenarios


def score_case(case, output):
    raw_status, _, _ = score_answer(output, case)
    try:
        formatted = format_chart_output(output)
    except (ValueError, RecursionError):
        status, numeric, unit = "formatter_rejected", None, None
    else:
        status, numeric, unit = score_answer(formatted, case)
    keys = ("case_id", "scenario_id", "condition", "chart_type", "task", "expected")
    return {
        **{key: case[key] for key in keys},
        "expected_unit": case["unit"], "observed": numeric, "observed_unit": unit,
        "raw_status": raw_status, "formatted_status": status,
        "raw_schema_valid": raw_status not in INVALID_STATUSES,
        "raw_strict_correct": raw_status == "correct",
        "formatted_schema_valid": status not in INVALID_STATUSES,
        "formatted_strict_correct": status == "correct",
        "numeric_correct": numeric == case["expected"],
    }


def totals(rows):
    return {
        "total": len(rows),
        **{metric: sum(row[metric] for row in rows) for metric in METRICS},
        "missing_numeric": sum(row["observed"] is None for row in rows),
    }


def pair_transitions(pairs, metric):
    outcomes = Counter((axis[metric], labels[metric]) for axis, labels in pairs)
    return {
        "total": len(pairs), "both_correct": outcomes[True, True],
        "axis_only_correct": outcomes[True, False], "value_labels_only_correct": outcomes[False, True],
        "both_incorrect": outcomes[False, False],
    }


def difference_case(scored, cells, condition):
    high, low, difference = (scored[cells[condition, task]["case_id"]] for task in TASKS)
    operands_ready = high["observed"] is not None and low["observed"] is not None
    operands_correct = high["numeric_correct"] and low["numeric_correct"]
    comparable = operands_ready and difference["observed"] is not None
    own_subtraction = high["observed"] - low["observed"] if operands_ready else None
    return {
        "condition": condition,
        "case_ids": {row["task"]: row["case_id"] for row in (high, low, difference)},
        "both_operands_correct": operands_correct, "operands_numeric_available": operands_ready,
        "difference_numeric_correct": difference["numeric_correct"],
        "difference_numeric_available": difference["observed"] is not None,
        "operand_subtraction": own_subtraction,
        "operand_subtraction_correct": own_subtraction == difference["expected"] if operands_ready else None,
        "difference_matches_operand_subtraction": (difference["observed"] == own_subtraction if comparable else None),
    }


def diagnose_difference(rows):
    incorrect = [row for row in rows if not row["difference_numeric_correct"]]
    comparable = [row for row in rows if row["operands_numeric_available"]]
    transitions = Counter((row["difference_numeric_correct"], row["operand_subtraction_correct"]) for row in comparable)
    return {
        "total": len(rows), "both_operand_reads_correct": sum(row["both_operands_correct"] for row in rows),
        "difference_numeric_incorrect_or_missing": len(incorrect),
        "incorrect_with_both_operands_correct": sum(row["both_operands_correct"] for row in incorrect),
        "incorrect_with_wrong_numeric_operands": sum(row["operands_numeric_available"] and not row["both_operands_correct"]
                                                    for row in incorrect),
        "incorrect_with_missing_operand": sum(not row["operands_numeric_available"] for row in incorrect),
        "difference_missing_numeric": sum(not row["difference_numeric_available"] for row in rows),
        "all_three_numeric_comparable": sum(row["difference_matches_operand_subtraction"] is not None for row in rows),
        "difference_matches_own_operand_subtraction": sum(row["difference_matches_operand_subtraction"] is True for row in rows),
        "difference_inconsistent_with_own_operand_subtraction": sum(row["difference_matches_operand_subtraction"] is False for row in rows),
        "program_subtraction": {
            "available": len(comparable), "correct": transitions[True, True] + transitions[False, True],
            "both_correct": transitions[True, True], "only_direct_correct": transitions[True, False],
            "only_program_correct": transitions[False, True], "both_incorrect": transitions[False, False],
        },
    }


def score_audit(manifest, predictions):
    scenarios = validate_manifest(manifest, predictions)
    scored = {case_id: score_case(case, predictions[case_id]["output"]) for case_id, case in manifest.items()}
    rows = list(scored.values())
    by_condition = {}
    for condition in CONDITIONS:
        current = [row for row in rows if row["condition"] == condition]
        by_condition[condition] = {
            **totals(current),
            "by_task": {task: totals([row for row in current if row["task"] == task]) for task in TASKS},
            "by_chart_type": {chart: totals([row for row in current if row["chart_type"] == chart]) for chart in CHART_TYPES},
        }
    paired = {}
    for chart in ("all", *CHART_TYPES):
        pairs = [tuple(scored[cells[condition, "difference"]["case_id"]] for condition in CONDITIONS)
                 for cells in scenarios.values()
                 if chart == "all" or cells["axis_only", "difference"]["chart_type"] == chart]
        paired[chart] = {"numeric": pair_transitions(pairs, "numeric_correct"),
                         "strict_formatted": pair_transitions(pairs, "formatted_strict_correct")}
    details = [
        {"scenario_id": scenario, "chart_type": cells["axis_only", "difference"]["chart_type"],
         **{condition: difference_case(scored, cells, condition) for condition in CONDITIONS}}
        for scenario, cells in scenarios.items()
    ]
    summary = {
        "scenarios": len(scenarios),
        "overall": totals(rows), "by_condition": by_condition,
        "paired_difference": {**paired["all"], "by_chart_type": {chart: paired[chart] for chart in CHART_TYPES}},
        "difference_diagnostics": {condition: diagnose_difference([row[condition] for row in details]) for condition in CONDITIONS},
        "scenario_details": details,
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "predictions", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    try:
        scores, summary = score_audit(read_cases(args.manifest), read_cases(args.predictions))
        summary["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                   for name, path in (("manifest", args.manifest), ("predictions", args.predictions))}
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
        (args.output / "scored.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scores),
                                                    encoding="utf-8", newline="\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
