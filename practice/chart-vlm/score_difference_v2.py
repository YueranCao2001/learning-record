"""Evaluate raw v1 gates and matched formatted answers, keeping probes out of the gates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from compare_release import load_json, sha256, visual_answer
from format_chart_output import format_chart_output
from score_dev import evaluate, read_cases, score_answer
from score_offgrid_difference import guarded_subtraction


PROJECT = Path(__file__).resolve().parent
FIRST_RELEASE = PROJECT / "results/2026-12-08/release"
TASK_COUNTS = {
    "dev": {"read": 8, "difference": 12, "highest": 4},
    "holdout": {"read": 16, "difference": 16, "highest": 16},
}


def check_probes(cases, probes):
    fixed = ("split", "image_sha256", "image_path", "unit", "chart_type", "value_labels",
             "template_family", "source_group", "tick_step", "position")
    expected_ids = set()
    for key, case in cases.items():
        if case["task"] != "difference":
            continue
        high, low = case["operands"]
        if (type(high) is not int or type(low) is not int or high <= low
                or high - low != case["expected"] or len(set(case["operand_labels"])) != 2):
            raise ValueError(f"invalid reference operands for {key}")
        for index, role in enumerate(("high", "low")):
            probe_id = f"{key}-{role}"
            expected_ids.add(probe_id)
            probe = probes[probe_id]
            if (any(probe[field] != case[field] for field in fixed)
                    or probe["task"] != "read" or probe["answer_type"] != "integer"
                    or type(probe["expected"]) is not int or probe["expected"] != case["operands"][index]
                    or case["operand_labels"][index] not in probe["question"]):
                raise ValueError(f"probe does not match the reference chart and operand: {probe_id}")
    if expected_ids != probes.keys() or cases.keys() & probes.keys():
        raise ValueError("each difference requires exactly two distinct probes")


def group_cases(cases, probes):
    split = next(iter(cases.values()))["split"]
    if (split not in TASK_COUNTS or any(c["split"] != split for c in cases.values())
            or Counter(c["task"] for c in cases.values()) != TASK_COUNTS[split]):
        raise ValueError("unexpected evaluation split or task distribution")
    hashes = {case["image_sha256"] for case in cases.values()}
    if len(hashes) != len(cases) or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("expected distinct primary image digests")
    for field, choices in (("chart_type", ("bar", "line")), ("value_labels", (True, False))):
        if Counter(c[field] for c in cases.values()) != {choice: len(cases) // 2 for choice in choices}:
            raise ValueError(f"unbalanced {field}")
    check_probes(cases, probes)
    groups = {"all": list(cases), "probes": list(probes)}
    for task in TASK_COUNTS[split]:
        groups[task] = [k for k, c in cases.items() if c["task"] == task]
    groups["numeric"] = groups["difference"] + groups["read"]
    groups["annotated"] = [k for k, c in cases.items() if c["value_labels"]]
    groups["axis_only"] = [k for k, c in cases.items() if not c["value_labels"]]
    for task in ("difference", "read", "probes"):
        source = probes if task == "probes" else cases
        groups["axis_only_" + task] = [k for k in groups[task] if not source[k]["value_labels"]]
    for position in ("midpoint", "nonmidpoint"):
        ids = [k for k in groups["axis_only_difference"] if cases[k]["position"] == position]
        groups[position + "_difference"] = ids
        if split == "holdout" and len(ids) != 4:
            raise ValueError(f"expected four unlabelled {position} difference questions")
    if split == "holdout" and len(groups["axis_only_difference"]) != 8:
        raise ValueError("expected eight unlabelled difference questions")
    return split, groups


def verify_inputs(args, probe_path, count):
    pinned = load_json(FIRST_RELEASE / "confirmation-freeze.json")
    sources = {
        "runner": PROJECT / "run_baseline.py", "comparison": PROJECT / "compare_release.py",
        "scorer": PROJECT / "score_dev.py", "formatter": PROJECT / "format_chart_output.py",
        "protocol": args.protocol,
    }
    for name, path in sources.items():
        if sha256(path) != pinned[name + "_sha256"]:
            raise ValueError(f"{name} differs from the pinned release")
    merged_digest = hashlib.sha256(args.manifest.read_bytes() + probe_path.read_bytes()).hexdigest()
    reference = load_json(FIRST_RELEASE / "confirmation-base-run-receipt.json")
    base = load_json(args.base / "run-receipt.json")
    candidate = load_json(args.candidate / "run-receipt.json")
    fixed = ("model_id", "revision", "weight_sha256", "runner_sha256", "model_config", "generation")
    for run in (base, candidate):
        if (run["manifest_sha256"] != merged_digest or run["cases"] != count
                or any(run[field] != reference[field] for field in fixed)):
            raise ValueError("run receipt does not match the combined manifest and pinned model settings")
    adapter = candidate["adapter_sha256"]
    if ("adapter_sha256" in base or base["software"] != candidate["software"]
            or set(adapter) != {"adapter_model.safetensors", "adapter_config.json"}
            or not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in adapter.values())):
        raise ValueError("expected a base run and a LoRA run on the same software")
    return {
        "manifest_sha256": sha256(args.manifest), "probes_sha256": sha256(probe_path),
        "combined_manifest_sha256": merged_digest, "adapter_sha256": adapter,
        "protocol_sha256": sha256(args.protocol), "formatter_sha256": pinned["formatter_sha256"],
        "scorer_sha256": sha256(Path(__file__)), "subtraction_sha256": sha256(PROJECT / "score_offgrid_difference.py"),
    }


def parse_output(case, output):
    status, answer, unit = score_answer(output, case)
    return {
        "status": status, "observed": answer, "observed_unit": unit,
        "answer_correct": answer == case["expected"],
        "unit_correct": not status.startswith("invalid_") and unit == case["unit"],
    }


def diagnose(key, case, scores):
    high, low = (scores[f"{key}-{role}"]["formatted"] for role in ("high", "low"))
    value, unit, refusal = guarded_subtraction(high, low)
    program_correct = (value, unit) == (case["expected"], case["unit"])
    both = high["answer_correct"] and low["answer_correct"]
    return {
        "both_read_exact": both, "direct_wrong_both_read_exact": both and not scores[key]["formatted"]["answer_correct"],
        "program_correct": program_correct, "cancellation": program_correct and not both,
        "unit_mismatch": not (high["unit_correct"] and low["unit_correct"]),
        "difference": value, "unit": unit, "refusal": refusal,
    }


def score_run(run, cases, probes, groups):
    predictions = read_cases(run / "predictions.jsonl")
    inputs = cases | probes
    if list(predictions) != list(inputs):
        raise ValueError(f"expected every primary and probe ID in manifest order: {run}")
    scores = {}
    for key, case in inputs.items():
        output = predictions[key]["output"]
        if not isinstance(output, str):
            raise ValueError(f"missing output text for {key}")
        try:
            normalized = format_chart_output(output)
        except (ValueError, RecursionError):
            normalized = ""
        scores[key] = {
            "raw": parse_output(case, output), "formatted": parse_output(case, normalized),
            "visual_correct": visual_answer(output, case),
        }
    _, strict = evaluate(cases, {key: predictions[key] for key in cases})
    summary = {"raw_pairs": strict["pairs"]["by_kind"], "predictions_sha256": sha256(run / "predictions.jsonl")}
    for mode in ("raw", "formatted"):
        summary[mode] = {}
        for name, ids in groups.items():
            rows = [scores[key][mode] for key in ids]
            summary[mode][name] = {
                "total": len(ids), "strict_correct": sum(r["status"] == "correct" for r in rows),
                "answer_correct": sum(r["answer_correct"] for r in rows),
                "unit_correct": sum(r["unit_correct"] for r in rows),
            }
    for key in groups["difference"]:
        scores[key]["diagnosis"] = diagnose(key, cases[key], scores)
    diagnostics = [scores[key]["diagnosis"] for key in groups["difference"]]
    summary["diagnostics"] = {"difference_cases": len(diagnostics)}
    for field in ("both_read_exact", "direct_wrong_both_read_exact", "program_correct", "cancellation", "unit_mismatch"):
        summary["diagnostics"][field] = sum(row[field] for row in diagnostics)
    return scores, summary


def original_gates(protocol, groups, base, candidate, pairs):
    """Keep the original raw format and visual gates separate from the matched formatted contrast."""
    if any(item["total"] != protocol["evaluation"]["pairs_per_kind"] for item in pairs.values()):
        raise ValueError("pair counts differ from the frozen protocol")
    limits = protocol["release_gates"]
    primary = groups["all"]
    def raw_correct(scores):
        return sum(scores[key]["raw"]["status"] == "correct" for key in primary)

    def visual(scores, ids):
        return sum(scores[key]["visual_correct"] for key in ids)

    schema = sum(not candidate[key]["raw"]["status"].startswith("invalid_") for key in primary)
    axis = groups["axis_only"]
    measurements = {
        "strict_schema": (schema, limits["strict_schema_min"]),
        "strict_correct": (raw_correct(candidate), limits["strict_correct_min"]),
        "strict_gain": (raw_correct(candidate) - raw_correct(base), limits["strict_gain_min"]),
        "visual_correct": (visual(candidate, primary), limits["visual_correct_min"]),
        "visual_total_delta": (visual(candidate, primary) - visual(base, primary), -limits["visual_total_max_drop"]),
        "visual_axis_only_delta": (visual(candidate, axis) - visual(base, axis), -limits["visual_axis_only_max_drop"]),
        "strict_both_correct_pairs": (sum(p["both_correct"] for p in pairs.values()), limits["strict_both_correct_pairs_min"]),
    }
    for kind, counts in pairs.items():
        measurements[f"strict_both_correct_{kind}_pairs"] = (
            counts["both_correct"], limits["strict_both_correct_per_pair_kind_min"])
    return {key: {"observed": value, "minimum": floor, "passed": value >= floor}
            for key, (value, floor) in measurements.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "protocol", "base", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    probe_path = args.manifest.with_name("probes.jsonl")
    try:
        cases, probes = read_cases(args.manifest), read_cases(probe_path)
        split, groups = group_cases(cases, probes)
        summary = verify_inputs(args, probe_path, len(cases) + len(probes))
        base, summary["base"] = score_run(args.base, cases, probes, groups)
        candidate, summary["candidate"] = score_run(args.candidate, cases, probes, groups)
        summary.update(split=split, gates={}, v1_passed=None)
        if split == "holdout":
            gates = original_gates(load_json(args.protocol), groups, base, candidate, summary["candidate"]["raw_pairs"])
            summary.update(gates=gates, v1_passed=all(gate["passed"] for gate in gates.values()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=False)
    rows = ({"case_id": key, "probe": key in probes, "expected": case["expected"], "expected_unit": case["unit"],
             "base": base[key], "candidate": candidate[key]} for key, case in (cases | probes).items())
    with (args.output / "paired.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"split": split, "v1_passed": summary["v1_passed"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
