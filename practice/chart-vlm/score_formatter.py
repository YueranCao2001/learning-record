"""Measure the frozen base-plus-formatter path on a matching held-out run."""

import argparse
import json
from pathlib import Path

from compare_release import load_json, sha256, visual_answer
from format_chart_output import format_chart_output
from score_dev import evaluate, read_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "base", "protocol", "freeze", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    frozen = load_json(args.freeze)
    receipt = load_json(args.base / "run-receipt.json")
    if (frozen["protocol_sha256"] != sha256(args.protocol)
            or frozen["holdout_manifest_sha256"] != sha256(args.manifest)
            or receipt["manifest_sha256"] != frozen["holdout_manifest_sha256"]
            or receipt["runner_sha256"] != frozen["runner_sha256"] or "adapter_sha256" in receipt
            or frozen["formatter_sha256"] != sha256(Path(__file__).with_name("format_chart_output.py"))
            or frozen["formatter_score_sha256"] != sha256(Path(__file__))):
        parser.error("formatter, base run or evaluation files differ from the freeze record")
    manifest = read_cases(args.manifest)
    raw = read_cases(args.base / "predictions.jsonl")
    formatted = {}
    for case_id, row in raw.items():
        try:
            output = format_chart_output(row["output"])
        except (ValueError, RecursionError):
            output = ""
        formatted[case_id] = {"case_id": case_id, "output": output}
    base_rows, base = evaluate(manifest, raw)
    candidate_rows, candidate = evaluate(manifest, formatted)
    protocol = load_json(args.protocol)
    expected = protocol["evaluation"]
    axis_ids = [i for i, row in manifest.items() if row["value_labels"] is False]
    if (len(manifest) != expected["holdout_cases"] or len(axis_ids) != expected["cases_per_annotation_mode"]
            or any(row["total"] != expected["cases_per_chart_type"] for row in base["cases"]["by_chart_type"].values())
            or any(row["total"] != expected["pairs_per_kind"] for row in base["pairs"]["by_kind"].values())):
        parser.error("case or pair counts differ from the protocol")
    base_visual = {i: visual_answer(raw[i]["output"], case) for i, case in manifest.items()}
    formatted_visual = {i: visual_answer(formatted[i]["output"], case) for i, case in manifest.items()}
    base_visual_count = sum(base_visual.values())
    formatted_visual_count = sum(formatted_visual.values())
    base_axis = sum(base_visual[i] for i in axis_ids)
    formatted_axis = sum(formatted_visual[i] for i in axis_ids)
    pair_groups = candidate["pairs"]["by_kind"]
    valid = sum(not row["status"].startswith("invalid_") for row in candidate_rows)
    limits = protocol["release_gates"]
    numbers = {
        "strict_schema": (valid, limits["strict_schema_min"]),
        "strict_correct": (candidate["cases"]["correct"], limits["strict_correct_min"]),
        "strict_gain": (candidate["cases"]["correct"] - base["cases"]["correct"], limits["strict_gain_min"]),
        "visual_correct": (formatted_visual_count, limits["visual_correct_min"]),
        "visual_total_delta": (formatted_visual_count - base_visual_count, -limits["visual_total_max_drop"]),
        "visual_axis_only_delta": (formatted_axis - base_axis, -limits["visual_axis_only_max_drop"]),
        "strict_both_correct_pairs": (candidate["pairs"]["both_correct"], limits["strict_both_correct_pairs_min"]),
        **{f"strict_both_correct_{kind}_pairs": (entry["both_correct"], limits["strict_both_correct_per_pair_kind_min"])
           for kind, entry in pair_groups.items()},
    }
    gates = {k: {"observed": n, "minimum": floor, "passed": n >= floor} for k, (n, floor) in numbers.items()}
    summary = {
        "pipeline": "pinned base model plus deterministic output formatting", "cases": len(manifest),
        "holdout_manifest_sha256": frozen["holdout_manifest_sha256"], "formatter_sha256": frozen["formatter_sha256"],
        "base_predictions_sha256": sha256(args.base / "predictions.jsonl"),
        "base": {"strict_correct": base["cases"]["correct"], "visual_correct": base_visual_count, "axis_visual_correct": base_axis},
        "formatted": {"strict_correct": candidate["cases"]["correct"], "visual_correct": formatted_visual_count,
                      "axis_visual_correct": formatted_axis, "schema_correct": valid, "pair_metrics": pair_groups},
        "gates": gates, "eligible_for_release": all(gate["passed"] for gate in gates.values()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (args.output / "formatted.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in formatted.values()), encoding="utf-8", newline="\n",
    )
    (args.output / "scored.jsonl").write_text(
        "".join(json.dumps({"case_id": c["case_id"], "base": b, "formatted": c}, ensure_ascii=False) + "\n"
                for b, c in zip(base_rows, candidate_rows, strict=True)), encoding="utf-8", newline="\n",
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
