"""Score the same frozen charts for the base and LoRA and apply release gates."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from score_dev import evaluate, read_cases, reject_constant, score_answer, unique_object


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def visual_answer(output, case):
    """Ignore the unit value and recover only the two predeclared format errors."""
    text = output.strip()
    fenced = re.fullmatch(r"```(?:json)?\r?\n(.*?)\r?\n```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
        if isinstance(obj, dict) and set(obj) == {"answer", "unit"}:
            value = obj["answer"]
            if case["answer_type"] == "integer" and isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,64}", value):
                obj["answer"] = int(value)
            text = json.dumps(obj, ensure_ascii=False)
    except (ValueError, RecursionError):
        return False
    _, answer, _ = score_answer(text, case)
    return answer == case["expected"]


def score_bundle(run, manifest):
    answers = read_cases(run / "predictions.jsonl")
    rows, strict = evaluate(manifest, answers)
    by_id = {row["case_id"]: row for row in rows}
    for case_id, entry in by_id.items():
        entry["visual_correct"] = visual_answer(answers[case_id]["output"], manifest[case_id])
    return by_id, strict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("protocol", "freeze", "manifest", "base", "candidate", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_json(args.protocol)
    locked = load_json(args.freeze)
    manifest = read_cases(args.manifest)
    base_receipt = load_json(args.base / "run-receipt.json")
    candidate_receipt = load_json(args.candidate / "run-receipt.json")
    digest = sha256(args.manifest)
    if (locked["protocol_sha256"] != sha256(args.protocol) or locked["holdout_manifest_sha256"] != digest
            or locked["comparison_sha256"] != sha256(Path(__file__))
            or locked["scorer_sha256"] != sha256(Path(__file__).with_name("score_dev.py"))):
        parser.error("the protocol, scorer or holdout manifest differs from the freeze record")
    fixed = ("model_id", "revision", "weight_sha256", "manifest_sha256", "runner_sha256", "software", "model_config", "generation")
    if (base_receipt["manifest_sha256"] != digest or base_receipt["runner_sha256"] != locked["runner_sha256"]
            or any(base_receipt[key] != candidate_receipt[key] for key in fixed)
            or "adapter_sha256" in base_receipt or candidate_receipt.get("adapter_sha256") != locked["adapter_sha256"]):
        parser.error("the run receipts do not establish the frozen comparison")

    base, base_strict = score_bundle(args.base, manifest)
    candidate, candidate_strict = score_bundle(args.candidate, manifest)
    expected = protocol["evaluation"]
    annotations = {"axis_only": False, "value_labels": True}
    groups = {
        "all": list(manifest),
        **{k: [i for i, row in manifest.items() if row["chart_type"] == k] for k in ("bar", "line")},
        **{k: [i for i, row in manifest.items() if row["value_labels"] is present] for k, present in annotations.items()},
    }
    if (len(groups["all"]) != expected["holdout_cases"]
            or any(len(groups[k]) != expected["cases_per_chart_type"] for k in ("bar", "line"))
            or any(len(groups[k]) != expected["cases_per_annotation_mode"] for k in annotations)
            or any(item["total"] != expected["pairs_per_kind"] for item in base_strict["pairs"]["by_kind"].values())):
        parser.error("holdout case or pair counts differ from the protocol")

    def counts(bundle, ids):
        return {
            "strict_schema": sum(not bundle[i]["status"].startswith("invalid_") for i in ids),
            "strict_correct": sum(bundle[i]["correct"] for i in ids),
            "visual_correct": sum(bundle[i]["visual_correct"] for i in ids),
        }

    slices = {k: {"cases": len(ids), "base": counts(base, ids), "candidate": counts(candidate, ids)} for k, ids in groups.items()}
    all_base = slices["all"]["base"]
    all_candidate = slices["all"]["candidate"]
    axis = slices["axis_only"]
    pair_groups = candidate_strict["pairs"]["by_kind"]
    limits = protocol["release_gates"]
    candidates = {
        "strict_schema": (all_candidate["strict_schema"], limits["strict_schema_min"]),
        "strict_correct": (all_candidate["strict_correct"], limits["strict_correct_min"]),
        "strict_gain": (all_candidate["strict_correct"] - all_base["strict_correct"], limits["strict_gain_min"]),
        "visual_correct": (all_candidate["visual_correct"], limits["visual_correct_min"]),
        "visual_total_delta": (all_candidate["visual_correct"] - all_base["visual_correct"], -limits["visual_total_max_drop"]),
        "visual_axis_only_delta": (axis["candidate"]["visual_correct"] - axis["base"]["visual_correct"], -limits["visual_axis_only_max_drop"]),
        "strict_both_correct_pairs": (candidate_strict["pairs"]["both_correct"], limits["strict_both_correct_pairs_min"]),
        **{
            f"strict_both_correct_{kind}_pairs": (entry["both_correct"], limits["strict_both_correct_per_pair_kind_min"])
            for kind, entry in pair_groups.items()
        },
    }
    gates = {name: {"observed": value, "minimum": minimum, "passed": value >= minimum} for name, (value, minimum) in candidates.items()}
    summary = {
        "protocol_sha256": locked["protocol_sha256"], "holdout_manifest_sha256": digest,
        "adapter_sha256": locked["adapter_sha256"],
        "case_slices": slices,
        "base_pair_metrics": base_strict["pairs"]["by_kind"], "candidate_pair_metrics": pair_groups,
        "gates": gates, "eligible_for_release": all(row["passed"] for row in gates.values()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    paired = [dict(case_id=case_id, base=base[case_id], candidate=candidate[case_id]) for case_id in manifest]
    (args.output / "paired.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in paired), encoding="utf-8", newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    main()
