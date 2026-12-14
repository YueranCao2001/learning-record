"""Score crossed interventions without touching candidate selection or independent data."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from compare_release import sha256
from point_metrics import analyze
from run_development_v3 import check_hash
from run_point_dev import ARCHIVE, MODELS, PLAN, PROJECT, frozen
from score_difference_v2 import parse_output, score_run, verify_inputs
from select_difference_v3 import check
from select_lr_study import paired_rows, prediction_signature


PLAN_SHA256 = "055795aeec9489b06f527339ca4136eefb0941bb7f924032489cce20fb90bd00"


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for row in rows).encode("utf-8")


def subtract(cases, scores):
    """Reuse both independent probes and the existing refusal policy, never the label."""
    derived = scores.copy()
    for key, row in cases.items():
        d = scores[key]["diagnosis"]
        text = "" if d["refusal"] else json.dumps({"answer": d["difference"], "unit": d["unit"]})
        parsed = parse_output(row, text)
        check((parsed["status"] == "correct") == d["program_correct"], "subtraction mismatch")
        derived[key] = {"formatted": parsed}
    return derived


def breakdown(keys, scores, derived):
    direct = {k for k in keys if scores[k]["formatted"]["status"] == "correct"}
    computed = {k for k in keys if derived[k]["formatted"]["status"] == "correct"}
    both = {k for k in keys if all(scores[k + "-" + side]["formatted"]["status"] == "correct"
                                  for side in ("high", "low"))}
    return {
        "total": len(keys), "raw_schema_valid": sum(
            not scores[k]["raw"]["status"].startswith("invalid_") for k in keys),
        "raw_correct": sum(scores[k]["raw"]["status"] == "correct" for k in keys),
        "direct_correct": len(direct), "unit_correct": sum(scores[k]["formatted"]["unit_correct"] for k in keys),
        "probe_correct": sum(scores[k + "-" + side]["formatted"]["status"] == "correct"
                             for k in keys for side in ("high", "low")),
        "invalid_probes": [k + "-" + side for k in keys for side in ("high", "low")
                           if scores[k + "-" + side]["formatted"]["status"].startswith("invalid_")],
        "computed_refused": [k for k in keys if scores[k]["diagnosis"]["refusal"]],
        "both_probes_correct": len(both), "direct_wrong_with_correct_probes": sorted(both - direct),
        "computed_correct": len(computed), "direct_only": sorted(direct - computed),
        "computed_only": sorted(computed - direct), "both_wrong": sorted(set(keys) - direct - computed),
        "computed_correct_without_exact_pair": sorted(computed - both),
    }


def compare_to_base(cases, probes, before, after):
    def out(s, k):
        r = s[k]["formatted"]
        return (r["observed"], r["observed_unit"], r["status"])
    return {
        "changed_main": [k for k in cases if out(before, k) != out(after, k)],
        "changed_probes": [k for k in probes if out(before, k) != out(after, k)],
        "gained_main": [k for k in cases if out(before, k)[2] != "correct" and out(after, k)[2] == "correct"],
        "lost_main": [k for k in cases if out(before, k)[2] == "correct" and out(after, k)[2] != "correct"],
    }


def evaluate(root):
    check_hash(PLAN, PLAN_SHA256)
    cases, probes, adapters = frozen()
    groups = {"difference": list(cases), "probes": list(probes)}
    subsets = {"all": list(cases), "axis": [k for k, r in cases.items() if not r["value_labels"]],
               "labelled": [k for k, r in cases.items() if r["value_labels"]]}
    base = root / "base"
    signature = prediction_signature(base)
    scores, results, edges = {}, {}, []
    for name in MODELS:
        folder = root / name
        if name != "base":
            args = SimpleNamespace(manifest=ARCHIVE / "data/manifest.jsonl", base=base, candidate=folder,
                                   protocol=PROJECT / "release-protocol-v1.json")
            inputs = verify_inputs(args, ARCHIVE / "data/probes.jsonl", len(cases) + len(probes))
            check(inputs["adapter_sha256"] == adapters[name], f"unexpected adapter for {name}")
        check(prediction_signature(folder) == signature, f"model inputs differ: {name}")
        scores[name], metrics = score_run(folder, cases, probes, groups)
        derived = subtract(cases, scores[name])
        direct, rows = analyze(cases, scores[name])
        computed, other = analyze(cases, derived)
        for row, calc in zip(rows, other, strict=True):
            check(row["case_ids"] == calc["case_ids"], "contrast alignment")
            edges.append({"model": name, **row, "computed_delta": calc["observed_delta"],
                          "computed_both_correct": calc["both_correct"]})
        results[name] = {
            "run_receipt_sha256": sha256(folder / "run-receipt.json"),
            "predictions_sha256": metrics["predictions_sha256"],
            "questions": {g: breakdown(keys, scores[name], derived) for g, keys in subsets.items()},
            "direct": direct, "computed": computed,
            "vs_base": compare_to_base(cases, probes, scores["base"], scores[name]),
        }

    files = {"paired.jsonl": json_lines(paired_rows(cases, probes, scores)), "edges.jsonl": json_lines(edges)}
    report = {
        "scope": "Development diagnosis only. Edges share images. Computed uses two separate queries.",
        "plan_sha256": PLAN_SHA256, "scorer_sha256": sha256(Path(__file__)),
        "paired_files_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        "models": results,
    }
    files["summary.json"] = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    files = evaluate(args.root)
    target = args.root / "scores"
    if args.replay:
        for name, content in files.items():
            check((target / name).read_bytes() == content, f"replay mismatch: {name}")
        print("Matched all three development archives.")
    else:
        target.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            (target / name).write_bytes(content)
        print("Scored the point development panel. No release decision.")


if __name__ == "__main__":
    main()
