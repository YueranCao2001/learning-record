"""Recompute paired uncertainty from the frozen fixed-evaluation archive."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from judge import IN_SCOPE_INTENTS, OUT_OF_SCOPE
from run_baseline import PROJECT, sha256, write_json

ARCHIVE = PROJECT / "results" / "2026-12-01" / "fixed-test"
REPEATS = 10_000
SEED = 20261201
LABEL_IDS = {label: i for i, label in enumerate((*IN_SCOPE_INTENTS, OUT_OF_SCOPE))}
MODES = ("baseline", "candidate")


def paired_outcomes(rows):
    repairs = sum(not r["baseline"]["task_correct"] and r["candidate"]["task_correct"] for r in rows)
    regressions = sum(r["baseline"]["task_correct"] and not r["candidate"]["task_correct"] for r in rows)
    disagreements = repairs + regressions
    tail = sum(math.comb(disagreements, k) for k in range(min(repairs, regressions) + 1))
    return {
        "samples": len(rows), "wrong_to_correct": repairs, "correct_to_wrong": regressions,
        "paired_binomial_p_two_sided": min(1.0, (2 * tail) / (2 ** disagreements)),
    }


def bootstrap_scope(strata, rng):
    labels = len(IN_SCOPE_INTENTS)
    tp = np.zeros((2, REPEATS, labels), dtype=np.int64)
    predicted = np.zeros_like(tp)
    false_rejects = np.zeros((2, REPEATS), dtype=np.int64)
    support = np.array([len(strata[label]) for label in IN_SCOPE_INTENTS])
    for label, group in strata.items():
        samples = rng.integers(0, len(group), size=(REPEATS, len(group)))
        label_id = LABEL_IDS[label]
        for mode_idx, mode in enumerate(MODES):
            guesses = np.array([LABEL_IDS.get(row[mode]["predicted_intent"], -1) for row in group])
            replayed = guesses[samples]
            tp[mode_idx, :, label_id] = (replayed == label_id).sum(axis=1)
            for predicted_id in range(labels):
                predicted[mode_idx, :, predicted_id] += (replayed == predicted_id).sum(axis=1)
            false_rejects[mode_idx] += (replayed == LABEL_IDS[OUT_OF_SCOPE]).sum(axis=1)
    f1 = (2 * tp / (predicted + support)).mean(axis=2)
    count = tp.sum(axis=2)
    return count[1] - count[0], f1[1] - f1[0], false_rejects[1] - false_rejects[0]


def bootstrap_correct_delta(rows, rng):
    sample = rng.integers(0, len(rows), size=(REPEATS, len(rows)))
    outcome = np.array([int(r["candidate"]["task_correct"]) - int(r["baseline"]["task_correct"]) for r in rows])
    return outcome[sample].sum(axis=1)


def report_intervals(pairs, subtypes, summary):
    scoped = defaultdict(list)
    same_domain = defaultdict(list)
    official = []
    for row in pairs:
        if row["split"] == "same_domain_oos":
            same_domain[subtypes[row["sample_id"]]].append(row)
        elif row["expected_intent"] == OUT_OF_SCOPE:
            official.append(row)
        else:
            scoped[row["expected_intent"]].append(row)
    scope = [r for label in IN_SCOPE_INTENTS for r in scoped[label]]
    near = [r for label in sorted(same_domain) for r in same_domain[label]]
    main = scope + official
    if len(scope) != 330 or len(official) != 200 or len(near) != 40 or set(scoped) != set(IN_SCOPE_INTENTS):
        raise ValueError("Expected the fixed 330/200/40 evaluation partition")
    if sorted(len(g) for g in scoped.values()) != [30] * 11:
        raise ValueError("Scoped bootstrap requires all eleven frozen class strata")

    rng = np.random.default_rng(SEED)
    scope_delta, f1_delta, false_reject_delta = bootstrap_scope(
        {key: scoped[key] for key in IN_SCOPE_INTENTS}, rng,
    )
    oos_delta = bootstrap_correct_delta(official, rng)
    near_delta = sum(bootstrap_correct_delta(same_domain[label], rng) for label in sorted(same_domain))
    draws = {
        "task_accuracy": (scope_delta + oos_delta) / len(main),
        "in_scope_macro_f1": f1_delta,
        "official_oos_recall": oos_delta / len(official),
        "in_scope_false_reject_rate": false_reject_delta / len(scope),
        "same_domain_oos_pass_rate": near_delta / len(near),
    }
    intervals = {}
    for name, dist in draws.items():
        low, high = np.quantile(dist * 100, [0.025, 0.975])
        intervals[name] = {
            "observed_delta_pp": summary["metric_deltas_pp"][name],
            "lower_95_pp": float(low), "upper_95_pp": float(high),
        }
    return intervals, {
        "main": paired_outcomes(main), "in_scope": paired_outcomes(scope),
        "official_oos": paired_outcomes(official), "same_domain_oos": paired_outcomes(near),
    }, {key: len(same_domain[key]) for key in sorted(same_domain)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = args.archive / "eval_summary.json"
    predictions = args.archive / "fixed-paired.jsonl"
    manifest_path = PROJECT / "data_manifest.json"
    summary = json.loads(report.read_bytes())
    if summary["manifest_sha256"] != sha256(manifest_path) or (
        summary["paired_predictions_sha256"] != sha256(predictions)
    ):
        raise ValueError("Fixed-evaluation archive differs from its fingerprints")
    manifest = json.loads(manifest_path.read_bytes())
    pairs = [json.loads(line) for line in predictions.read_bytes().splitlines()]
    expected = {
        row["sample_id"]: (split, row["expected_intent"])
        for split in ("test", "same_domain_oos") for row in manifest["splits"][split]["samples"]
    }
    observed = {row["sample_id"]: (row["split"], row["expected_intent"]) for row in pairs}
    if len(pairs) != len(observed) or expected != observed:
        raise ValueError("Fixed-evaluation coverage differs from the frozen manifest")
    subtypes = {row["sample_id"]: row["source_intent"] for row in manifest["splits"]["same_domain_oos"]["samples"]}
    intervals, discordant, subtype_counts = report_intervals(pairs, subtypes, summary)
    write_json(args.output, {
        "source_summary_sha256": sha256(report),
        "source_predictions_sha256": sha256(predictions),
        "review_code_sha256": sha256(Path(__file__).resolve()),
        "bootstrap": {
            "resamples": REPEATS, "seed": SEED, "numpy_version": np.__version__,
            "method": "paired row percentile bootstrap within the frozen strata",
            "strata": "11 scoped reference labels, official OOS, 4 original near-OOS intents",
            "same_domain_support_per_subtype": subtype_counts,
            "intervals_pp": intervals,
        },
        "discordant_pairs": discordant,
        "frozen_gate_outcomes": {name: entry["passed"] for name, entry in summary["gates"].items()},
    })
    print(f"archived {REPEATS} paired resamples for {len(pairs)} scored rows")


if __name__ == "__main__":
    main()
