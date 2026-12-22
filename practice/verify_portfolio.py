"""Recompute selected checks from public records, offline with Python 3.10+.

Run python -B -X utf8 practice/verify_portfolio.py [project directory name].
This audits stored results. It does not train, generate new predictions, or use a network.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    return [json.loads(s) for s in file.read_bytes().splitlines() if s.strip()]


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, received {actual!r}")


def charts(root):
    manifest = rows(root / "2026-12-16/fresh-v5/data/holdout/manifest.jsonl")
    scores = rows(root / "2026-12-21/contrast-v48/scores/v5.jsonl")
    check((len(manifest), len(scores)), (48, 80), "main and probes")
    by_id = {s["case_id"]: s for s in scores}
    check((len(set(x["case_id"] for x in manifest)), len(by_id)), (48, 80), "distinct ids")
    correct = Counter()
    for sample in manifest:
        record = by_id[sample["case_id"]]
        check(record["expected"], sample["expected"], sample["case_id"])
        for side in ("base", "candidate"):
            result = record[side]["formatted"]
            correct[side] += result["status"] == "correct"
    check((correct["base"], correct["candidate"]), (38, 37), "v5 formatted")
    key = "v5-holdout-01-a"
    high, low, direct = [
        by_id[key + suffix]["candidate"]["formatted"]["observed"]
        for suffix in ("-high", "-low", "")
    ]
    check((high, low, direct, high-low), (55, 45, 9, 10), "difference probe")
    return "v5 base 38/48, v48 37/48 | 55 - 45 = 10, model 9"


def routing(root):
    folder = root / "2026-12-01/rejection-v2/confirmation"
    records = rows(folder / "confirmation-paired.jsonl")
    check(len({s["sample_id"] for s in records}), 570, "unique queries")
    group = [s for s in records if s["split"] != "same_domain_oos"]
    classes = sorted({s["expected_intent"] for s in group} - {"out_of_scope"})
    check((len(records), len(group), len(classes)), (570, 530, 11), "cohort")
    metrics = []
    for arm in ("baseline", "candidate"):
        table = Counter()
        for row in group:
            output = row[arm]
            predicted = None
            if output["format_valid"]:
                predicted = json.loads(output["raw_reply"])["intent"]
            gold = row["expected_intent"]
            check(predicted == gold, output["task_correct"], row["sample_id"])
            table[gold, predicted] += 1
        scores = []
        for label in classes:
            support = sum(v for (g, _), v in table.items() if g == label)
            # Match evaluate.py: only in-scope rows participate in macro F1.
            count = sum(v for (g, p), v in table.items() if g in classes and p == label)
            check(support, 30, label)
            scores.append(2 * table[label, label] / (support + count))
        metrics.append((round(100 * sum(scores) / len(classes), 2),
                        table["out_of_scope", "out_of_scope"]))
    check(metrics, [(95.60, 198), (98.34, 196)], "macro F1 and OOS")
    return "macro F1 95.60% -> 98.34% | OOS recall 198/200 -> 196/200"


def extraction(root):
    folder = root / "2026-11-20-dpo-short-run-v1"
    examples = read(folder / "evaluation-inputs.json")["rows"]
    gold = {s["id"]: s["expected"] for s in examples if s["cohort"] != "dpo-dev"}
    check(len(gold), 11, "historical cohort")
    totals = []
    for name in ("before", "after"):
        answers = {s["id"]: json.loads(s["raw"])
                   for s in read(folder / (name + ".json"))["generations"] if s["id"] in gold}
        check(set(answers), set(gold), "complete answers")
        totals.append(sum(answers[k] == v for k, v in gold.items()))
        record = answers["voc-01-wording-0-venue-first"]
        check(record["time"], None, "unknown time")
        check(record["location"], None if name == "before" else "白榆印制室", "venue")
    check(totals, [3, 8], "historical exact")
    return "November historical DPO 3/11 -> 8/11 | venue recovered, time null"


def industrial(root):
    folder = root / "2026-12-08/work-order-release-v2"
    records = rows(folder / "final-confirmation-paired-scores.jsonl")
    fresh = rows(folder / "fresh-action-paired-scores.jsonl")
    primary = [s for s in records if s["panel"] == "primary"]
    check((len(records), len(primary), len(fresh)), (96, 64, 16), "cohorts")
    check([sum(s["results"][k]["whole"] for s in primary)
           for k in ("pilot", "release")], [38, 41], "primary exact")

    def field(batch, arm, index):
        # matched includes device at position 0. gold_fields and present omit it.
        hits = positives = false_fills = 0
        for s in batch:
            pred = s["results"][arm]
            if s["gold_fields"][index] == "1":
                positives += 1
                hits += pred["matched"][index + 1] == "1"
            else:
                false_fills += pred["present"][index] == "1"
        return hits, positives, false_fills, len(batch)-positives

    check(field(records, "release", 2), (3, 6, 0, 90), "alarms")
    check(field(records, "release", 3), (8, 10, 0, 86), "actions")
    for version in ("pilot_action_with_rules", "release"):
        check(field(fresh, version, 3), (6, 8, 0, 8), version)
    return "primary 38/64 -> 41/64 | alarms 3/6 | actions 8/10 | fresh both 6/8"


def rag(root):
    repeat = read(root / "2026-10-21-repeat-review.json")["rows"]
    check(len(repeat), 4, "one query, four calls")
    check(sum(r["provenance_passed"] for r in repeat), 4, "citation origin")
    check([r["version_selection_correct"] for r in repeat],
          [True, False, False, True], "A-B-B-A")
    rules = read(root.parent / "data/generation-pilot-sources-v1.json")["sources"]
    dated = [s for s in rules if s["source_id"] == "dated-policy"]
    for date, expected in [("2026-10-14", "v1"), ("2026-10-15", "v2")]:
        valid = [s["version"] for s in dated if s["effective_from"] <= date
                 and (not s["effective_until_exclusive"] or date < s["effective_until_exclusive"])]
        check(valid, [expected], "version for " + date)
    return "October A-B-B-A | citation origin 4/4 | correct version 2/4"


def serving(root):
    result = read(root / "2026-11-27-stage2-acceptance.json")
    archive = Counter()
    for entry in result["archive"].values():
        archive.update(entry["outcomes"])
    check((archive["completed"], archive["deadline_before_http"],
           archive["queue_full"], sum(archive.values())), (1226, 82, 124, 1432), "archive")
    rounds = result["live"]["rounds"]
    live = Counter()
    for run in rounds:
        for req in run["requests"]:
            outcome = req.get("outcome")
            if outcome is None:  # Earlier paced probe only records HTTP status and termination.
                check((req["http_status"], req["done_reason"]), (200, "stop"), "paced request")
                outcome = "completed"
            live[outcome] += 1
    check(live, {"completed": 75, "deadline_before_http": 5, "queue_full": 8}, "new run")
    for run, expected in zip(rounds[-2:], [
        [5519.30, 5109.76, 5061.27, 4660.62, 4540.21, 4160.27, 3979.94, 3624.36],
        [None, 5.47, 6.15, 5.14, 7.12, 7.21, 7.03, 8.31],
    ]):
        waits = [None if r["http_start_ms"] is None else
                 round(r["http_start_ms"] - r["submitted_ms"], 2)
                 for r in run["requests"] if r["phase"] == "recovery"]
        check(waits, expected, run["policy"])
    return "1432 historical | 88 new = 75 completed + 5 expired + 8 rejected"


CHECKS = {"chart-vlm": charts, "intent-routing": routing, "sft-extraction": extraction,
          "industrial-maintenance": industrial, "rag-baseline": rag, "local-inference": serving}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", choices=[*CHECKS, "all"], default="all")
    name = parser.parse_args().project
    for slug, verify in CHECKS.items():
        if name in (slug, "all"):
            print(f"{slug} | {verify(ROOT / slug / 'results')}")

