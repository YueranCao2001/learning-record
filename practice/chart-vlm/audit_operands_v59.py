"""Post-hoc diagnostic on marked charts. Does not select weights or change a score."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

DAY = Path(__file__).resolve().parent / "results/2026-12-21"
TRIALS = ("replay-v57", "unit-v58", "balance-v59")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def diagnose(cases, arm):
    images = defaultdict(dict)
    for case in cases:
        if case["value_labels"]:
            group = images[case["image_sha256"]]
            role = case["role"]
            check(role not in group, "duplicate prompt")
            group[role] = case
    check(len(images) == 16, "expected 16 labelled images")

    def score(row):
        return row["outputs"][arm]["formatted"]

    counts = Counter()
    examples = []
    for group in images.values():
        check(set(group) == {"h", "m", "l", "hl", "hm", "ml"}, "missing prompt")
        labels, values = group["h"]["labels"], group["h"]["values"]
        check(len(set(labels)) == len(values) == 5, "unexpected categories")
        check(all(row["labels"] == labels and row["values"] == values for row in group.values()),
              "inconsistent chart")
        possible = {abs(a - b) for a, b in combinations(values, 2)}
        for role in ("hl", "hm", "ml"):
            row = group[role]
            reads = [group[k] for k in role]
            check(row["task"] == "difference" and all(r["task"] == "read" for r in reads),
                  "unexpected task")
            check(row["operand_labels"] == [r["read_label"] for r in reads]
                  == [labels[i] for i in row["indices"]], "wrong operand labels")
            a, b = row["operands"]
            check([a, b] == [r["expected"] for r in reads] == [values[i] for i in row["indices"]]
                  and a - b == row["expected"] > 0, "wrong operand values")
            direct = score(row)
            counts["direct"] += direct["status"] == "correct"
            if not all(score(r)["status"] == "correct" for r in reads):
                continue
            counts["both"] += 1
            observed = direct["observed"]
            if direct["status"] == "correct":
                outcome = "hit"
            elif type(observed) is not int or not direct["unit_correct"] or observed == a - b:
                outcome = "other"
            elif observed in possible:
                outcome = "possible"
            else:
                outcome = "outside"
                examples.append((row["case_id"], a, b, observed))
            counts[outcome] += 1
    check(counts["both"] == sum(counts[k] for k in ("hit", "possible", "outside", "other")),
          "incomplete partition")
    return counts, examples


def table(day=DAY):
    lines = ["| 新图 | 模型 | 两端都读对 /48 | 直接答对 | 错值能由其他数对得到 | 错值无法由任意数对得到 | 其他错误 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for trial in TRIALS:
        root = day / trial / "scores"
        cases = [json.loads(line) for line in (root/"transfer.jsonl").read_bytes().splitlines()]
        totals = json.loads((root/"transfer.json").read_bytes())["metrics"]["labels"]["formatted"]["correct"]
        arm, version = trial.split("-")
        for tag in ("base", arm):
            counts, _ = diagnose(cases, tag)
            check(counts["direct"] == totals[tag], "official result mismatch")
            fields = [version, "底模" if tag == "base" else "候选"]
            fields.extend(str(counts[k]) for k in ("both", "hit", "possible", "outside", "other"))
            lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
