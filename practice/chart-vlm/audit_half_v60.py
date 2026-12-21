"""Recompute the exploratory half-tick slice without changing any gate or candidate."""
from collections import Counter
from pathlib import Path
import json

DAY = Path(__file__).resolve().parent / "results/2026-12-21"
PANELS = ("contrast-v48", "mid-v50", "recall-v51", "mix-v52", "scale-v53", "final-v54",
          "replay-v57", "unit-v58", "balance-v59")


def half_results(day=DAY):
    output = []
    for trial in PANELS:
        root = day/trial/"scores"
        name = trial.split("-")[0]
        data = [json.loads(line) for line in (root/"transfer.jsonl").read_bytes().splitlines()]
        plain = [r for r in data if r["task"] == "difference" and not r["value_labels"]]
        if len(plain) != 48 or len({r["case_id"] for r in plain}) != 48:
            raise ValueError(f"Wrong panel size in {trial}")
        counts = Counter()
        for row in plain:
            high, low = row["operands"]
            if not high - low == row["expected"] > 0 or row["tick_step"] not in (10, 20):
                raise ValueError(f"Wrong endpoints or ticks in {trial}")
            base, candidate = (row["outputs"][k]["formatted"]["status"] == "correct"
                               for k in ("base", name))
            counts["lost"] += base and not candidate
            counts["base"] += base
            counts["candidate"] += candidate
            if 2 * row["expected"] == row["tick_step"]:
                counts["half"] += 1
                counts["base_half"] += base
                counts["candidate_half"] += candidate
                counts["lost_half"] += base and not candidate
        official = json.loads((root/"transfer.json").read_bytes())["metrics"]["axis"]["formatted"]
        if (official["correct"] != {"base": counts["base"], name: counts["candidate"]}
                or counts["lost"] != official["changes"]["lost"]):
            raise ValueError(f"Score drift in {trial}")
        output.append([trial, counts["half"], counts["base_half"], counts["candidate_half"],
                       counts["lost_half"], counts["lost"]])
    return output


def half_table():
    data = half_results()
    totals = [sum(column) for column in zip(*[r[1:] for r in data], strict=True)]
    lines = ["| 新图 | 半格题数 | 底模答对 | 候选答对 | 半格题改错 | 全部无标注改错 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for values in data + [["合计"] + totals]:
        lines.append("| " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(half_table())
