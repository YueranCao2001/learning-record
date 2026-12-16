"""Post-selection checks in the training domain. A common low point, three heights."""
import argparse
from collections import Counter
from pathlib import Path
import random

from build_short_contrast import V3, check, read, lines, sha

SEED = 161208
ORDER = ("below", "half", "full")


def build(folder, font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    check(sha(font) == "d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f", "font")
    (folder/"images").mkdir(parents=True, exist_ok=False)
    size, plot, bg, colors = GEOMETRY["train"]
    rows = []
    rng = random.Random(SEED)
    for chart in ("bar", "line"):
        for step in (10, 20):
            for i in range(4):
                source = SOURCES["train"][chart][i % 3]
                hi, lo = rng.sample(range(5), 2)
                base = rng.randint(1, 5)*step + [0, 1, step//2, step//2+1][i]
                gaps = (step//2-1, step//2, step)
                other = rng.sample([n for n in range(step, 7*step+1)
                                    if n not in (base, *(base+g for g in gaps))], 3)
                series = [base]*5
                for k, n in zip([k for k in range(5) if k not in (hi, lo)], other, strict=True):
                    series[k] = n
                labels = source.labels[hi], source.labels[lo]
                group = f"matched-{chart}-{step}-{i:02d}"
                text = f"请看图，{labels[0]}与{labels[1]}之间相差多少{source.unit}？"
                for tag, gap in zip(ORDER, gaps, strict=True):
                    series[hi] = base+gap
                    key = group + "-" + tag
                    image = folder/"images"/(key+".png")
                    layout = Layout(f"v3-train-{step}-axis", size, plot, step, step*8, False, step == 20, bg)
                    color = colors[i % 2]
                    render(image, chart, source, layout, series, color, font)
                    rows.append(dict(case_id=key, group=group, condition=tag, split="diagnostic", task="difference",
                                     chart_type=chart, tick_step=step, value_labels=False, color=color,
                                     image_path=f"images/{key}.png", image_sha256=sha(image),
                                     source_group=source.group, template_family=layout.family,
                                     values=series.copy(), operands=[base+gap, base], operand_labels=list(labels),
                                     target_index=hi, low_index=lo, answer_type="integer", question=text,
                                     unit=source.unit, expected=gap))
    validate(rows)
    (folder/"matched.jsonl").write_bytes(lines(rows))
    print(sha(folder/"matched.jsonl"))


def validate(rows):
    check(len(rows) == len({r["image_sha256"] for r in rows}) == len({r["case_id"] for r in rows}) == 48,
          "matched coverage")
    dev = read(V3/"data/dev/manifest.jsonl")
    check(not {r["source_group"] for r in dev} & {r["source_group"] for r in rows}, "dev overlap")
    groups = {}
    for r in rows:
        check(r["split"] == "diagnostic" and not r["value_labels"] and len(set(r["values"])) == 5, "split")
        groups.setdefault(r["group"], []).append(r)
        check(r["operands"] == [r["values"][i] for i in (r["target_index"], r["low_index"])] and
              r["expected"] == r["operands"][0]-r["operands"][1], "answer")
    check(Counter((seq[0]["chart_type"], seq[0]["tick_step"]) for seq in groups.values()) ==
          {(chart, step): 4 for chart in ("bar", "line") for step in (10, 20)}, "strata")
    for trio in groups.values():
        a = trio[0]
        step = a["tick_step"]
        check(tuple(r["condition"] for r in trio) == ORDER and
              [r["expected"] for r in trio] == [step//2-1, step//2, step], "gap")
        for b in trio[1:]:
            check(all(a[k] == b[k] for k in ("source_group", "target_index", "low_index", "question", "color",
                                              "tick_step", "operand_labels", "chart_type")) and
                  [i for i, (u, v) in enumerate(zip(a["values"], b["values"], strict=True)) if u != v]
                  == [a["target_index"]], "mismatched pair")
    return groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--font", type=Path, required=True)
    args = cli.parse_args()
    build(args.out, args.font)
