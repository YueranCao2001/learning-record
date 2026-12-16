"""Rebuild short-gap training inputs using only the original training sources."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

P = Path(__file__).resolve().parent
V3 = P / "results/2026-12-14/v3"
SEED = 121608
POOLS = ("uniform", "boundary", "below", "halves")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    for row in rows)


def read(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def gap_for(pool, step, index):
    check(pool in POOLS and step in (10, 20) and 0 <= index < 36, "gap specification")
    if pool == "uniform":
        return 1 + index % 18
    if pool == "boundary":
        # For each stratum, 3 replicates per multiple and offset.
        return step * (1 + index % 4) // 2 + ((index // 4) % 3 - 1)
    if pool == "halves":
        # Pair a narrow shortfall with exact one- and two-tick controls in each chart type.
        return (step // 2 - 1, step, step // 2 - 1, 2 * step)[index % 4]
    # Focus on the short side of a half-step rounding boundary.
    return step * (1, 1, 2)[index % 3] // 2 - 1


def build(dest, font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    check(sha(font) == "d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f", "font")
    train = read(V3 / "data/train/manifest.jsonl")
    dev = read(V3 / "data/dev/manifest.jsonl") + read(V3 / "data/dev/probes.jsonl")
    source = {s.group: s for ss in SOURCES["train"].values() for s in ss}
    size, plot, bg, colors = GEOMETRY["train"]
    (dest / "images").mkdir(parents=True, exist_ok=False)

    def draw(row):
        step = row["tick_step"]
        layout = Layout(row["template_family"], size, plot, step, step*8,
                        row["value_labels"], step == 20, bg)
        path = dest / row["image_path"]
        render(path, row["chart_type"], source[row["source_group"]], layout, row["values"], row["color"], font)
        return sha(path)

    replay = [r for r in train if r["task"] == "read" or
              (r["task"] == "difference" and r["value_labels"])]
    check(len(replay) == 56 and all(draw(r) == r["image_sha256"] for r in replay), "anchor drift")
    info = dict(pillow=PIL.__version__, font=sha(font), seed=SEED, replay=56, pools={})
    for pool in POOLS:
        rows = []
        for ci, chart in enumerate(("bar", "line")):
            for step in (10, 20):
                for i in range(36):
                    rng = random.Random(SEED + ci * 1000 + step * 10 + i)
                    s = SOURCES["train"][chart][(i // 3 + i) % 3]
                    high, low = rng.sample(range(5), 2)
                    gap = gap_for(pool, step, i)
                    lo = rng.randrange(step, 5 * step + step // 2)
                    hi = lo + gap
                    # Keep non-queried values identical across treatments.
                    forbidden = {lo} | {lo + gap_for(q, step, i) for q in POOLS}
                    ys = iter(rng.sample([n for n in range(step, 7*step+1) if n not in forbidden], 3))
                    values = [hi if j == high else lo if j == low else next(ys) for j in range(5)]
                    check(len(set(values)) == 5 and 0 < min(values) <= max(values) < step*8, "series")
                    key = f"short-{chart}-{step}-{i:02d}"
                    labels = [s.labels[high], s.labels[low]]
                    q = ("读图计算，{}比{}多多少{}？", "请问图上{}与{}相差多少{}？")[i % 2]
                    row = dict(split="train", case_id=key, chart_type=chart, tick_step=step, value_labels=False,
                               source_group=s.group, template_family=f"v3-train-{step}-axis", task="difference",
                               values=values, color=colors[i // 2 % 2], operand_labels=labels, operands=[hi, lo],
                               question=q.format(*labels, s.unit), unit=s.unit, expected=gap, answer_type="integer",
                               image_path=f"images/{pool}-{key}.png")
                    row["image_sha256"] = draw(row)
                    rows.append(row)
        manifest = rows + replay
        for field in ("case_id", "question", "source_group", "image_sha256", "template_family"):
            check(not {r[field] for r in manifest} & {r[field] for r in dev}, "dev collision: " + field)
        check(not {tuple(r["values"]) for r in rows} & {tuple(r["values"]) for r in dev if "values" in r}, "dev series")
        check(len({r["image_sha256"] for r in manifest}) == len(manifest) == 200, "duplicate images")
        path = dest / (pool + ".jsonl")
        path.write_bytes(lines(manifest))
        info["pools"][pool] = dict(sha256=sha(path), n=len(manifest),
                                   counts=dict(sorted(Counter(r["expected"] for r in rows).items())))
    (dest / "data.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8", newline="\n")
    print(sha(dest / "data.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    cli = parser.parse_args()
    build(cli.out, cli.font)
