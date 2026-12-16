"""Render paired, training-source transfer checks. These are not release inputs."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import re

from build_short_contrast import P, V3, check, lines, read, sha

DAY = P / "results/2026-12-16"
# Source, zero-based high and low positions, tick step and values from left to right.
# The available source-position combinations are not uniformly distributed.
SCENES = (
    ("v3-bags", 2, 1, 10, (14, 45, 49, 32, 24)),
    ("v3-bags", 4, 0, 20, (30, 115, 83, 22, 50)),
    ("v3-cloth", 0, 3, 10, (60, 30, 11, 20, 43)),
    ("v3-cloth", 4, 3, 20, (85, 107, 130, 42, 51)),
    ("v3-prints", 0, 4, 10, (30, 41, 67, 54, 20)),
    ("v3-prints", 3, 0, 20, (70, 40, 20, 100, 60)),
    ("v3-journey", 4, 0, 10, (25, 10, 31, 39, 55)),
    ("v3-shift", 0, 3, 20, (62, 101, 31, 52, 145)),
    ("v3-shift", 4, 0, 10, (20, 25, 49, 63, 30)),
    ("v3-shift", 4, 1, 20, (104, 55, 138, 20, 75)),
    ("v3-tasting", 2, 4, 20, (82, 47, 115, 133, 35)),
    ("v3-tasting", 4, 2, 10, (13, 61, 32, 50, 38)),
)
MAIN = "请算出图中「{}」比「{}」多出的数量，单位为{}。"
POINT = "请读取图中「{}」这一项的数值，单位为{}。"
FILES = ("manifest.jsonl", "probes.jsonl", "combined.jsonl")


def history():
    """Fixed historical input files only. Do not use any model predictions."""
    dec = P / "results"
    folders = [
        dec / "2026-12-08/open-baseline", dec / "2026-12-09/annotation-audit",
        dec / "2026-12-10/offgrid-difference", V3.parent / "diagnosis/inputs",
        V3.parent / "v3-points/data", DAY / "response-v4/data", DAY / "response-v4/neighbour",
        DAY / "motion-v5/data", DAY / "fresh-v4/data/holdout", DAY / "fresh-v5/data/holdout",
    ]
    for v in ("v2", "v3", "v3-gap"):
        for split in (("train", "fresh") if v == "v3-gap" else ("train", "dev", "holdout")):
            folders.append(V3.parent / v / "data" / split)
    files = [d / FILES[0] for d in folders]
    files += [d / FILES[1] for d in folders if d.name in ("dev", "fresh", "holdout", "data")
              and (d / FILES[1]).exists()]
    files += [V3.parent / v / "data/train" / (arm + "-aux.jsonl")
              for v in ("v3", "v3-gap") for arm in ("control", "operands")]
    files += [DAY / "contrast/data" / (pool + ".jsonl")
              for pool in ("below", "boundary", "halves", "uniform")]
    files += [DAY / "trio/data/matched.jsonl"]
    check(len(files) == 35, "incomplete input inventory")
    return files


def catalog():
    # Recover source metadata without requiring Pillow for a text-only replay.
    labels, info = {}, {}
    for path in (V3 / "data/train/manifest.jsonl", DAY / "contrast/data/below.jsonl"):
        for r in read(path):
            if r["task"] != "difference":
                continue
            name = r["source_group"]
            info[name] = r["chart_type"], r["unit"]
            target = labels.setdefault(name, [None] * 5)
            for value, label in zip(r["operands"], r["operand_labels"], strict=True):
                idx = r["values"].index(value)
                check(target[idx] in (None, label), "inconsistent label")
                target[idx] = label
    check(len(info) == 6 and all(None not in names for names in labels.values()), "source coverage")
    return {group: (*meta, labels[group]) for group, meta in info.items()}


def design():
    sources = catalog()
    main, probes = [], []
    for i, (source, hi, lo, step, series) in enumerate(SCENES, 1):
        chart, unit, labels = sources[source]
        pair = f"transfer-v6-{i:02d}"
        gap = series[hi] - series[lo]
        check(len(set(series)) == 5 and 0 < min(series) < max(series) < step*8 and gap > 0, "series")
        gap_kind = "short" if gap < step else "equal" if gap == step else "long"
        for suffix, marked in (("a", False), ("b", True)):
            key = pair + "-" + suffix
            shared = dict(split="diagnostic", pair_kind="annotation_change", chart_type=chart,
                          template_family=f"v3-train-{step}-{'labels' if marked else 'axis'}",
                          source_group=source, tick_step=step, value_labels=marked, gap_kind=gap_kind,
                          image_path=f"images/{key}.png", answer_type="integer", unit=unit)
            main.append(dict(**shared, case_id=key, pair_id=pair, task="difference",
                             question=MAIN.format(labels[hi], labels[lo], unit), values=list(series),
                             indices=[hi, lo], operand_labels=[labels[hi], labels[lo]],
                             operands=[series[hi], series[lo]], expected=gap,
                             color=("#184F79", "#913D26")[(i - 1) // 2 % 2]))
            for role, pos in (("high", hi), ("low", lo)):
                probes.append(dict(**shared, case_id=key + "-" + role, pair_id=pair + "-" + role,
                                   task="read", question=POINT.format(labels[pos], unit),
                                   read_label=labels[pos], expected=series[pos]))
    return main, probes


def rank_order(row):
    return tuple(sorted(range(5), key=row["values"].__getitem__))


def verify(main, probes):
    expected, extra = design()
    check(len(main) == 24 and len(probes) == 48, "expected 24 main and 48 probes")
    images = {r["image_path"]: r["image_sha256"] for r in main}
    check(len(set(images.values())) == 24 and all(re.fullmatch("[0-9a-f]{64}", x) for x in images.values()),
          "image digests")
    for r, ref in zip(main + probes, expected + extra, strict=True):
        check(lines([r]) == lines([dict(**ref, image_sha256=images[ref["image_path"]])]), "input drift")
    cells = Counter((r["chart_type"], r["tick_step"], r["gap_kind"], r["value_labels"]) for r in main)
    check(cells == {k: 1 for k in product(("bar", "line"), (10, 20), ("short", "equal", "long"),
                                         (False, True))}, "incomplete crossing")
    files = history()
    previous = [r for f in files for r in read(f)]
    for field in ("question", "image_sha256", "values"):
        old = {str(r[field]) for r in previous if field in r}
        check(not old.intersection(str(r[field]) for r in main + probes if field in r), "seen " + field)
    groups = {r["source_group"] for r in main}
    old = [r for r in previous if r.get("source_group") in groups and len(r.get("values", [])) == 5]
    seen = {(r["source_group"], *r["operand_labels"]) for r in old
            if r.get("split") == "train" and r.get("task") == "difference"}
    pairs = {(r["source_group"], *r["operand_labels"]) for r in main}
    check(len(pairs) == 12 and not seen.intersection(pairs), "seen training operand pair")
    orders = {(r["chart_type"], rank_order(r)) for r in main}
    check(len({rank_order(r) for r in main}) == 12 and
          not orders.intersection((r["chart_type"], rank_order(r)) for r in old), "seen chart order")
    return dict(scope="Training-source development diagnostic only. No selection or release decision.",
                scenes=12, main=len(main), probes=len(probes), scene_counts=Counter(r["source_group"] for r in main[::2]),
                gap_counts=Counter(r["gap_kind"] for r in main), novel_source_pairs=len(pairs),
                novel_chart_orders=len(orders), history={f.relative_to(P).as_posix(): sha(f) for f in files})


def generate(folder, font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size, plot, bg, palette = GEOMETRY["train"]
    sources = {src.group: src for pool in SOURCES["train"].values() for src in pool}
    (folder / "images").mkdir(parents=True, exist_ok=False)
    main, probes = design()
    for r in main:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]] == r["operand_labels"] and r["unit"] == src.unit
              and r["color"] in palette, "renderer mismatch")
        step = r["tick_step"]
        layout = Layout(r["template_family"], size, plot, step, 8*step, r["value_labels"], step == 20, bg)
        render(folder / r["image_path"], r["chart_type"], src, layout, r["values"], r["color"], font)
    for r in main + probes:
        r["image_sha256"] = sha(folder / r["image_path"])
    audit = verify(main, probes)
    for filename, rows in zip(FILES, (main, probes, main + probes), strict=True):
        (folder / filename).write_bytes(lines(rows))
    audit.update(pillow=PIL.__version__, font=sha(font), script=sha(Path(__file__)),
                 renderer=sha(P / "build_release_data.py"), sources=sha(P / "build_difference_v3.py"),
                 hashes={f: sha(folder / f) for f in FILES})
    (folder / "audit.json").write_bytes((json.dumps(audit, ensure_ascii=False, indent=1) + "\n").encode())
    return audit


def replay(folder):
    main, probes, combined = [read(folder / f) for f in FILES]
    check(combined == main + probes, "combined order")
    audit = json.loads((folder / "audit.json").read_bytes())
    actual = verify(main, probes)
    actual.update(script=sha(Path(__file__)), renderer=sha(P / "build_release_data.py"),
                  sources=sha(P / "build_difference_v3.py"), hashes={f: sha(folder / f) for f in FILES})
    check(all(audit[k] == v for k, v in actual.items()), "audit changed")
    if (folder / "images").exists():
        check(all(sha(folder / r["image_path"]) == r["image_sha256"] for r in main), "render changed")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(), "use a new output directory")
        for part in ("data", "rebuild"):
            generate(args.root / part, args.font)
        check(replay(args.root / "data") == replay(args.root / "rebuild"), "render mismatch")
    print(replay(args.root / "data")["hashes"])
