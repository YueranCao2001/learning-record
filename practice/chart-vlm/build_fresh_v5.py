"""Freeze a new chart holdout with the v4 sampler and an independent v5 setting."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import random

import PIL
from PIL import Image, ImageColor

import build_fresh_v4 as v4
from build_difference_v2 import digest, write_rows
from build_difference_v3 import designs
from build_release_data import Layout, Source, TEXT, render
from score_dev import evaluate, read_cases
from score_difference_v2 import group_cases
from verify_data_v3 import FIELDS, ROOT, archived, check_pairs, require

SEED = 121671
SIZE, PLOT = (812, 516), (110, 130, 760, 426)
PALETTE, BACKGROUND = ("#206855", "#71428D"), "#FCFAF6"
SOURCES = {
    "bar": (
        Source("v5-charms", "各款挂饰的出货量", "个", ("纸鹤", "松果", "灯笼", "铃铛", "云朵")),
        Source("v5-photos", "各类照片的冲印数量", "张", ("晨雾", "夜航", "长桥", "沙丘", "灯塔")),
        Source("v5-samples", "各类试吃品的领取量", "份", ("酥饼", "年糕", "蛋卷", "糯米糍", "山楂糕")),
    ),
    "line": (
        Source("v5-ferry", "沿线各码头的登船人数", "人", ("杉木港", "平湖口", "映月湾", "长风渡", "枫林埠")),
        Source("v5-parcels", "各班次寄出的快递量", "件", ("甲班次", "乙班次", "丙班次", "丁班次", "戊班次")),
        Source("v5-packs", "各时段的礼品装盒量", "盒", ("八点整", "九点整", "十点整", "十一点整", "十二点整")),
    ),
}
PROMPTS = {
    "difference": "根据图中的数据，{high}比{low}多出多少{unit}？",
    "read": "根据图中的数据，{high}的数量是多少{unit}？",
    "highest": "图中数值最高的是哪一项？请给出横轴上的原名。",
}
DAY = ROOT / "results/2026-12-16"
V4 = DAY / "fresh-v4"
PREVIOUS = V4 / "input-freeze.json"
PREVIOUS_SHA = "deb1b41a9f5a429696489c972a9e2efaf33f6a85996e52be3e6ed7748cd0615b"


def prior():
    require(digest(PREVIOUS) == PREVIOUS_SHA, "v4 freeze changed")
    return json.loads(PREVIOUS.read_bytes())


def isolation(rows, extra=()):
    """Check a complete v5 panel against prior data and optionally more training rows."""
    rows = list(rows)
    require(len(rows) == len({r["case_id"] for r in rows}) == 80, "incomplete panel")
    keys, _ = archived()
    pools = (*v4.SOURCES.values(), *(p for s in v4.v3.SOURCES.values() for p in s.values()))
    sources = [*v4.GAP, *v4.POINT, *v4.TRAIN, *(s for p in pools for s in p)]
    keys["title"].update(s.title for s in sources)
    keys["label"].update(x for s in sources for x in s.labels)
    keys["values"] = v4.legacy_series()
    history = prior()["isolation"]
    files = dict(history["manifests_sha256"])
    for path in (V4 / "data/holdout/manifest.jsonl", V4 / "data/holdout/probes.jsonl",
                 DAY / "response-v4/data/manifest.jsonl", DAY / "response-v4/neighbour/manifest.jsonl"):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    old, receipts = v4.derived_history(keys["image_sha256"])
    require(history["derived_receipts_sha256"] == receipts, "derived history changed")
    for rel, checksum in files.items():
        path = ROOT / rel
        require(digest(path) == checksum, f"history changed: {rel}")
        old.extend(read_cases(path).values())
    from train_follow_v4 import samples
    old.extend(samples("names"))
    old.extend(extra)
    for field in FIELDS:
        keys[field].update(r[field] for r in old if field in r)
    keys["values"].update(tuple(r["values"]) for r in old if "values" in r)
    keys["title"].update(r["title"] for r in old if "title" in r)
    keys["label"].update(x for r in old for x in r.get("labels", ()))
    keys["label"].update(r["read_label"] for r in old if "read_label" in r)
    keys["label"].update(x for r in old for x in r.get("operand_labels", ()))
    new_sources = [s for pool in SOURCES.values() for s in pool]
    new = {field: {r[field] for r in rows} for field in FIELDS}
    new.update(title={s.title for s in new_sources}, label={x for s in new_sources for x in s.labels},
               values={tuple(r["values"]) for r in rows if "values" in r})
    require(len(new["values"]) == 36, "series repeated outside palette pairs")
    for seq in new["values"]:
        require(not all(x % 10 == 0 and x <= 70 for x in seq)
                and not all(x % 20 == 0 for x in seq), "legacy tick series")
    overlap = {k: len(v & keys[k]) for k, v in new.items()}
    require(not any(overlap.values()), f"overlap: {overlap}")
    return dict(manifests_sha256=files, derived_receipts_sha256=receipts, rows=len(old),
                unique={k: len(v) for k, v in keys.items()}, intersections=overlap)


def fixtures():
    """Fix the pair order, gap strata, task mix and label balance before rendering."""
    rng = random.Random(SEED)
    counts = Counter()
    for i, (task, chart, kind, labelled, position, step) in enumerate(designs("holdout"), 1):
        source = SOURCES[chart][counts[chart] % len(SOURCES[chart])]
        counts[chart] += 1
        family = f"v5-holdout-{step}-{'labels' if labelled else 'axis'}"
        layout = Layout(family, SIZE, PLOT, step, 8 * step, labelled, step == 20, BACKGROUND)
        a, b, targets = v4.sample(rng, task, chart, kind, position, step)
        pair = f"v5-holdout-{i:02d}"
        labels = [source.labels[j] for j in targets]
        for suffix, values in (("a", a), ("b", b)):
            key = f"{pair}-{suffix}"
            common = dict(split="holdout", pair_kind=kind, chart_type=chart, template_family=family,
                          source_group=source.group, tick_step=step, value_labels=labelled, position=position,
                          image_path=f"images/{key}.png")
            row = dict(common, case_id=key, pair_id=pair, task=task, values=values,
                       color=PALETTE[int(kind == "palette_change" and suffix == "b")],
                       question=PROMPTS[task].format(high=labels[0], low=labels[-1], unit=source.unit),
                       answer_type="integer", unit=source.unit)
            probes = []
            if task == "highest":
                row.update(answer_type="label", unit=None, expected=source.labels[values.index(max(values))])
            elif task == "read":
                row.update(read_label=labels[0], expected=values[targets[0]])
            else:
                operands = [values[j] for j in targets]
                row.update(operand_labels=labels, operands=operands, expected=operands[0] - operands[1])
                for role, label, value in zip(("high", "low"), labels, operands, strict=True):
                    probes.append(dict(common, case_id=f"{key}-{role}", pair_id=f"{pair}-{role}",
                                       task="read", read_label=label, answer_type="integer",
                                       question=PROMPTS["read"].format(high=label, unit=source.unit),
                                       unit=source.unit, expected=value))
            yield source, layout, row, probes


def build(folder, font):
    (folder / "images").mkdir(parents=True)
    rows, probes = [], []
    for source, layout, row, aux in fixtures():
        path = folder / row["image_path"]
        render(path, row["chart_type"], source, layout, row["values"], row["color"], font)
        image = digest(path)
        rows.append(dict(row, image_sha256=image))
        probes.extend(dict(p, image_sha256=image) for p in aux)
    for name, records in (("manifest", rows), ("probes", probes), ("combined", rows + probes)):
        write_rows(folder / f"{name}.jsonl", records)


def check_pixels(path, row, source):
    left, top, right, bottom = PLOT
    ink, color = ImageColor.getrgb(TEXT), ImageColor.getrgb(row["color"])
    step = row["tick_step"]
    values = dict(zip(source.labels, row["values"], strict=True))
    require(len(set(values.values())) == 5, "non-unique quantity")
    with Image.open(path) as image:
        require(image.size == SIZE and image.getpixel((0, 0)) == ImageColor.getrgb(BACKGROUND), "layout")
        for i, value in enumerate(values.values()):
            require(step < value < 7 * step and value % step, "out-of-band point")
            require((value % step == step//2) == (row["position"] == "midpoint"), "point position")
            x = left + round((i + .5) * (right - left) / 5)
            y = bottom - round(value * ((bottom - top) / (8 * step)))
            labelled = any(image.getpixel((x+dx, y+dy)) == ink
                           for dy in range(-25, -6) for dx in range(-18, 19))
            require(labelled == row["value_labels"], "label flag")
            if row["chart_type"] == "bar":
                require(image.getpixel((x, y)) == color and image.getpixel((x, y-1)) != color, "bar top")
            else:
                require(all((image.getpixel((x, y+j)) == color) == (abs(j) <= 6)
                            for j in range(-7, 8)), "marker")
    if row["task"] == "difference":
        high, low = (values[label] for label in row["operand_labels"])
        require(high > low and [high, low] == row["operands"], "operands")
        expected = high - low
    elif row["task"] == "read":
        expected = values[row["read_label"]]
    else:
        expected = max(values, key=values.get)
    require(row["expected"] == expected, "reference")


def audit(folder):
    cases, probes = (read_cases(folder / name) for name in ("manifest.jsonl", "probes.jsonl"))
    require((folder / "combined.jsonl").read_bytes() ==
            (folder / "manifest.jsonl").read_bytes() + (folder / "probes.jsonl").read_bytes(), "merge")
    split, groups = group_cases(cases, probes)
    require(split == "holdout", "split")
    check_pairs(cases)
    evaluate(probes, {key: {"output": ""} for key in probes})
    counts = Counter()
    for source, _, expected, aux in fixtures():
        key = expected["case_id"]
        path = folder / expected["image_path"]
        image = digest(path)
        require(cases[key] == dict(expected, image_sha256=image), f"case drift: {key}")
        for probe in aux:
            require(probes[probe["case_id"]] == dict(probe, image_sha256=image), f"probe drift: {key}")
        row = cases[key]
        check_pixels(path, row, source)
        if row["task"] == "difference":
            counts[row["value_labels"], v4.gap(row["expected"], row["tick_step"])] += 1
    strata = {}
    for status, name in ((False, "axis_only"), (True, "annotated")):
        strata[name] = {k: counts[status, k] for k in ("short", "equal", "long")}
        require(strata[name] == {"short": 3, "equal": 2, "long": 3}, "gap strata")
    return dict(group_counts={k: len(v) for k, v in groups.items()}, gap_counts=strata,
                points_checked=5*len(cases), isolation=isolation((cases | probes).values()))


def freeze(output, font):
    v4_info = prior()
    require(digest(font) == v4_info["font_sha256"], "font")
    for path, checksum in v4_info["sources_sha256"].items():
        require(digest(ROOT / path) == checksum, f"v4 generator changed: {path}")
    output.mkdir(parents=True, exist_ok=False)
    trees = []
    for name in ("data", "rebuild"):
        folder = output / name / "holdout"
        build(folder, font)
        trees.append({p.relative_to(folder).as_posix(): digest(p)
                      for p in sorted(folder.rglob("*")) if p.is_file()})
    require(len(trees[0]) == 51 and trees[0] == trees[1], "render mismatch")
    scripts = [*v4_info["sources_sha256"], "train_follow_v4.py", "build_balanced_v4.py",
               "check_neighbour_v4.py", PREVIOUS.relative_to(ROOT).as_posix(), Path(__file__).name]
    result = dict(scope="Fresh synthetic v5 holdout. Sealed until the final candidate is frozen.",
                  seed=SEED, python=platform.python_version(), pillow=PIL.__version__, font_sha256=digest(font),
                  sources_sha256={s: digest(ROOT / s) for s in scripts}, files_sha256=trees[0],
                  rebuild_identical_files=len(trees[0]), **audit(output / "data/holdout"))
    path = output / "input-freeze.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    print(path, digest(path), result["gap_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.output, args.font)
