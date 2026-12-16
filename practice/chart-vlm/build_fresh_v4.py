"""Freeze a fresh stratified chart holdout with two independent, byte-identical renders."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import random

import PIL
from PIL import Image, ImageColor

import build_difference_v2 as v2
import build_difference_v3 as v3
from build_gap_dev import SOURCES as GAP
from build_point_dev import SOURCES as POINT
from build_point_train import SOURCES as TRAIN
from build_release_data import Layout, Source, TEXT, render
from score_dev import evaluate, read_cases
from score_difference_v2 import group_cases
from verify_data_v3 import FIELDS, PINNED, ROOT, archived, check_pairs, require

# First seed 121641 repeated an ordered series across pairs 01 and 24.
SEED = 121642
SIZE, PLOT = (804, 520), (108, 132, 748, 428)
PALETTE = ("#285B77", "#863854")
SOURCES = {
    "bar": (
        Source("v4-badges", "各款徽章的售出量", "个", ("海马", "水母", "海星", "海豚", "海龟")),
        Source("v4-tickets", "各展馆的门票销出量", "张", ("陶艺馆", "皮影馆", "剪纸馆", "刺绣馆", "漆器馆")),
        Source("v4-lunch", "各类餐点的配送量", "份", ("牛肉饭", "拌面", "水饺", "蒸鱼饭", "炒面")),
    ),
    "line": (
        Source("v4-stops", "观光车沿途各站上车人数", "人", ("石溪", "竹坞", "荷田", "紫峰", "枣园")),
        Source("v4-lots", "各批次出库的服装数量", "件", ("六批", "七批", "八批", "九批", "十批")),
        Source("v4-orders", "糕点铺各时段的订单量", "盒", ("九点一刻", "十点一刻", "十一点一刻", "十二点一刻", "十三点一刻")),
    ),
}
PROMPTS = {
    "difference": "看图回答，{high}的数量比{low}多多少{unit}？",
    "read": "从图中读数，{high}有多少{unit}？",
    "highest": "哪项的数值最大？请写出图中对应的横轴名称。",
}
# Ordered as (original, changed), except that palette pairs repeat the same values.
STRATA = {
    ("bar", "value_change"): ("equal", "long"),
    ("bar", "palette_change"): ("short", "short"),
    ("line", "value_change"): ("short", "equal"),
    ("line", "palette_change"): ("long", "long"),
}


def gap(value, step):
    return "short" if value < step else "equal" if value == step else "long"


def sample(rng, task, chart, kind, position, step):
    """Rejection sample only on the requested gap strata. Preserve the v3 point sampler."""
    for _ in range(20000):
        a, b, targets, _ = v3.make_values(rng, task, position, step)
        if kind == "palette_change":
            b = a
        if task == "difference":
            high, low = targets
            if tuple(gap(v[high] - v[low], step) for v in (a, b)) != STRATA[chart, kind]:
                continue
        return a, b, targets
    raise ValueError("failed to sample gap stratum")


def build(folder, font):
    (folder / "images").mkdir(parents=True)
    rng = random.Random(SEED)
    counts, rows, probes = Counter(), [], []
    for n, (task, chart, kind, labelled, mode, step) in enumerate(v3.designs("holdout"), 1):
        source = SOURCES[chart][counts[chart] % len(SOURCES[chart])]
        counts[chart] += 1
        family = f"v4-holdout-{step}-{'labels' if labelled else 'axis'}"
        layout = Layout(family, SIZE, PLOT, step, 8 * step, labelled, step == 20, "#FAFBF5")
        a, b, targets = sample(rng, task, chart, kind, mode, step)
        labels = [source.labels[i] for i in targets]
        pair = f"v4-holdout-{n:02d}"
        question = PROMPTS[task].format(high=labels[0], low=labels[-1], unit=source.unit)
        for suffix, values in (("a", a), ("b", b)):
            key = f"{pair}-{suffix}"
            path = f"images/{key}.png"
            color = PALETTE[int(kind == "palette_change" and suffix == "b")]
            render(folder / path, chart, source, layout, values, color, font)
            common = dict(split="holdout", pair_kind=kind, chart_type=chart, template_family=family,
                          source_group=source.group, tick_step=step, value_labels=labelled, position=mode,
                          image_path=path, image_sha256=v2.digest(folder / path))
            row = dict(common, case_id=key, pair_id=pair, task=task, question=question,
                       answer_type="integer", unit=source.unit, values=values, color=color)
            if task == "highest":
                row.update(answer_type="label", unit=None, expected=source.labels[values.index(max(values))])
            elif task == "read":
                row.update(read_label=labels[0], expected=values[targets[0]])
            else:
                high, low = (values[i] for i in targets)
                row.update(operands=[high, low], operand_labels=labels, expected=high - low)
                for role, i in zip(("high", "low"), targets, strict=True):
                    label = source.labels[i]
                    probes.append(dict(common, case_id=f"{key}-{role}", pair_id=f"{pair}-{role}",
                                       task="read", read_label=label, answer_type="integer",
                                       question=PROMPTS["read"].format(high=label, unit=source.unit),
                                       unit=source.unit, expected=values[i]))
            rows.append(row)
    for name, items in (("manifest", rows), ("probes", probes), ("combined", rows + probes)):
        v2.write_rows(folder / f"{name}.jsonl", items)


def legacy_series():
    # Early release, confirmation and annotation figures use multiples of 10 up to 70,
    # or multiples of 20 up to 140. Neither can match a v4 series (off-grid bands 1..6).
    from build_dev import PAIRS
    series = {tuple(values) for p in PAIRS for values in (p.values, p.changed_values) if values}
    offgrid = ROOT / "results/2026-12-10/offgrid-difference/data-receipt.json"
    series.update(tuple(r["values"]) for r in json.loads(offgrid.read_bytes())["scenario_details"])
    # v2 did not store the five values. Replay its fixed seeds in original pair order.
    for split, seed in v2.SEEDS.items():
        rng = random.Random(seed)
        for _, kind, task, mode, step in v2.designs(split):
            a, b, _, _ = v2.pair_values(rng, task, mode, step)
            series.add(tuple(a))
            if kind == "value_change":
                series.add(tuple(b))
    return series


def derived_history(image_keys):
    """Reconstruct Dec 15 shifts and include hashes for the image-only interventions."""
    import build_offset
    root = ROOT / "results/2026-12-15"
    paths = ("unit-shift/inputs.json", "offset/inputs.json", "ticks/images.json",
             "context/images.json", "scale/scale.json", "operand-labels/data/labels.json")
    _, offset, ticks, context, scale, labels = (json.loads((root / p).read_bytes()) for p in paths)
    for item in ticks["images"]:
        image_keys.update(item["sha256"].values())
    for item in context["scenes"].values():
        image_keys.update(item.values())
    for item in scale["modes"].values():
        image_keys.update(item["hashes"].values())
    for item in labels["images"].values():
        image_keys.update(item[k] for k in ("target", "fixed", "both", "other"))
    rows = [r for table in build_offset.prepare()[2].values() for r in table.values()]
    rows.extend(build_offset.build(saved=offset)[2].values())
    return rows, {name: v2.digest(root / name) for name in paths}


def isolation(rows, extra=()):
    keys, _ = archived()
    old = [*GAP, *POINT, *TRAIN, *(s for pools in v3.SOURCES.values() for pool in pools.values() for s in pool)]
    keys["label"].update(label for s in old for label in s.labels)
    keys["title"].update(s.title for s in old)
    keys["values"] = legacy_series()
    paths = []
    for name in ("08", "09", "10", "14", "16/contrast", "16/trio"):
        for path in (ROOT / "results" / ("2026-12-" + name)).rglob("*.jsonl"):
            if "data" in path.relative_to(ROOT).parts or path.name.endswith(("manifest.jsonl", "probes.jsonl")):
                paths.append(path)
    history = [r for path in paths for r in read_cases(path).values()]
    require(len(paths) == 39 and len(history) == 2672, "incomplete historical manifests")
    derived, receipts = derived_history(keys["image_sha256"])
    previous = history + derived + list(extra)
    for field in FIELDS:
        keys[field].update(r[field] for r in previous if field in r)
    keys["values"].update(tuple(r["values"]) for r in previous if "values" in r)
    sources = [s for pool in SOURCES.values() for s in pool]
    new = {f: {r[f] for r in rows} for f in FIELDS}
    new.update(title={s.title for s in sources}, label={x for s in sources for x in s.labels},
               values={tuple(r["values"]) for r in rows if "values" in r})
    require(len(new["values"]) == 36, "series repeated outside palette pairs")
    for seq in new["values"]:
        require(not all(x % 10 == 0 and x <= 70 for x in seq)
                and not all(x % 20 == 0 for x in seq), "legacy tick series")
    overlap = {k: len(values & keys[k]) for k, values in new.items()}
    require(not any(overlap.values()), f"overlap: {overlap}")
    return dict(manifests_sha256={q.relative_to(ROOT).as_posix(): v2.digest(q) for q in sorted(paths)},
                derived_receipts_sha256=receipts, rows=len(previous),
                unique={k: len(v) for k, v in keys.items()}, intersections=overlap)


def audit_chart(folder, row, source):
    key, step = row["case_id"], row["tick_step"]
    series = dict(zip(source.labels, row["values"], strict=True))
    require(len(set(series.values())) == 5 and step in (10, 20), key)
    path = folder / row["image_path"]
    require(row["image_path"] == f"images/{key}.png" and v2.digest(path) == row["image_sha256"], key)
    left, top, right, bottom = PLOT
    ink, color = ImageColor.getrgb(TEXT), ImageColor.getrgb(row["color"])
    with Image.open(path) as image:
        require(image.size == SIZE, key)
        for i, value in enumerate(series.values()):
            require(type(value) is int and step < value < 7*step and value % step, key)
            require((value % step == step//2) == (row["position"] == "midpoint"), key)
            x = left + round((i + .5) * (right - left) / 5)
            y = bottom - round(value * ((bottom - top) / (8 * step)))
            labelled = any(image.getpixel((x + dx, y + dy)) == ink
                           for dy in range(-25, -6) for dx in range(-18, 19))
            require(labelled == row["value_labels"], key)
            if row["chart_type"] == "bar":
                require(image.getpixel((x, y)) == color and image.getpixel((x, y - 1)) != color, key)
            else:
                require(all((image.getpixel((x, y + j)) == color) == (abs(j) <= 6)
                            for j in range(-7, 8)), key)
    task = row["task"]
    high, low = "", ""
    if task == "difference":
        high, low = row["operand_labels"]
        require(row["operands"] == [series[high], series[low]], key)
        answer = series[high] - series[low]
    elif task == "read":
        high = row["read_label"]
        answer = series[high]
    else:
        answer = max(series, key=series.get)
    require(row["expected"] == answer and row["unit"] == (None if task == "highest" else source.unit), key)
    require(row["question"] == PROMPTS[task].format(high=high, low=low, unit=source.unit), key)


def audit(folder):
    cases, probes = (read_cases(folder / name) for name in ("manifest.jsonl", "probes.jsonl"))
    require((folder / "combined.jsonl").read_bytes() ==
            (folder / "manifest.jsonl").read_bytes() + (folder / "probes.jsonl").read_bytes(), "merge")
    split, groups = group_cases(cases, probes)
    require(split == "holdout", "wrong split")
    check_pairs(cases)
    evaluate(probes, {k: {"output": ""} for k in probes})
    for key, p in probes.items():
        parent, role = key.rsplit("-", 1)
        label = cases[parent]["operand_labels"][int(role == "low")]
        require(p["read_label"] == label and p["question"] == PROMPTS["read"].format(high=label, unit=p["unit"]), key)
    sources = {s.group: s for pool in SOURCES.values() for s in pool}
    table = Counter()
    for i, design in enumerate(v3.designs("holdout"), 1):
        for suffix in ("a", "b"):
            row = cases[f"v4-holdout-{i:02d}-{suffix}"]
            require(tuple(row[k] for k in ("task", "chart_type", "pair_kind", "value_labels",
                                            "position", "tick_step")) == design, "unbalanced design")
            source = sources[row["source_group"]]
            require(source in SOURCES[row["chart_type"]], "source")
            audit_chart(folder, row, source)
            if row["task"] == "difference":
                table[row["value_labels"], gap(row["expected"], row["tick_step"])] += 1
    strata = {}
    for flag in (False, True):
        counts = {g: table[flag, g] for g in ("short", "equal", "long")}
        require(counts == {"short": 3, "equal": 2, "long": 3}, "unbalanced gap strata")
        strata["annotated" if flag else "axis_only"] = counts
    return dict(group_counts={k: len(v) for k, v in groups.items()}, gap_counts=strata,
                points_checked=5 * len(cases), isolation=isolation(list((cases | probes).values())))


def freeze(output, font):
    pinned = json.loads((ROOT / "results/2026-12-14/v3/input-freeze.json").read_bytes())
    require(v2.digest(font) == json.loads((ROOT / "results/2026-12-14/v3/data/data-receipt.json")
                                         .read_bytes())["font_sha256"], "font")
    for name in PINNED:
        require(v2.digest(ROOT / name) == pinned["sources_sha256"][name], name)
    output.mkdir(parents=True, exist_ok=False)
    trees = []
    for run in ("data", "rebuild"):
        folder = output / run / "holdout"
        build(folder, font)
        trees.append({p.relative_to(folder).as_posix(): v2.digest(p)
                      for p in sorted(folder.rglob("*")) if p.is_file()})
    require(len(trees[0]) == 51 and trees[0] == trees[1], "rebuild mismatch")
    scripts = (*PINNED, "build_difference_v3.py", "build_difference_v2.py", "build_release_data.py",
               "verify_data_v3.py", "build_gap_dev.py", "build_point_dev.py", "build_point_train.py",
               "build_confirmation_data.py", "build_annotation_audit.py", "build_offgrid_difference.py",
               "build_dev.py", "build_offset.py", "build_unit_shift.py", "train_unit_shift.py", Path(__file__).name)
    result = dict(scope="Fresh v4 synthetic holdout. Keep sealed until a single adapter is frozen.",
                  seed=SEED, python=platform.python_version(), pillow=PIL.__version__, font_sha256=v2.digest(font),
                  sources_sha256={s: v2.digest(ROOT / s) for s in scripts},
                  files_sha256=trees[0], rebuild_identical_files=len(trees[0]), **audit(output / "data/holdout"))
    path = output / "input-freeze.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    print(path, v2.digest(path), result["gap_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.output, args.font)
