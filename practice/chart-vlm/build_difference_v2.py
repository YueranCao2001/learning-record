"""Build the paired difference study and independent single-point probes."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import random

import PIL

from build_release_data import Layout, Source, render


ROOT = Path(__file__).parent
SEEDS = {"train": 121401, "dev": 121402, "holdout": 121403}
CHARTS = ("bar", "line")
KINDS = ("value_change", "palette_change")
TASKS = ("difference", "read", "highest")
SOURCES = {
    "train": {
        "bar": (
            Source("v2-lamps", "不同款式灯具的入库量", "盏", ("台灯", "壁灯", "吊灯", "角灯", "落地灯")),
            Source("v2-pottery", "各类陶瓷器皿的到货量", "件", ("瓷盘", "茶盏", "汤碗", "小碟", "花器")),
            Source("v2-threads", "各色棉线的领用数量", "卷", ("天蓝", "橙黄", "浅绿", "深红", "炭灰")),
        ),
        "line": (
            Source("v2-skating", "冰场各时段的入场人数", "人", ("早场", "午前场", "午休场", "下午场", "晚场")),
            Source("v2-tickets", "剧场分时售票量", "张", ("八时", "十时", "十二时", "十四时", "十六时")),
            Source("v2-shipment", "各周纸箱发货量", "箱", ("首周", "第二周", "第三周", "第四周", "第五周")),
        ),
    },
    "dev": {
        "bar": (
            Source("v2-tea", "茶园工具清点数量", "把", ("竹耙", "木铲", "枝剪", "扇帚", "手锯")),
            Source("v2-print", "各款画册展销量", "本", ("海岛", "山谷", "林间", "河岸", "田野")),
            Source("v2-puzzles", "不同主题拼图入库量", "套", ("小船", "火车", "古堡", "风车", "星球")),
        ),
        "line": (
            Source("v2-trails", "沿线各站登车人数", "人", ("东岭", "清池", "松坡", "南桥", "溪口")),
            Source("v2-bottles", "分批回收玻璃瓶数量", "个", ("甲批", "乙批", "丙批", "丁批", "戊批")),
            Source("v2-letters", "邮局各月信件退回量", "封", ("三月", "四月", "五月", "六月", "七月")),
        ),
    },
    "holdout": {
        "bar": (
            Source("v2-plants", "各类盆栽当日售出量", "盆", ("吊兰", "茉莉", "栀子", "山茶", "海棠")),
            Source("v2-posters", "各展区海报印制量", "张", ("海洋馆", "星空馆", "树木馆", "飞禽馆", "昆虫馆")),
            Source("v2-ball", "各类球具购置数量", "个", ("足球", "篮球", "排球", "网球", "皮球")),
        ),
        "line": (
            Source("v2-race", "各赛段新增参赛人数", "人", ("启程段", "滨河段", "环湖段", "丘陵段", "冲刺段")),
            Source("v2-tools", "各班次工具借出次数", "次", ("晨班", "早班", "午班", "晚班", "夜班")),
            Source("v2-bus", "工作日各天巴士发车量", "辆", ("周一", "周二", "周三", "周四", "周五")),
        ),
    },
}
PROMPTS = {
    "train": {
        "difference": "图上{high}的数量比{low}多多少{unit}？",
        "read": "请读出{high}这一项的数量，单位为{unit}。",
        "highest": "请回答数值最高的横轴项目名称。",
    },
    "dev": {
        "difference": "按图中数据，「{high}」比「{low}」多出多少{unit}？",
        "read": "请给出「{high}」对应的数量，单位为{unit}。",
        "highest": "横轴上哪一个标签对应的数值最大？",
    },
    "holdout": {
        "difference": "从图中看，{high}与{low}的数量相差多少{unit}？",
        "read": "根据图表，{high}的数值是多少{unit}？",
        "highest": "读数最大的是哪个项目？请回答横轴标签。",
    },
}
# Render the same two interventions with different geometry in each split.
GEOMETRY = {
    "train": ((736, 464), (94, 119, 689, 377), "#F8FAFD", ("#165B8B", "#A84628")),
    "dev": ((758, 482), (107, 127, 704, 398), "#FFF9F7", ("#533690", "#0A685A")),
    "holdout": ((792, 492), (103, 126, 744, 405), "#F7FBF8", ("#23498C", "#96385F")),
}


def designs(split):
    """Yield chart, intervention, question, annotation mode and tick spacing per pair."""
    if split == "dev":
        yield from (
            ("bar", "value_change", "difference", "midpoint", 10),
            ("line", "palette_change", "difference", "labelled", 10),
            ("line", "value_change", "difference", "nonmidpoint", 20),
            ("bar", "palette_change", "difference", "labelled", 20),
            ("bar", "palette_change", "difference", "tick", 20),
            ("line", "value_change", "difference", "labelled", 10),
            ("bar", "value_change", "read", "labelled", 20),
            ("line", "palette_change", "read", "midpoint", 20),
            ("line", "value_change", "read", "labelled", 10),
            ("bar", "palette_change", "read", "nonmidpoint", 10),
            ("bar", "value_change", "highest", "tick", 10),
            ("line", "palette_change", "highest", "labelled", 20),
        )
        return
    for chart, kind in product(CHARTS, KINDS):
        if split == "train":
            for mode, step in product(("tick", "midpoint", "nonmidpoint", "labelled"), (10, 20)):
                yield chart, kind, "difference", mode, step
            for task in ("read", "highest"):
                yield chart, kind, task, "labelled", 10
                yield chart, kind, task, "midpoint" if chart == "bar" else "nonmidpoint", 20
        else:
            for index, task in enumerate(TASKS):
                mode = ("midpoint", "nonmidpoint")[(CHARTS.index(chart) + KINDS.index(kind) + index) % 2]
                step = 10 if (index + KINDS.index(kind)) % 2 == 0 else 20
                yield chart, kind, task, mode, step
                yield chart, kind, task, "labelled", 30 - step


def pair_values(rng, task, mode, step):
    # Separate bands make the five values unambiguous even at the widest tick spacing.
    bands = rng.sample(range(1, 7), 5)
    offsets = [0]
    if mode == "midpoint":
        offsets = [step // 2]
    elif mode == "nonmidpoint":
        offsets = [value for value in range(1, step) if value != step // 2]
    original = [band * step + rng.choice(offsets) for band in bands]
    order = sorted(range(5), key=original.__getitem__)
    changed = original.copy()
    if task == "difference":
        # Both members keep the same label order and a strictly positive difference.
        low, high, alternate = sorted(rng.sample(order, 3), key=original.__getitem__)
        if rng.randrange(2):
            high, alternate = alternate, high
    elif task == "highest":
        high, alternate = order[-1], rng.choice(order[:-1])
        low = None
    else:
        high, alternate = rng.sample(order, 2)
        low = None
    changed[high], changed[alternate] = changed[alternate], changed[high]
    return original, changed, high, low


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return digest(path)


def build_split(root, split, font):
    folder = root / split
    (folder / "images").mkdir(parents=True)
    rng = random.Random(SEEDS[split])
    size, plot, background, palette = GEOMETRY[split]
    prompts = PROMPTS[split]
    rows, probes = [], []
    source_index = Counter()
    for number, (chart, kind, task, mode, step) in enumerate(designs(split), start=1):
        pool = SOURCES[split][chart]
        source = pool[source_index[chart] % len(pool)]
        source_index[chart] += 1
        layout = Layout(f"v2-{split}-{mode}-{step}", size, plot, step, 8 * step,
                        mode == "labelled", step == 20, background)
        original, changed, high, low = pair_values(rng, task, mode, step)
        question = prompts[task].format(high=source.labels[high], unit=source.unit,
                                        low=source.labels[low] if low is not None else "")
        pair_id = f"v2-{split}-{number:02d}"
        variant = (changed, palette[0]) if kind == "value_change" else (original, palette[1])
        for suffix, (values, color) in zip(("a", "b"), ((original, palette[0]), variant), strict=True):
            case_id = f"{pair_id}-{suffix}"
            image_path = f"images/{case_id}.png"
            render(folder / image_path, chart, source, layout, values, color, font)
            common = {
                "split": split, "pair_kind": kind, "chart_type": chart, "template_family": layout.family,
                "source_group": source.group, "tick_step": step, "value_labels": layout.annotate,
                "position": "tick" if layout.annotate else mode,
                "image_path": image_path, "image_sha256": digest(folder / image_path),
            }
            row = dict(common, case_id=case_id, pair_id=pair_id, task=task, question=question,
                       answer_type="integer", unit=source.unit, expected=values[high])
            if task == "highest":
                row.update(answer_type="label", unit=None, expected=source.labels[values.index(max(values))])
            elif task == "difference":
                row.update(operands=[values[high], values[low]], operand_labels=[source.labels[high], source.labels[low]],
                           expected=values[high] - values[low])
                if split != "train":
                    for role, index in (("high", high), ("low", low)):
                        probe_question = prompts["read"].format(high=source.labels[index], unit=source.unit)
                        probes.append(dict(common, case_id=f"{case_id}-{role}", pair_id=f"{pair_id}-{role}",
                                           task="read", question=probe_question, answer_type="integer",
                                           expected=values[index], unit=source.unit))
            rows.append(row)
    receipt = {
        "cases": len(rows), "probes": len(probes), "pairs": len(rows) // 2,
        "seed": SEEDS[split], "manifest_sha256": write_rows(folder / "manifest.jsonl", rows),
        "by_task": dict(Counter(row["task"] for row in rows)),
        "by_chart_type": dict(Counter(row["chart_type"] for row in rows)),
        "by_pair_kind": dict(Counter(row["pair_kind"] for row in rows)),
        "value_labels": sum(row["value_labels"] for row in rows),
        "unlabelled_difference": dict(Counter(row["position"] for row in rows
                                               if row["task"] == "difference" and not row["value_labels"])),
    }
    if probes:
        receipt["probes_sha256"] = write_rows(folder / "probes.jsonl", probes)
    return rows, probes, receipt


def build(output, font):
    archived = []
    for date in ("2026-12-08", "2026-12-09", "2026-12-10"):
        for path in sorted((ROOT / "results" / date).rglob("*manifest.jsonl")):
            archived.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    fields = ("image_sha256", "question", "source_group", "template_family")
    seen = {key: {row[key] for row in archived if key in row} for key in fields}
    if len(seen["image_sha256"]) != 246:
        raise ValueError("The required historical chart manifests are missing or changed")
    receipt = {
        "generator_sha256": digest(Path(__file__)), "renderer_sha256": digest(ROOT / "build_release_data.py"),
        "python": platform.python_version(), "pillow": PIL.__version__, "font_sha256": digest(font),
        "font_filename": font.name, "prior_images": len(seen["image_sha256"]), "splits": {},
    }
    for split in SEEDS:
        rows, probes, summary = build_split(output, split, font)
        current = {key: {row[key] for row in rows + probes} for key in fields}
        if len(current["image_sha256"]) != len(rows):
            raise ValueError(f"Repeated main image within {split}")
        overlap = {key: len(current[key] & seen[key]) for key in fields}
        if any(overlap.values()):
            raise ValueError(f"Detected cross-split or historical overlap for {split}: {overlap}")
        summary["overlaps_with_prior_splits_and_archives"] = overlap
        receipt["splits"][split] = summary
        for key in fields:
            seen[key].update(current[key])
    (output / "data-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not args.font.is_file():
        parser.error("Use a new directory and a readable Simplified Chinese font")
    receipt = build(args.output, args.font)
    for split, details in receipt["splits"].items():
        print(split, details["cases"], details["manifest_sha256"])


if __name__ == "__main__":
    main()
