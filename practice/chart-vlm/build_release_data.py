"""Generate isolated synthetic training and holdout chart pairs."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import random

import PIL
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Source:
    group: str
    title: str
    unit: str
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Layout:
    family: str
    size: tuple[int, int]
    plot: tuple[int, int, int, int]
    step: int
    top_tick: int
    annotate: bool
    left_title: bool
    background: str


SOURCES = {
    "train": {
        "bar": (
            Source("train-bakery", "各口味点心出炉数量", "盒", ("抹茶", "花生", "红豆", "黑芝麻", "奶油")),
            Source("train-gallery", "陈列室明信片补货量", "张", ("南廊", "石台", "庭院", "前堂", "暖阁")),
            Source("train-parks", "园区种植花苗数量", "株", ("紫藤园", "桂花坡", "碧草坪", "香椿道", "银杏里")),
            Source("train-crafts", "展台购入手工材料", "包", ("麻绳", "木珠", "玻璃片", "毛毡", "染布")),
        ),
        "line": (
            Source("train-music", "演出报名人数", "人", ("初报", "续报", "复核", "候补", "截止")),
            Source("train-library", "期刊流通登记", "份", ("晚春", "初夏", "盛夏", "秋初", "深秋")),
            Source("train-printing", "各时段印刷用纸量", "张", ("黎明", "早间", "午后", "黄昏", "夜间")),
            Source("train-sports", "训练馆领用器材", "套", ("热身", "练习", "对抗", "加练", "整理")),
        ),
    },
    "holdout": {
        "bar": (
            Source("test-science", "科技馆互动区备品数量", "个", ("风洞舱", "声学台", "水循环", "磁悬台", "光学室")),
            Source("test-orchard", "各品种果苗成活数量", "棵", ("蜜柚苗", "鹰嘴桃", "金桔苗", "油橄榄", "蓝莓苗")),
            Source("test-cafe", "茶馆试饮份数", "份", ("碧螺春", "太平猴魁", "白牡丹", "安溪铁观音", "六堡茶")),
        ),
        "line": (
            Source("test-museum", "巡展各阶段借出展品数量", "件", ("起运", "布置", "首展", "中展", "撤展")),
            Source("test-lab", "观测站日均记录数量", "次", ("雨水", "惊蛰", "春分", "清明", "谷雨")),
            Source("test-workshop", "木工练习用钉量", "枚", ("放样", "裁切", "拼装", "加固", "检验")),
        ),
    },
}

LAYOUTS = {
    "train": (
        Layout("train-center-white60", (720, 448), (88, 112, 678, 365), 10, 60, False, False, "#FFFFFF"),
        Layout("train-left-slate120-labels", (700, 420), (99, 109, 655, 342), 20, 120, True, True, "#F5F8FC"),
    ),
    "holdout": (
        Layout("test-left-cream70", (760, 470), (112, 135, 716, 377), 10, 70, False, True, "#FCFAF6"),
        Layout("test-center-mint140-labels", (740, 460), (74, 120, 691, 367), 20, 140, True, False, "#F0F8F6"),
    ),
}
PALETTES = {"train": ("#18558F", "#9C341C"), "holdout": ("#693D91", "#156450")}
SEEDS = {"train": 30818, "holdout": 71203}
TASKS = ("read", "difference", "highest")
TEXT = "#172837"


@lru_cache(maxsize=8)
def get_font(path: Path, size: int):
    return ImageFont.truetype(str(path), size)


def render(
    path: Path, chart: str, source: Source, layout: Layout, values: list[int], color: str, font: Path,
) -> None:
    image = Image.new("RGB", layout.size, layout.background)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = layout.plot
    title_x = left if layout.left_title else layout.size[0] // 2
    title_anchor = "lm" if layout.left_title else "mm"
    draw.text((title_x, 45), source.title, font=get_font(font, 32), fill=TEXT, anchor=title_anchor)
    draw.text((left, top - 32), f"单位：{source.unit}", font=get_font(font, 20), fill=TEXT, anchor="lm")

    scale = (bottom - top) / layout.top_tick
    for tick in range(0, layout.top_tick + 1, layout.step):
        y = bottom - round(tick * scale)
        draw.line((left, y, right, y), fill="#C3CCD1", width=1)
        draw.text((left - 12, y), str(tick), font=get_font(font, 17), fill=TEXT, anchor="rm")
    draw.line((left, top, left, bottom, right, bottom), fill="#60717E", width=2)

    step_x = (right - left) / len(source.labels)
    xs = [left + round((i + 0.5) * step_x) for i in range(len(source.labels))]
    for x, label in zip(xs, source.labels, strict=True):
        draw.text((x, bottom + 27), label, font=get_font(font, 21), fill=TEXT, anchor="mm")
    points = [(x, bottom - round(value * scale)) for x, value in zip(xs, values, strict=True)]
    if chart == "bar":
        for x, y in points:
            draw.rectangle((x - 32, y, x + 32, bottom - 1), fill=color)
    else:
        draw.line(points, fill=color, width=5)
        for x, y in points:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=layout.background, width=1)
    if layout.annotate:
        for (x, y), value in zip(points, values, strict=True):
            draw.text((x, y - 15), str(value), font=get_font(font, 17),
                      fill=TEXT, stroke_width=2, stroke_fill=layout.background, anchor="mm")
    image.save(path, format="PNG")


def make_pair(rng, split, source, layout, task):
    values = rng.sample(range(layout.step, layout.top_tick, layout.step), k=len(source.labels))
    order = sorted(range(len(values)), key=values.__getitem__)
    changed = values.copy()
    if task == "read":
        target, replacement = rng.sample(range(len(values)), k=2)
        label = source.labels[target]
        question = f"{label}对应的数据是多少{source.unit}？" if split == "train" else f"图中「{label}」的读数是多少{source.unit}？"
        changed[target], changed[replacement] = changed[replacement], changed[target]
        return question, values, changed, values[target], changed[target]
    if task == "difference":
        start = rng.choice(order[:2])
        end, replacement = rng.sample(order[2:], k=2)
        low, high = source.labels[start], source.labels[end]
        question = f"{high}比{low}多多少{source.unit}？" if split == "train" else f"较高的「{high}」与较低的「{low}」相差多少{source.unit}？"
        changed[end], changed[replacement] = changed[replacement], changed[end]
        return question, values, changed, values[end] - values[start], changed[end] - changed[start]

    target = order[-1]
    replacement = rng.choice(order[:-1])
    question = "哪一项的数值最高？" if split == "train" else "请给出读数最大的数据点对应的标签。"
    changed[target], changed[replacement] = changed[replacement], changed[target]
    return question, values, changed, source.labels[target], source.labels[replacement]


def build_split(root, split, font):
    folder = root / split
    (folder / "images").mkdir(parents=True)
    rng = random.Random(SEEDS[split])
    rows = []
    pairs_per_cell = 4 if split == "train" else 2
    for chart, sources in SOURCES[split].items():
        for kind in ("value_change", "palette_change"):
            for task_index, task in enumerate(TASKS):
                for repeat in range(pairs_per_cell):
                    layout = LAYOUTS[split][repeat % 2]
                    source = sources[(repeat + (2 * task_index) + (kind == "palette_change")) % len(sources)]
                    question, values, changed, answer, changed_answer = make_pair(rng, split, source, layout, task)
                    color_a, color_b = PALETTES[split]
                    second = (changed, color_a, changed_answer) if kind == "value_change" else (values, color_b, answer)
                    pair_id = f"{split}-{len(rows) // 2 + 1:02d}"
                    for suffix, (data, color, expected) in zip(("a", "b"), ((values, color_a, answer), second), strict=True):
                        case_id = f"{pair_id}-{suffix}"
                        image_path = f"images/{case_id}.png"
                        image = folder / image_path
                        render(image, chart, source, layout, data, color, font)
                        rows.append({
                            "case_id": case_id, "pair_id": pair_id, "split": split, "pair_kind": kind, "chart_type": chart,
                            "question": question, "answer_type": "integer" if isinstance(expected, int) else "label",
                            "expected": expected, "unit": source.unit if isinstance(expected, int) else None,
                            "image_path": image_path, "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                            "template_family": layout.family, "source_group": source.group, "task": task,
                            "value_labels": layout.annotate,
                        })
    manifest = folder / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
                        encoding="utf-8", newline="\n")
    return {
        "cases": len(rows), "pairs": len(rows) // 2, "seed": SEEDS[split],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "template_families": dict(Counter(row["template_family"] for row in rows)),
        "source_groups": dict(Counter(row["source_group"] for row in rows)),
        "by_chart_type": dict(Counter(row["chart_type"] for row in rows)),
        "by_pair_kind": dict(Counter(row["pair_kind"] for row in rows)),
        "by_task": dict(Counter(row["task"] for row in rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"choose a new output folder: {args.output}")
    if not args.font.is_file():
        parser.error("a readable Simplified Chinese font is required")
    receipt = {
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "font_sha256": hashlib.sha256(args.font.read_bytes()).hexdigest(),
        "font_filename": args.font.name, "python": platform.python_version(), "pillow": PIL.__version__,
        "generator": "Chinese synthetic chart question answering",
        "splits": {split: build_split(args.output, split, args.font) for split in ("train", "holdout")},
    }
    (args.output / "data-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, summary in receipt["splits"].items():
        print(split, summary["cases"], summary["manifest_sha256"], flush=True)


if __name__ == "__main__":
    main()
