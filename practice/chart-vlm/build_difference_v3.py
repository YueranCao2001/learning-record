"""Build paired charts with matched on-target and off-target single-read supervision."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import platform
import random

import PIL

from build_difference_v2 import CHARTS, KINDS, TASKS, digest, pair_values, write_rows
from build_release_data import Layout, Source, render


ROOT = Path(__file__).resolve().parent
# Dev seeds 121412, 121414, 121415 had repeated ordered series across splits.
SEEDS = {"train": 121411, "dev": 121416, "holdout": 121413}
SOURCES = {
    "train": {
        "bar": (
            Source("v3-bags", "各款箱包的发货量", "个", ("书包", "帆布包", "腰包", "挎包", "登山包")),
            Source("v3-cloth", "各类布样的寄出量", "份", ("棉布", "绸缎", "亚麻", "锦缎", "绒布")),
            Source("v3-prints", "各款版画的印制量", "张", ("群山", "芦苇", "古塔", "云霞", "竹林")),
        ),
        "line": (
            Source("v3-journey", "各站上船的游客数", "人", ("荷塘", "水街", "东堤", "花港", "石桥")),
            Source("v3-shift", "各时段的包裹揽收量", "件", ("七点", "九点", "十一点", "十三点", "十五点")),
            Source("v3-tasting", "各轮发放的试吃装数量", "盒", ("首轮", "第二轮", "第三轮", "第四轮", "第五轮")),
        ),
    },
    "dev": {
        "bar": (
            Source("v3-dolls", "各款玩偶的到店量", "个", ("灰兔", "松鼠", "花猫", "白熊", "小鹿")),
            Source("v3-stamps", "各主题邮票的销售量", "张", ("名楼", "飞鸟", "星座", "昆曲", "书法")),
            Source("v3-menus", "各类套餐的预订量", "份", ("素食餐", "亲子餐", "双人餐", "早餐", "下午茶")),
        ),
        "line": (
            Source("v3-class", "各节课的到场人数", "人", ("第一节", "第二节", "第三节", "第四节", "第五节")),
            Source("v3-repair", "各日完成的织物修补量", "件", ("初二", "初三", "初四", "初五", "初六")),
            Source("v3-pears", "各期梨膏糖出货量", "盒", ("一期", "二期", "三期", "四期", "五期")),
        ),
    },
    "holdout": {
        "bar": (
            Source("v3-mugs", "各色杯垫的库存量", "个", ("湖蓝", "杏色", "墨绿", "银灰", "绛红")),
            Source("v3-cards", "各类贺卡的制作量", "张", ("新年", "生日", "毕业", "婚礼", "乔迁")),
            Source("v3-maps", "各地导览图的领取量", "份", ("渔村", "老街", "湿地", "雪峰", "草原")),
        ),
        "line": (
            Source("v3-route", "沿线各站换乘人数", "人", ("丰港", "柳岸", "翠湖", "云台", "石门")),
            Source("v3-mail", "各月寄出的样品数量", "件", ("八月", "九月", "十月", "十一月", "十二月")),
            Source("v3-candy", "糖果店分时售出量", "盒", ("六点半", "八点半", "十点半", "十二点半", "十四点半")),
        ),
    },
}
PROMPTS = {
    "train": {
        "difference": "读图计算，{high}比{low}多多少{unit}？",
        "read": "读图回答，{high}有多少{unit}？",
        "highest": "写出图里数量最多的那一项的名称。",
    },
    "dev": {
        "difference": "图中「{high}」和「{low}」的差值是多少{unit}？",
        "read": "图中「{high}」有多少{unit}？",
        "highest": "图中哪一项的数量最多？用横轴原文回答。",
    },
    "holdout": {
        "difference": "按这张图，{high}比{low}多了多少{unit}？",
        "read": "这张图中，{high}对应多少{unit}？",
        "highest": "请从横轴找出数量最大的一项，回答它的名称。",
    },
}
GEOMETRY = {
    "train": ((752, 480), (96, 120, 704, 392), "#F9FBFF", ("#184F79", "#913D26")),
    "dev": ((774, 496), (108, 124, 724, 404), "#FFFAF4", ("#623A84", "#0B6659")),
    "holdout": ((800, 512), (104, 132, 752, 420), "#F6FBFA", ("#24528A", "#903855")),
}


def designs(split):
    """Cross annotation with off-grid positions. Each row below represents one pair."""
    if split == "dev":
        # Three difference, two read and one highest pair per annotation condition.
        for task, chart, kind, off_center, wide in (
            ("difference", 0, 0, 0, 0), ("difference", 1, 1, 1, 0), ("difference", 0, 1, 1, 1),
            ("read", 1, 0, 0, 1), ("read", 0, 1, 1, 0), ("highest", 1, 0, 0, 1),
        ):
            for labelled in (False, True):
                yield (task, CHARTS[chart ^ labelled], KINDS[kind ^ labelled], labelled,
                       "nonmidpoint" if off_center ^ labelled else "midpoint", 20 if wide ^ labelled else 10)
        return
    repeats = (3, 2, 1) if split == "train" else (1, 1, 1)
    for index, task in enumerate(TASKS):
        for block in range(repeats[index]):
            for chart, kind, labelled in product(range(2), range(2), (False, True)):
                mode = "nonmidpoint" if (chart + kind + block + index) % 2 else "midpoint"
                step = 20 if (chart + labelled + block + index) % 2 else 10
                yield task, CHARTS[chart], KINDS[kind], labelled, mode, step


def make_values(rng, task, mode, step):
    if task != "difference":
        original, changed, high, _ = pair_values(rng, task, mode, step)
        return original, changed, (high,), ()
    # Exchange two ordered pairs so both training arms see both points move
    # on a value intervention. Neither pair has to contain the chart maximum.
    for _ in range(100):
        original, _, _, _ = pair_values(rng, task, mode, step)
        indices = rng.sample(range(5), 4)
        high, low = sorted(indices[:2], key=original.__getitem__, reverse=True)
        other_high, other_low = sorted(indices[2:], key=original.__getitem__, reverse=True)
        if original[high] - original[low] != original[other_high] - original[other_low]:
            changed = original.copy()
            for i, j in ((high, other_high), (low, other_low)):
                changed[i], changed[j] = changed[j], changed[i]
            return original, changed, (high, low), (other_high, other_low)
    raise ValueError("could not construct two distinct positive differences")


def build_split(output, split, font):
    folder = output / split
    (folder / "images").mkdir(parents=True)
    rng = random.Random(SEEDS[split])
    size, plot, background, palette = GEOMETRY[split]
    prompts = PROMPTS[split]
    rows = []
    extra = {"control": [], "operands": []} if split == "train" else {"probes": []}
    counts = Counter()
    for n, (task, chart, kind, labelled, mode, step) in enumerate(designs(split), start=1):
        pool = SOURCES[split][chart]
        source = pool[counts[chart] % len(pool)]
        counts[chart] += 1
        family = f"v3-{split}-{step}-{'labels' if labelled else 'axis'}"
        layout = Layout(family, size, plot, step, 8 * step, labelled, step == 20, background)
        original, changed, targets, others = make_values(rng, task, mode, step)
        pair_id = f"v3-{split}-{n:02d}"
        variant = (changed, palette[0]) if kind == "value_change" else (original, palette[1])
        for suffix, (values, color) in zip(("a", "b"), ((original, palette[0]), variant), strict=True):
            key = f"{pair_id}-{suffix}"
            path = f"images/{key}.png"
            render(folder / path, chart, source, layout, values, color, font)
            common = dict(split=split, pair_kind=kind, chart_type=chart, template_family=family,
                          source_group=source.group, tick_step=step, value_labels=labelled, position=mode,
                          image_path=path, image_sha256=digest(folder / path))
            labels = [source.labels[i] for i in targets]
            question = prompts[task].format(high=labels[0], low=labels[-1], unit=source.unit)
            row = dict(common, case_id=key, pair_id=pair_id, task=task, question=question,
                       answer_type="integer", unit=source.unit, values=values, color=color)
            if task == "highest":
                row.update(answer_type="label", unit=None, expected=source.labels[values.index(max(values))])
            elif task == "read":
                row.update(read_label=labels[0], expected=values[targets[0]])
            else:
                high, low = (values[i] for i in targets)
                row.update(operands=[high, low], operand_labels=labels, expected=high - low)
                for name, items in extra.items():
                    points = others if name == "control" else targets
                    for role, i in zip(("high", "low"), points, strict=True):
                        label = source.labels[i]
                        items.append(dict(common, case_id=f"{key}-{role}", pair_id=f"{pair_id}-{role}",
                                          task="read", read_label=label, answer_type="integer",
                                          question=prompts["read"].format(high=label, unit=source.unit),
                                          unit=source.unit, expected=values[i]))
            rows.append(row)
    hashes = {"manifest.jsonl": write_rows(folder / "manifest.jsonl", rows)}
    for name, items in extra.items():
        part = f"{name}-aux.jsonl" if split == "train" else "probes.jsonl"
        merged = f"{name}.jsonl" if split == "train" else "combined.jsonl"
        hashes[part] = write_rows(folder / part, items)
        hashes[merged] = write_rows(folder / merged, rows + items)
    return dict(seed=SEEDS[split], files_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.font.is_file():
        parser.error("use a new directory and a readable Chinese font")
    receipt = {
        "python": platform.python_version(), "pillow": PIL.__version__,
        "font_filename": args.font.name, "font_sha256": digest(args.font),
        "sources_sha256": {f: digest(ROOT / f) for f in
                           ("build_difference_v3.py", "build_difference_v2.py", "build_release_data.py")},
        "splits": {s: build_split(args.output, s, args.font) for s in SEEDS},
    }
    path = args.output / "data-receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path, digest(path))


if __name__ == "__main__":
    main()
