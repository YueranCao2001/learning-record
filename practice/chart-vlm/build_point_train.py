"""Matched four-chart training scenes with palette-only or equal-sized distractor edits."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform
import random

import PIL

from build_difference_v3 import ROOT, SOURCES as V3_SOURCES, digest, write_rows
from build_gap_dev import SOURCES as GAP_SOURCES
from build_point_dev import SOURCES as POINT_SOURCES
from build_release_data import Layout, Source, render
from score_dev import read_cases
from score_difference_v2 import check_probes


SOURCES = (
    Source("pt-pens", "各类笔的领用量", "支", ("钢笔", "毛笔", "铅笔", "彩笔", "水笔")),
    Source("pt-jam", "各款果酱的装瓶量", "瓶", ("蓝莓", "青梅", "树莓", "金橘", "黄桃")),
    Source("pt-jars", "各类容器的回收量", "个", ("瓦罐", "铁桶", "竹篮", "纸筒", "瓷缸")),
    Source("pt-tea", "各类茶叶的包装量", "盒", ("龙井", "白毫", "岩茶", "红茶", "普洱")),
    Source("pt-lamps", "各类灯具的入库量", "件", ("吊灯", "台灯", "壁灯", "筒灯", "射灯")),
    Source("pt-greens", "各类蔬菜的配送量", "箱", ("菠菜", "豆角", "萝卜", "白菜", "西芹")),
    Source("pt-stones", "各类矿物的展品数", "块", ("萤石", "云母", "石英", "方解石", "石膏")),
    Source("pt-hats", "不同帽款的备货量", "顶", ("草帽", "棒球帽", "渔夫帽", "礼帽", "贝雷帽")),
    Source("pt-rain", "各月份借出的雨伞数", "把", ("三月", "四月", "五月", "六月", "七月")),
    Source("pt-birds", "各观测日记录的鸟巢数", "个", ("周一", "周二", "周三", "周四", "周五")),
    Source("pt-park", "游园沿途各处的打卡量", "人", ("月洞门", "雪松林", "听雨阁", "迎春桥", "锦鲤池")),
    Source("pt-parcels", "各时刻的快递签收量", "件", ("八时", "十时", "十二时", "十四时", "十六时")),
    Source("pt-books", "各学年的新书采购量", "册", ("2015年", "2016年", "2017年", "2018年", "2019年")),
    Source("pt-races", "各组次的参赛人数", "人", ("一组", "二组", "三组", "四组", "五组")),
    Source("pt-rail", "沿线各站的换票量", "张", ("枫林站", "金山站", "云峰站", "白泉站", "玉河站")),
    Source("pt-craft", "各课次制作的纸鹤数", "只", ("第一课", "第二课", "第三课", "第四课", "第五课")),
)
PROMPTS = {"difference": "按图中数据，{high}比{low}多出多少{unit}？", "read": "请读出图中{high}的数值，单位为{unit}。"}
COLORS = ("#1B617C", "#8D4056")
SEED = 121419
ARMS = ("palette", "distractor")


def draw_values(rng, step, indices, role, sign):
    high, low, other = indices
    target = high if role == "high" else low
    pool = [i for i in range(step, 7 * step + 1) if i % (step // 2)]
    for _ in range(10000):
        first = rng.sample(pool, 5)
        distance = rng.randrange(step + 1, 2 * step)
        shift = distance if target == high else -distance
        if (0 < first[high] - first[low] < step and first[target] + shift in pool
                and first[other] + sign * distance in pool
                and len(set(first + [first[target] + shift, first[other] + sign * distance])) == 7):
            return first, target, shift, sign * distance
    raise ValueError("no valid off-grid contrast")


def audit(arms):
    for name, rows in arms.items():
        main = {r["case_id"]: r for r in rows[:64]}
        probes = {r["case_id"]: r for r in rows[64:]}
        if len(main) != 64 or len(probes) != 128 or len({r["image_sha256"] for r in rows}) != 64:
            raise ValueError(f"incomplete training set: {name}")
        check_probes(main, probes)
    for a, b in zip(*arms.values(), strict=True):
        allowed = {"values", "color", "image_sha256", "image_path"} if a["variant"][1] == "1" else set()
        if any(a[k] != b[k] for k in a.keys() - allowed):
            raise ValueError(f"unmatched training pair: {a['case_id']}")
    prior = []
    day = ROOT / "results/2026-12-14"
    for path in ("v3/data/train", "v3/data/dev", "v3-gap/data/train", "v3-gap/data/fresh", "v3-points/data"):
        for f in sorted((day / path).glob("*.jsonl")):
            prior.extend(read_cases(f).values())
    old = [s for split in ("train", "dev") for items in V3_SOURCES[split].values() for s in items]
    old.extend((*GAP_SOURCES, *POINT_SOURCES))
    overlaps = {"labels": len({x for s in old for x in s.labels} & {x for s in SOURCES for x in s.labels}),
                "title": len({s.title for s in old} & {s.title for s in SOURCES})}
    for key in ("image_sha256", "question", "source_group", "template_family", "values"):
        def fields(items):
            return {tuple(r[key]) if key == "values" else r[key] for r in items if key in r}
        overlaps[key] = len(fields(prior) & fields(arms["palette"] + arms["distractor"]))
    if not prior or any(overlaps.values()):
        raise ValueError(f"unexpected training/development overlap: {overlaps}")
    return overlaps


def build(folder, font):
    (folder / "images").mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    main, probes = ({name: [] for name in ARMS} for _ in range(2))
    scenes = []
    for n, source in enumerate(SOURCES):
        group, cell = divmod(n, 4)
        chart, step = ("bar" if group < 2 else "line"), (10 if group % 2 == 0 else 20)
        labelled = group == cell
        role = "high" if cell < 2 else "low"
        indices = rng.sample(range(5), 3)
        high, low, other = indices
        first, target, shift, noise = draw_values(rng, step, indices, role, (-1) ** cell)
        scene = f"train-point-{n+1:02d}"
        family = f"pt-train-{chart}-{step}-{'labels' if labelled else 'axis'}"
        layout = Layout(family, (784, 504), (104, 128, 736, 416), step, 8 * step, labelled, chart == "bar", "#FBFBFE")
        color = (cell + group // 2) % 2
        labels = [source.labels[i] for i in (high, low)]
        question = PROMPTS["difference"].format(high=labels[0], low=labels[1], unit=source.unit)
        scenes.append(dict(scene_id=scene, chart_type=chart, layout=asdict(layout), source=asdict(source),
                           indices=indices, original=first, target_role=role, target_shift=shift,
                           distractor_shift=noise, color=COLORS[color], alternate=COLORS[1-color]))
        for t, d, arm in product((0, 1), (0, 1), ARMS):
            variant = f"{t}{d}"
            key, pair = f"{scene}-{variant}", f"{scene}-{d}"
            values = first.copy()
            values[target] += t * shift
            if arm == "distractor":
                values[other] += d * noise
            ink = COLORS[1-color] if d and arm == "palette" else COLORS[color]
            path = f"images/{key}-{arm if d else 'shared'}.png"
            if d or arm == "palette":
                render(folder / path, chart, source, layout, values, ink, font)
            common = dict(split="train", scene_id=scene, variant=variant, target_role=role,
                          distractor_label=source.labels[other], chart_type=chart, source_group=source.group,
                          template_family=family, tick_step=step, value_labels=labelled, position="nonmidpoint",
                          pair_kind="value_change", image_path=path, image_sha256=digest(folder / path),
                          unit=source.unit, answer_type="integer")
            main[arm].append(dict(common, case_id=key, pair_id=pair, task="difference", question=question,
                                  labels=list(source.labels), values=values, color=ink, operand_labels=labels,
                                  operands=[values[high], values[low]], expected=values[high] - values[low]))
            for name, index in (("high", high), ("low", low)):
                label = source.labels[index]
                probes[arm].append(dict(common, case_id=f"{key}-{name}", pair_id=f"{pair}-{name}", task="read",
                                        read_label=label, question=PROMPTS["read"].format(high=label, unit=source.unit),
                                        expected=values[index]))
    arms = {name: main[name] + probes[name] for name in ARMS}
    overlaps = audit(arms)
    return {
        "python": platform.python_version(), "pillow": PIL.__version__, "font_sha256": digest(font),
        "sources_sha256": {name: digest(ROOT / name) for name in (
            "build_point_train.py", "build_point_dev.py", "build_gap_dev.py", "build_difference_v3.py",
            "build_difference_v2.py", "build_release_data.py", "score_dev.py", "score_difference_v2.py")},
        "files_sha256": {name + ".jsonl": write_rows(folder / (name + ".jsonl"), rows) for name, rows in arms.items()},
        "seed": SEED, "scenes": scenes, "prompts": PROMPTS, "main_per_arm": 64, "reads_per_arm": 128,
        "variant_bits": ["target_changed", "palette_or_distractor_changed"],
        "intersections_with_previous_train_dev": overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    receipt = build(args.output, args.font)
    path = args.output / "data-receipt.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path, digest(path))


if __name__ == "__main__":
    main()
