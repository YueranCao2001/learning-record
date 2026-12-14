"""Fresh paired development scenes for testing sub-tick differences and individual reads."""

from dataclasses import asdict
from pathlib import Path

from build_difference_v2 import digest, write_rows
from build_release_data import Layout, Source, render


SIZE = (812, 524)
PLOT = (102, 136, 762, 436)
PROMPTS = {
    "difference": "请比较图上的『{high}』与『{low}』，前者多出多少{unit}？",
    "read": "请从图上查出『{high}』的数量，单位是{unit}。",
}
SOURCES = (
    Source("gap-strings", "各款乐器的租出量", "件", ("古筝", "二胡", "扬琴", "琵琶", "阮琴")),
    Source("gap-fruit", "不同果干的订单量", "份", ("葡萄干", "芒果干", "杏干", "梨干", "柿饼")),
    Source("gap-water", "各类水杯的售出量", "个", ("搪瓷杯", "陶土杯", "玻璃杯", "保温杯", "折叠杯")),
    Source("gap-names", "各社团的入会人数", "人", ("棋社", "诗社", "舞社", "剧社", "茶社")),
    Source("gap-ferry", "沿途各码头的下船人数", "人", ("芙蓉埠", "白鹭洲", "蕉林湾", "小渔港", "落霞渡")),
    Source("gap-kites", "各周的风筝修复量", "件", ("第六周", "第七周", "第八周", "第九周", "第十周")),
    Source("gap-bread", "面包店各时段的出炉量", "个", ("六时半", "七时半", "八时半", "九时半", "十时半")),
    Source("gap-survey", "各轮问卷的回收量", "份", ("第六轮", "第七轮", "第八轮", "第九轮", "第十轮")),
    Source("gap-curtain", "不同窗帘的送洗量", "件", ("百叶帘", "卷帘", "纱帘", "绣花帘", "遮光帘")),
    Source("gap-fan", "各款扇面的制作量", "张", ("芭蕉", "喜鹊", "荷叶", "墨梅", "细柳")),
    Source("gap-run", "沿途各补给站的领水人数", "人", ("西山口", "香樟路", "银杏道", "杜鹃坡", "北堤口")),
    Source("gap-pastry", "各场次发放茶点的数量", "盒", ("甲场", "乙场", "丙场", "丁场", "戊场")),
)

# chart, tick, annotation, target indices (high, low), short series, changed index,
# replacement for the larger gap, short first. Reads have one target and no gap.
DESIGN = (
    ("bar", 10, False, (0, 2), (38, 68, 34, 21, 47), 0, 57, True),
    ("bar", 10, True, (4, 1), (16, 54, 43, 36, 62), 1, 28, True),
    ("bar", 20, True, (1, 4), (128, 86, 39, 56, 73), 1, 119, False),
    ("bar", 20, False, (2, 0), (117, 49, 124, 72, 28), 0, 92, False),
    ("line", 10, True, (3, 0), (46, 27, 54, 49, 33), 3, 63, False),
    ("line", 10, False, (1, 3), (37, 58, 24, 52, 66), 3, 31, False),
    ("line", 20, False, (4, 2), (38, 76, 96, 57, 113), 4, 139, True),
    ("line", 20, True, (0, 4), (88, 119, 64, 49, 77), 4, 27, True),
    ("bar", 10, False, (3,), (13, 44, 29, 62, 37), 3, 53, True),
    ("bar", 20, True, (0,), (57, 79, 122, 47, 36), 0, 103, True),
    ("line", 20, False, (1,), (136, 106, 64, 35, 96), 1, 83, True),
    ("line", 10, True, (4,), (24, 62, 38, 17, 32), 4, 49, True),
)


def build_dev(folder: Path, font: Path):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "images").mkdir()
    rows, probes = [], []
    for n, (source, spec) in enumerate(zip(SOURCES, DESIGN, strict=True), 1):
        chart, step, labelled, targets, first, change, replacement, first_a = spec
        pair = f"gap-dev-{n:02d}"
        family = f"gap-dev-{chart}-{step}-{'labels' if labelled else 'axis'}"
        layout = Layout(family, SIZE, PLOT, step, 8 * step, labelled, chart == "bar", "#F8FAFC")
        color = "#22608F" if chart == "bar" else "#8B3B60"
        task = "difference" if len(targets) == 2 else "read"
        labels = [source.labels[i] for i in targets]
        question = PROMPTS[task].format(high=labels[0], low=labels[-1], unit=source.unit)
        second = list(first)
        second[change] = replacement
        if change not in targets or first[change] == replacement:
            raise ValueError(f"expected exactly one changed target for {pair}")
        if task == "difference":
            i, j = targets
            if not 0 < first[i] - first[j] < step <= second[i] - second[j]:
                raise ValueError(f"invalid gap contrast for {pair}")
        variants = (first, second) if first_a else (second, first)
        for suffix, series in zip(("a", "b"), variants, strict=True):
            key = f"{pair}-{suffix}"
            if len(set(series)) != 5 or any(v <= 0 or v >= layout.top_tick or v % (step // 2) == 0 for v in series):
                raise ValueError(f"expected five distinct non-midpoint values for {key}")
            path = f"images/{key}.png"
            values = list(series)
            render(folder / path, chart, source, layout, values, color, font)
            common = dict(split="dev", chart_type=chart, source_group=source.group, template_family=family,
                          tick_step=step, value_labels=labelled, position="nonmidpoint", pair_kind="value_change",
                          image_path=path, image_sha256=digest(folder / path), unit=source.unit, answer_type="integer")
            row = dict(common, case_id=key, pair_id=pair, task=task, question=question, values=values, color=color)
            if task == "difference":
                high, low = (values[i] for i in targets)
                row.update(operand_labels=labels, operands=[high, low], expected=high - low)
                for role, i in zip(("high", "low"), targets, strict=True):
                    label = source.labels[i]
                    probes.append(dict(common, case_id=f"{key}-{role}", pair_id=f"{pair}-{role}", task="read",
                                       read_label=label, question=PROMPTS["read"].format(high=label, unit=source.unit),
                                       expected=values[i]))
            else:
                row.update(read_label=labels[0], expected=values[targets[0]])
            rows.append(row)

    diff = [r for r in rows if r["task"] == "difference"]
    cells = {(r["chart_type"], r["tick_step"], r["value_labels"], r["expected"] < r["tick_step"]) for r in diff}
    if len(cells) != len(diff) or len(cells) != 16 or len({r["image_sha256"] for r in rows}) != 24:
        raise ValueError("unbalanced gap cells or repeated chart")
    files = {"manifest.jsonl": rows, "probes.jsonl": probes, "combined.jsonl": rows + probes}
    return {
        "cases": len(rows), "pairs": len(rows) // 2, "probes": len(probes), "read": len(rows) - len(diff),
        "difference": len(diff), "short": sum(r["expected"] < r["tick_step"] for r in diff),
        "at_least_one_tick": sum(r["expected"] >= r["tick_step"] for r in diff),
        "files_sha256": {name: write_rows(folder / name, items) for name, items in files.items()},
        "sources": [asdict(s) for s in SOURCES], "template_families": sorted({r["template_family"] for r in rows}),
        "size": SIZE, "plot": PLOT, "prompts": PROMPTS,
    }
