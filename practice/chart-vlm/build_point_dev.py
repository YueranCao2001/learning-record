"""Cross a target movement with an equal-sized distractor movement on new dev charts."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform

import PIL

from build_difference_v3 import ROOT, SOURCES as V3_SOURCES, digest, write_rows
from build_gap_dev import PLOT, PROMPTS, SIZE, SOURCES as GAP_SOURCES
from build_release_data import Layout, Source, render
from score_dev import evaluate, read_cases
from score_difference_v2 import check_probes


SOURCES = (
    Source("point-tools", "各类工具的借用量", "件", ("扳手", "卷尺", "锉刀", "手钳", "木锤")),
    Source("point-seeds", "各类种子的分装量", "袋", ("芝麻", "大豆", "高粱", "小米", "荞麦")),
    Source("point-plants", "各类绿植的移栽量", "盆", ("吊兰", "文竹", "绿萝", "虎皮兰", "芦荟")),
    Source("point-guides", "各类图鉴的借阅量", "册", ("昆虫", "岩石", "珊瑚", "蕨类", "贝壳")),
    Source("point-walk", "山道沿途各处的打卡人数", "人", ("北门", "石阶", "松亭", "望塔", "峰顶")),
    Source("point-dyes", "各批次染料的质检数量", "瓶", ("甲批", "乙批", "丙批", "丁批", "戊批")),
    Source("point-photos", "各年度收录的照片数量", "张", ("2020年", "2021年", "2022年", "2023年", "2024年")),
    Source("point-laps", "接力赛各段领取饮料的数量", "罐", ("首段", "第二段", "第三段", "第四段", "末段")),
)

# Chart, step, labels, high/low/distractor indices, moved role, distractor shift, original series.
DESIGN = (
    ("bar", 10, False, (3, 1, 2), "high",  12, (26, 42, 16, 49, 64)),
    ("bar", 10, True,  (0, 3, 4), "low",   13, (53, 17, 64, 47, 28)),
    ("bar", 20, False, (1, 4, 0), "low",  -23, (137, 93, 71, 54, 82)),
    ("bar", 20, True,  (2, 0, 1), "high", -29, (81, 118, 94, 132, 34)),
    ("line", 10, False, (4, 2, 1), "low",  -13, (19, 64, 36, 28, 43)),
    ("line", 10, True,  (0, 3, 4), "high", -16, (38, 26, 67, 32, 44)),
    ("line", 20, False, (1, 4, 0), "high",  24, (49, 91, 126, 36, 77)),
    ("line", 20, True,  (3, 1, 2), "low",   27, (64, 98, 52, 113, 129)),
)


def audit(rows, probes):
    cases = {r["case_id"]: r for r in rows}
    check_probes(cases, {r["case_id"]: r for r in probes})
    evaluate(cases, {key: {"output": ""} for key in cases})
    if len({r["image_sha256"] for r in rows}) != 32 or len(probes) != 64:
        raise ValueError("incomplete point panel")
    prior = []
    day = ROOT / "results/2026-12-14"
    for path in (day / "v3/data/train", day / "v3/data/dev", day / "v3-gap/data/train", day / "v3-gap/data/fresh"):
        names = ["manifest", "control-aux", "operands-aux"] if path.name == "train" else ["manifest", "probes"]
        for name in names:
            prior.extend(read_cases(path / f"{name}.jsonl").values())
    overlaps = {}
    for key in ("image_sha256", "question", "source_group", "template_family", "values"):
        def fields(items):
            return {tuple(r[key]) if key == "values" else r[key] for r in items if key in r}
        overlaps[key] = len(fields(prior) & fields(rows + probes))
    old = [s for split in ("train", "dev") for items in V3_SOURCES[split].values() for s in items]
    old.extend(GAP_SOURCES)
    overlaps["labels"] = len({x for s in old for x in s.labels} & {x for s in SOURCES for x in s.labels})
    overlaps["title"] = len({s.title for s in old} & {s.title for s in SOURCES})
    if any(overlaps.values()):
        raise ValueError(f"overlap with previous training or development data: {overlaps}")
    return overlaps


def build(folder, font):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "images").mkdir()
    rows, probes, scenes = [], [], []
    for n, (source, spec) in enumerate(zip(SOURCES, DESIGN, strict=True), 1):
        chart, step, labelled, indices, role, displacement, first = spec
        high, low, distractor = indices
        target = high if role == "high" else low
        shift = abs(displacement) if role == "high" else -abs(displacement)
        scene = f"point-dev-{n:02d}"
        family = f"point-dev-{chart}-{step}-{'labels' if labelled else 'axis'}"
        layout = Layout(family, SIZE, PLOT, step, 8 * step, labelled, chart == "bar", "#F8FAFC")
        color = "#22608F" if chart == "bar" else "#8B3B60"
        labels = [source.labels[i] for i in (high, low)]
        question = PROMPTS["difference"].format(high=labels[0], low=labels[1], unit=source.unit)
        gap = first[high] - first[low]
        if len(set(indices)) != 3 or not 0 < gap < step < gap + abs(shift):
            raise ValueError(f"invalid targets or shifts: {scene}")
        scenes.append(dict(scene_id=scene, source=asdict(source), layout=asdict(layout), chart_type=chart,
                           color=color, original=first, indices=indices, target_role=role, target_shift=shift,
                           distractor_shift=displacement))
        for t, d in product((0, 1), repeat=2):
            variant = f"{t}{d}"
            key = f"{scene}-{variant}"
            # Existing value_change scoring pairs the two target states at a fixed distractor.
            pair = f"{scene}-{d}"
            values = list(first)
            values[target] += t * shift
            values[distractor] += d * displacement
            if len(set(values)) != 5 or any(v <= 0 or v >= layout.top_tick or v % (step // 2) == 0 for v in values):
                raise ValueError(f"expected five distinct non-midpoint values for {key}")
            path = f"images/{key}.png"
            render(folder / path, chart, source, layout, values, color, font)
            common = dict(split="dev", scene_id=scene, variant=variant, target_role=role,
                          distractor_label=source.labels[distractor], chart_type=chart,
                          source_group=source.group, template_family=family, tick_step=step, value_labels=labelled,
                          position="nonmidpoint", pair_kind="value_change", image_path=path,
                          image_sha256=digest(folder / path), unit=source.unit, answer_type="integer")
            rows.append(dict(common, case_id=key, pair_id=pair, task="difference", question=question,
                             labels=list(source.labels), values=values, color=color, operand_labels=labels,
                             operands=[values[high], values[low]], expected=values[high] - values[low]))
            for name, index in (("high", high), ("low", low)):
                label = source.labels[index]
                probes.append(dict(common, case_id=f"{key}-{name}", pair_id=f"{pair}-{name}", task="read",
                                   read_label=label, question=PROMPTS["read"].format(high=label, unit=source.unit),
                                   expected=values[index]))
    overlaps = audit(rows, probes)
    files = {"manifest.jsonl": rows, "probes.jsonl": probes, "combined.jsonl": rows + probes}
    return {
        "python": platform.python_version(), "pillow": PIL.__version__, "font_sha256": digest(font),
        "sources_sha256": {name: digest(ROOT / name) for name in (
            "build_point_dev.py", "build_gap_dev.py", "build_difference_v3.py", "build_difference_v2.py",
            "build_release_data.py", "score_dev.py", "score_difference_v2.py")},
        "files_sha256": {name: write_rows(folder / name, items) for name, items in files.items()},
        "main": len(rows), "probes": len(probes), "scenes": scenes, "prompts": PROMPTS,
        "variant_bits": ["target_changed", "distractor_changed"],
        "intersections_with_v3_and_gap_train_dev": overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = build(args.output, args.font)
    path = args.output / "data-receipt.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path, digest(path))


if __name__ == "__main__":
    main()
