"""Build single-image chart comparisons with values between the major ticks."""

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


SEED = 2026121001
SERIES_COLOR = {"bar": "#405F88", "line": "#9A4161"}
SOURCES = {
    "bar": (
        Source("offgrid-flasks", "检验室各类烧瓶数量", "只", ("锥口瓶", "梨形瓶", "三颈瓶", "平底瓶", "蒸馏瓶")),
        Source("offgrid-clips", "档案柜备件盘点", "枚", ("铜书夹", "细纸针", "圆别针", "塑料夹", "扁书签")),
        Source("offgrid-sand", "样品房各类岩砂包数", "包", ("河岸砂", "页岩屑", "砾石末", "云母砂", "玄武砂")),
        Source("offgrid-stencils", "库中各模具补货量", "副", ("燕尾模", "波纹模", "梨花模", "方格模", "环形模")),
        Source("offgrid-labels", "陶窑各色试片数量", "片", ("松青", "鱼灰", "栗褐", "葵橙", "米黄")),
        Source("offgrid-washers", "装配台各类垫圈数量", "个", ("凹面圈", "锥形圈", "螺旋圈", "方孔圈", "齿面圈")),
        Source("offgrid-herbs", "种苗柜香草幼苗数量", "株", ("罗勒苗", "香蜂草", "莳萝苗", "马郁兰", "冬香薄荷")),
        Source("offgrid-books", "文献室各册别到货量", "册", ("竹编册", "舟模册", "朱印册", "古拓册", "画谱册")),
    ),
    "line": (
        Source("offgrid-frames", "拼展流程周转框数量", "套", ("开箱", "排位", "钉合", "连测", "封边")),
        Source("offgrid-trolleys", "馆内各时段转运车数量", "辆", ("晨交接", "入库中", "中段后", "返库前", "末次运")),
        Source("offgrid-packages", "理件站各时段托盘数量", "盘", ("集拢", "码放", "校签", "轮检", "终封")),
        Source("offgrid-label-count", "挂签流程核验量", "张", ("配底", "取签", "分挂", "试挂", "复签")),
        Source("offgrid-jars", "涂试过程留样瓶数量", "瓶", ("净台", "初涂", "层叠", "阴干", "收清")),
        Source("offgrid-routes", "步测时各站复核次数", "次", ("备表", "东行", "过岭", "回线", "销记")),
        Source("offgrid-boxes", "分箱各环节记录箱数", "箱", ("卸台", "理样", "并箱", "封箱", "移架")),
        Source("offgrid-tubes", "打样各批验收试管数", "支", ("薄批", "直批", "斜批", "深批", "末批")),
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output, font):
    (output / "images").mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    rows, scenarios = [], []
    design = tuple(product((10, 20), ("midpoint", "nonmidpoint"), (1, 2)))
    for chart_type, sources in SOURCES.items():
        for source, (tick_step, offset_kind, _) in zip(sources, design, strict=True):
            scenario_id = f"offgrid-{len(scenarios) + 1:02d}"
            layout = Layout("offgrid-difference", (778, 478), (109, 131, 731, 389),
                            tick_step, 8 * tick_step, False, True, "#F4F7FA")
            bands = rng.sample(range(1, 7), len(source.labels))
            offsets = [tick_step // 2] if offset_kind == "midpoint" else [
                i for i in range(1, tick_step) if i != tick_step // 2
            ]
            values = [band * tick_step + rng.choice(offsets) for band in bands]
            y_pixels = [layout.plot[3] - round(value * (layout.plot[3] - layout.plot[1]) / layout.top_tick)
                        for value in values]
            if (not all(value % tick_step in offsets for value in values)
                    or len(set(y_pixels)) != len(values)):
                raise ValueError(f"Invalid off-grid geometry for {scenario_id}")
            first, second = rng.sample(range(len(values)), 2)
            high, low = (first, second) if values[first] > values[second] else (second, first)
            high_name, low_name = source.labels[high], source.labels[low]
            prompts = (
                ("operand_high", f"请读出图中「{high_name}」的数据，回答多少{source.unit}。", values[high]),
                ("operand_low", f"请读出图中「{low_name}」的数据，回答多少{source.unit}。", values[low]),
                ("difference", f"图中「{high_name}」比「{low_name}」多多少{source.unit}？", values[high] - values[low]),
            )
            image_path = f"images/{scenario_id}.png"
            image = output / image_path
            render(image, chart_type, source, layout, values, SERIES_COLOR[chart_type], font)
            image_sha = digest(image)
            for task, question, expected in prompts:
                rows.append({
                    "case_id": f"{scenario_id}-{task}", "scenario_id": scenario_id,
                    "chart_type": chart_type, "tick_step": tick_step, "offset_kind": offset_kind,
                    "task": task, "answer_type": "integer", "question": question, "expected": expected,
                    "unit": source.unit, "image_path": image_path, "image_sha256": image_sha,
                })
            scenarios.append({
                "scenario_id": scenario_id, "chart_type": chart_type, "tick_step": tick_step,
                "offset_kind": offset_kind, "source_group": source.group, "unit": source.unit,
                "labels": source.labels, "values": values, "target_indices": {"high": high, "low": low},
                "y_pixels": y_pixels,
            })

    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
                        encoding="utf-8", newline="\n")
    source = Path(__file__).with_name("build_release_data.py")
    receipt = {
        "generator_sha256": digest(Path(__file__)), "renderer_sha256": digest(source),
        "font_sha256": digest(font), "font_filename": font.name, "python": platform.python_version(),
        "pillow": PIL.__version__, "seed": SEED, "manifest_sha256": digest(manifest), "cases": len(rows),
        "scenarios": len(scenarios), "distinct_images": len({row["image_sha256"] for row in rows}),
        "scenarios_by_cell": dict(Counter(f"{row['chart_type']}/{row['tick_step']}/{row['offset_kind']}"
                                          for row in scenarios)),
        "scenario_details": scenarios,
    }
    (output / "data-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or not args.font.is_file():
        parser.error("Use a new output directory and a readable Simplified Chinese font")
    receipt = build(args.output, args.font)
    print(f"{receipt['cases']} cases, {receipt['distinct_images']} images, manifest {receipt['manifest_sha256']}")


if __name__ == "__main__":
    main()
