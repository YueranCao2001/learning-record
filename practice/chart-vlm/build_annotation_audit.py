"""Build matched axis-only and value-labelled synthetic chart probes."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import random

import PIL
from PIL import Image, ImageChops, ImageDraw

from build_release_data import Layout, Source, get_font, render


SEED = 2026120901
CONDITIONS = {"axis_only": False, "value_labels": True}
SERIES_COLOR = {"bar": "#375986", "line": "#953946"}
SOURCES = {
    "bar": (
        Source("annotation-reeds", "各区芦竹样本数量", "株", ("暗渠", "浅湾", "草洲", "旧桥", "白沙")),
        Source("annotation-tile", "库房入库砖瓦数量", "块", ("青瓦", "灰砖", "红砖", "小方瓦", "素白砖")),
        Source("annotation-spools", "储物架上各色线轴数量", "轴", ("藕紫", "海青", "赭红", "霜白", "石绿")),
        Source("annotation-cable", "机房备品线缆数量", "条", ("光纤线", "音频线", "同轴线", "电源线", "测试线")),
        Source("annotation-paper", "装订台各类票据数量", "张", ("青联", "红联", "黄联", "紫联", "白联")),
        Source("annotation-polymer", "样品柜材料样本数量", "袋", ("微珠", "薄膜", "纤维", "细粒", "粗粒")),
    ),
    "line": (
        Source("annotation-drying", "晾样过程收回的样本数", "件", ("入室", "静置", "翻样", "复秤", "归架")),
        Source("annotation-queue", "站点各批实际领取人数", "人", ("甲批", "乙批", "丙批", "丁批", "戊批")),
        Source("annotation-rain", "步道各期观测记录数", "次", ("初雨", "小潮", "雨歇", "晴段", "夜巡")),
        Source("annotation-rehearsal", "排练各环节借出谱夹数", "个", ("点名", "分声部", "通排", "停歇", "谢幕")),
        Source("annotation-inventory", "滚动盘点阶段的采集量", "箱", ("分区", "扫签", "中核", "复盘", "结账")),
        Source("annotation-lens", "检验台各时段完工数量", "片", ("开站", "初班", "午班", "换班", "关站")),
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pixels(axis_path, labelled_path, layout, values, font):
    with Image.open(axis_path) as axis, Image.open(labelled_path) as labelled:
        delta = ImageChops.difference(axis, labelled)
    red, green, blue = delta.split()
    peak_channel = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    changed_pixels = delta.width * delta.height - peak_channel.histogram()[0]
    draw = ImageDraw.Draw(delta)
    left, top, right, bottom = layout.plot
    scale = (bottom - top) / layout.top_tick
    gap = (right - left) / len(values)
    for index, value in enumerate(values):
        x = left + round((index + 0.5) * gap)
        y = bottom - round(value * scale) - 15
        l, t, r, b = draw.textbbox((x, y), str(value), font=get_font(font, 17), anchor="mm", stroke_width=2)
        if not delta.crop((l, t, r, b)).getbbox():
            raise ValueError("An expected data label did not change any pixel")
        draw.rectangle((l, t, r - 1, b - 1), fill=(0, 0, 0))
    if delta.getbbox():
        raise ValueError("Matched images differ outside the value label footprints")
    return changed_pixels


def build(output, font):
    (output / "images").mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    rows, pixel_checks = [], []
    for chart_type, sources in SOURCES.items():
        for slot, source in enumerate(sources):
            scenario_id = f"annotate-{len(pixel_checks) + 1:02d}"
            tick_step = (10, 20)[slot % 2]
            layout = Layout("annotation-matched-audit", (756, 464), (102, 126, 708, 374),
                            tick_step, 8 * tick_step, False, True, "#F6F8F4")
            values = rng.sample(range(tick_step, layout.top_tick, tick_step), len(source.labels))
            a, b = rng.sample(range(len(values)), k=2)
            high, low = (a, b) if values[a] > values[b] else (b, a)
            high_name, low_name = source.labels[high], source.labels[low]
            prompts = (
                ("operand_high", f"请读出图中「{high_name}」的数据，回答多少{source.unit}。", values[high]),
                ("operand_low", f"请读出图中「{low_name}」的数据，回答多少{source.unit}。", values[low]),
                ("difference", f"图中「{high_name}」比「{low_name}」多多少{source.unit}？", values[high] - values[low]),
            )
            images = {}
            for condition, annotate in CONDITIONS.items():
                image_path = f"images/{scenario_id}-{condition}.png"
                image = output / image_path
                images[condition] = image
                render(image, chart_type, source, replace(layout, annotate=annotate), values,
                       SERIES_COLOR[chart_type], font)
                image_hash = digest(image)
                for task, question, expected in prompts:
                    rows.append({
                        "case_id": f"{scenario_id}-{condition}-{task}", "scenario_id": scenario_id,
                        "chart_type": chart_type, "condition": condition, "task": task,
                        "answer_type": "integer", "question": question, "expected": expected, "unit": source.unit,
                        "image_path": image_path, "image_sha256": image_hash, "tick_step": tick_step,
                        "source_group": source.group,
                    })
            pixel_checks.append({"scenario_id": scenario_id, "changed_pixels": verify_pixels(
                images["axis_only"], images["value_labels"], layout, values, font,
            )})

    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
                        encoding="utf-8", newline="\n")
    source = Path(__file__).with_name("build_release_data.py")
    receipt = {
        "generator_sha256": digest(Path(__file__)), "renderer_sha256": digest(source),
        "font_sha256": digest(font), "font_filename": font.name, "python": platform.python_version(),
        "pillow": PIL.__version__, "seed": SEED, "manifest_sha256": digest(manifest),
        "cases": len(rows), "scenarios": len(pixel_checks), "distinct_images": len({r["image_sha256"] for r in rows}),
        "case_counts_by_condition": dict(Counter(row["condition"] for row in rows)),
        "case_counts_by_chart": dict(Counter(row["chart_type"] for row in rows)),
        "case_counts_by_tick_step": dict(Counter(row["tick_step"] for row in rows)),
        "pixel_invariant": "Every pair differs only inside its five numeric text footprints, including the glyph outline.",
        "pixel_checks": pixel_checks,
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
