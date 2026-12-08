"""Render the open development pairs for Chinese chart question answering."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class ChartPair:
    chart_type: str
    title: str
    unit: str
    labels: tuple[str, ...]
    values: tuple[int, ...]
    question: str
    task: str
    indices: tuple[int, ...]
    changed_values: tuple[int, ...] | None = None

    def answer(self, values: tuple[int, ...]) -> int | str:
        if self.task == "read":
            return values[self.indices[0]]
        if self.task == "increase":
            start, end = self.indices
            return values[end] - values[start]
        if self.task == "highest":
            highest = max(values[index] for index in self.indices)
            winners = [index for index in self.indices if values[index] == highest]
            if len(winners) != 1:
                raise ValueError(f"Question must have one highest category: {self.question}")
            return self.labels[winners[0]]
        raise ValueError(f"Unknown task: {self.task}")


PAIRS = (
    ChartPair(
        "bar", "各款书签销量", "件", ("松木", "竹叶", "海浪", "月影"),
        (20, 35, 15, 45), "竹叶书签的销量是多少件？", "read", (1,),
        (20, 25, 15, 45),
    ),
    ChartPair(
        "bar", "各区包裹件数", "件", ("北区", "南区", "西区", "东区"),
        (40, 30, 20, 35), "哪个区的包裹件数最多？", "highest", (0, 1, 2, 3),
        (40, 45, 20, 35),
    ),
    ChartPair(
        "line", "一周前五天借阅量", "册", ("周一", "周二", "周三", "周四", "周五"),
        (15, 25, 30, 20, 40), "周四的借阅量是多少册？", "read", (3,),
        (15, 25, 30, 35, 40),
    ),
    ChartPair(
        "line", "展厅访客人数", "人", ("周一", "周二", "周三", "周四", "周五"),
        (15, 40, 20, 25, 35), "周二和周五哪一天访客更多？", "highest", (1, 4),
        (15, 30, 20, 25, 35),
    ),
    ChartPair(
        "bar", "四个站点的租车数", "辆", ("南门", "西桥", "书院", "湖亭"),
        (15, 30, 25, 40), "湖亭站点比南门站点多租出多少辆车？", "increase", (0, 3),
    ),
    ChartPair(
        "bar", "四种果汁的售出杯数", "杯", ("橙汁", "苹果汁", "梨汁", "桃汁"),
        (30, 25, 15, 45), "哪种果汁售出的杯数最多？", "highest", (0, 1, 2, 3),
    ),
    ChartPair(
        "line", "展览预约人数", "人", ("周一", "周二", "周三", "周四", "周五"),
        (15, 20, 25, 35, 45), "从周二到周五，预约人数增加了多少人？", "increase", (1, 4),
    ),
    ChartPair(
        "line", "社区图书捐赠量", "册", ("周一", "周二", "周三", "周四", "周五"),
        (25, 15, 45, 40, 30), "哪一天收到的图书最多？", "highest", (0, 1, 2, 3, 4),
    ),
)


WIDTH, HEIGHT = 720, 440
LEFT, TOP, RIGHT, BOTTOM = 100, 112, 660, 350
MAX_VALUE = 50
COLORS = ("#2563A8", "#AF551D")
TEXT = "#202C3A"


def value_y(value: int) -> int:
    return BOTTOM - round(value * (BOTTOM - TOP) / MAX_VALUE)


def render_chart(
    pair: ChartPair, values: tuple[int, ...], color: str, font_path: Path, target: Path,
) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(str(font_path), 31)
    label_font = ImageFont.truetype(str(font_path), 22)
    tick_font = ImageFont.truetype(str(font_path), 16)

    draw.text((WIDTH // 2, 46), pair.title, font=title_font, fill=TEXT, anchor="mm")
    draw.text((LEFT, 84), f"单位：{pair.unit}", font=label_font, fill=TEXT, anchor="lm")

    for tick in range(0, MAX_VALUE + 1, 5):
        y = value_y(tick)
        if tick % 10 == 0:
            draw.line((LEFT, y, RIGHT, y), fill="#CFD7E1", width=1)
            draw.text((LEFT - 14, y), str(tick), font=tick_font, fill=TEXT, anchor="rm")
        else:
            draw.line((LEFT, y, RIGHT, y), fill="#E9EDF2", width=1)

    draw.line((LEFT, TOP, LEFT, BOTTOM, RIGHT, BOTTOM), fill="#687689", width=2)
    slot_width = (RIGHT - LEFT) / len(pair.labels)
    xs = [round(LEFT + (index + 0.5) * slot_width) for index in range(len(pair.labels))]
    for x, label in zip(xs, pair.labels, strict=True):
        draw.text((x, BOTTOM + 24), label, font=label_font, fill=TEXT, anchor="mm")

    points = [(x, value_y(value)) for x, value in zip(xs, values, strict=True)]
    if pair.chart_type == "bar":
        for x, y in points:
            draw.rectangle((x - 31, y, x + 31, BOTTOM - 1), fill=color)
    elif pair.chart_type == "line":
        draw.line(points, fill=color, width=5)
        for x, y in points:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline="#FFFFFF", width=1)
    else:
        raise ValueError(f"Unknown chart type: {pair.chart_type}")

    image.save(target, format="PNG")


def build(output: Path, font: Path) -> int:
    if not font.is_file():
        raise FileNotFoundError(f"Chinese font file unavailable: {font}. Set --font explicitly.")
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, pair in enumerate(PAIRS, start=1):
        pair_id = f"dev-{i:02d}"
        if pair.changed_values is None:
            pair_kind = "palette_change"
            variants = ((pair.values, COLORS[0]), (pair.values, COLORS[1]))
        else:
            pair_kind = "value_change"
            variants = ((pair.values, COLORS[0]), (pair.changed_values, COLORS[0]))
            if pair.answer(pair.values) == pair.answer(pair.changed_values):
                raise ValueError(f"Value change leaves the expected answer unchanged: {pair_id}")

        for suffix, (values, color) in zip(("a", "b"), variants, strict=True):
            case_id = f"{pair_id}-{suffix}"
            image_path = Path("images", f"{case_id}.png")
            render_chart(pair, values, color, font, output / image_path)
            expected = pair.answer(values)
            records.append({
                "case_id": case_id,
                "pair_id": pair_id,
                "pair_kind": pair_kind,
                "chart_type": pair.chart_type,
                "question": pair.question,
                "answer_type": "integer" if isinstance(expected, int) else "label",
                "expected": expected,
                "unit": pair.unit if isinstance(expected, int) else None,
                "image_path": image_path.as_posix(),
                "image_sha256": hashlib.sha256((output / image_path).read_bytes()).hexdigest(),
            })

    with (output / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as manifest:
        for record in records:
            manifest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(records)


def main() -> None:
    default_font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for manifest and images")
    parser.add_argument("--font", type=Path, default=default_font, help="Path to a font with Chinese glyphs")
    args = parser.parse_args()
    count = build(args.output, args.font)
    print(f"Wrote {count} open development chart cases to {args.output / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
