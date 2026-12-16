"""Render the 24 paired diagnostic series without counting shared text twice."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from build_short_contrast import check, read
from score_response_v4 import archive

ARMS = ("base", "local")
VIEWS = ("axis", "labels")


def cells(row):
    for arm in ARMS:
        answers = row[arm]
        for question in ("direct", "given"):
            for view in VIEWS:
                yield answers[view][question]
        yield answers["named"]
        yield answers["calc"]


def matrix(folder):
    rows = read(folder / "paired.jsonl")
    check(len(rows) == 24, "expected 24 series")
    results = []
    for i, row in enumerate(rows):
        step = 10 if i < 12 else 20
        series = f"values-v9-{i // 3 + 1:02d}-{'mcp'[i % 3]}"
        high, low = row["operands"]
        check(row["series_id"] == series and row["tick_step"] == step, "unexpected series order")
        check(high - low == row["expected"] == step // 2 + i % 3 - 1, "invalid difference")
        results.append(list(cells(row)))
        for answer in results[-1]:
            value = answer["observed"]
            check(type(answer["correct"]) is bool and (value is None or type(value) is int),
                  "invalid scored value")
            check(not answer["correct"] or value == row["expected"], "incorrect positive")

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1120" width="1000" height="1120" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">同一组数值，基座与 v8 LoRA 在六种条件下的差值回答</title>',
        '<desc id="desc">每组三行固定低点，高点每次加一。两种图表各比较直接问与提供真值。'
        '最后两列无图，分别保留名称和直接给出算式。错误加下划线。</desc>',
        '<rect width="1000" height="1120" fill="#f8fafb"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, label, size=16, color="#162c3a", weight=400, align="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}">{escape(str(label))}</text>')

    def box(x, y, w, h, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}"/>')

    text(22, 36, "把两个读数写进题干后，差值答对了吗？", 24, weight=700, align="start")
    text(22, 65, "每格为模型回答。绿底表示数值和单位都正确，橙底下划线表示错误，横线表示无法解析。", 16,
         "#496172", align="start")
    columns = []
    for start, name, color in ((228, "基座", "#294e6a"), (614, "v8 LoRA · local", "#215e61")):
        box(start, 82, 364, 32, color)
        text(start + 182, 104, name, 17, "#ffffff", 600)
        for j, heading in enumerate(("看图直接问", "看图给真值", "仅文字")):
            x = start + 124 * j
            box(x, 119, 116, 28, "#e3ebf1")
            text(x + 58, 139, heading, 15, "#294e6a", 600)
            for offset, label in zip((28, 88), ("无标", "有标") if j < 2 else ("带名称", "算式")):
                columns.append(x + offset)
                text(x + offset, 168, label, 15)
    text(55, 168, "序列", 15)
    text(151, 168, "真实算式", 15)
    text(209, 197, "每列答对题数（共 24 题）", 15, "#294e6a", 600, "end")
    for j, x in enumerate(columns):
        text(x, 197, sum(r[j]["correct"] for r in results), 18, "#294e6a", 700)

    for i, (row, answers) in enumerate(zip(rows, results, strict=True)):
        y = 242 + 32 * i + 6 * (i // 3) + 32 * (i // 12)
        if i % 12 == 0:
            box(20, y - 32, 960, 28, "#dfe9f4")
            text(32, y - 12, f'每格 {row["tick_step"]} 个单位', 15, "#1c4665", 600, "start")
        elif i % 3 == 0:
            svg.append(f'<path d="M20 {y-3}H980" stroke="#b6c9d1"/>')
        text(55, y + 22, row["series_id"].removeprefix("values-v9-"), 15, "#496172")
        high, low = row["operands"]
        text(151, y + 22, f'{high} − {low} = {row["expected"]}', 16, "#1c4665", 600)
        for x, answer in zip(columns, answers, strict=True):
            value = answer["observed"]
            ok = answer["correct"]
            bg, fg = ("#d6f1e8", "#095946") if ok else ("#fbe8e1", "#8e3120")
            box(x - 26, y + 2, 52, 28, bg)
            text(x, y + 21, "—" if value is None else value, 16, fg, 600)
            if not ok:
                svg.append(f'<path d="M{x-10} {y+25}h20" stroke="{fg}" stroke-width="1.5"/>')
    text(22, 1101, "无标与有标指图上是否印出数值。每组三题只改变高点。每个模型对每行的两种纯文字题各答一次。", 15,
         "#496172", align="start")
    svg.append("</g></svg>")
    data = ("\n".join(svg) + "\n").encode("utf-8")
    ElementTree.fromstring(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    folder = args.root / "scores"
    archive(folder, {"matrix.svg": matrix(folder)}, args.replay)
