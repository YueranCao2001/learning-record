"""Render the four v11 difference routes side by side for matching chart pairs."""
import argparse
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from build_short_contrast import check
from score_dev import read_cases
from score_response_v4 import archive


SCENES = range(1, 17)
INK, MUTED = "#173348", "#486579"
CORRECT, WRONG = ("#d6f1e8", "#095946"), ("#fbe8e1", "#8e3120")


def paired(rows, pixels):
    check(rows.keys() == pixels.keys(), "unmatched pixel results")
    charts, values = {}, {}
    for key, row in rows.items():
        scene, labels = row["scene"], row["value_labels"]
        check(type(scene) is int and scene in SCENES and type(labels) is bool, "bad chart group")
        check((scene, labels) not in charts, "repeated chart group")
        high, middle, low = row["triplet"]
        target = row["expected"]
        reference = (high, middle, low, target)
        check(all(type(v) is int for v in reference) and high > middle > low and high - low == target,
              "invalid reference values")
        check(values.setdefault(scene, reference) == reference, "values changed between views")
        pixel = pixels[key]
        check(type(pixel["used"]) is bool, "missing pixel decision")
        answers = [row["local"][route] for route in ("direct", "sum", "program")] + [pixel["final"]]
        for answer in answers:
            n, ok = answer["observed"], answer["correct"]
            check((n is None or type(n) is int) and type(ok) is bool and (not ok or n == target),
                  "invalid scored answer")
        charts[scene, labels] = answers, pixel["used"]
    check(len(charts) == 2 * len(SCENES), "incomplete paired panel")
    return values, charts


def routes(root):
    refs, charts = paired(read_cases(root/"scores/paired.jsonl"),
                          read_cases(root/"pixel/scores/paired.jsonl"))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 840" width="1040" height="840" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">同图三点对照：哪种方法能算对高点与低点之差？</title>',
        '<desc id="desc">左侧列出三点真实读数与目标差值，右侧按有无数值标注展示四种方法的结果。'
        '每列有十六张图，错误答案带下划线，空心圆表示未采用像素校验。</desc>',
        '<rect width="1040" height="840" fill="#f8fafc"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, label, size=16, color=INK, weight=400, anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{escape(str(label))}</text>')

    def rect(x, y, w, h, fill, radius=4):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')

    text(20, 34, "同图三点对照：哪种方法能算对高点与低点之差？", 24, weight=700, anchor="start")
    text(20, 63, "同一行的两张图只改变数值标注。每组前三列取自 v8 LoRA 的回答，第四列展示加入像素校验后的结果。",
         16, MUTED, anchor="start")
    rect(20, 84, 284, 35, "#dce8f2")
    text(162, 108, "三点读数与目标差值", 17, weight=600)
    for x, label in zip((43, 98, 148, 198, 268), ("图号", "高点", "中点", "低点", "高 − 低"), strict=True):
        text(x, 143, label, 16, MUTED, 600)
    text(294, 173, "各列答对题数", 16, MUTED, 600, "end")

    for i, scene in enumerate(SCENES):
        y = 185 + 34 * i + 5 * (i // 4)
        if i and i % 4 == 0:
            rect(20, y - 4, 1000, 1, "#bacdda", 0)
        text(43, y + 21, f"{scene:02d}", 15, MUTED)
        high, middle, low, target = refs[scene]
        for x, value in zip((98, 148, 198), (high, middle, low), strict=True):
            text(x, y + 21, value)
        rect(234, y + 1, 68, 30, "#dce8f2")
        text(268, y + 22, target, 18, INK, 700)

    for labels, start, title, color in ((False, 320, "无数值标注", "#294e6a"),
                                        (True, 678, "有数值标注", "#215e61")):
        rect(start, 84, 342, 35, color)
        used = sum(charts[scene, labels][1] for scene in SCENES)
        text(start + 171, 108, f"{title}  ·  采用像素校验 {used}/16", 17, "#fff", 600)
        for j, name in enumerate(("直接问", "两段相加", "读数相减", "校验后")):
            x = start + 42 + j * 86
            text(x, 143, name, 16, MUTED, 600)
            correct = sum(charts[scene, labels][0][j]["correct"] for scene in SCENES)
            text(x, 173, f"{correct}/16", 18, color, 700)
            for i, scene in enumerate(SCENES):
                y = 185 + 34 * i + 5 * (i // 4)
                answers, used = charts[scene, labels]
                n, ok = answers[j]["observed"], answers[j]["correct"]
                bg, fg = CORRECT if ok else WRONG
                rect(x - 40, y + 1, 80, 30, bg)
                text(x, y + 21, "—" if n is None else n, 17, fg, 600)
                if not ok:
                    rect(x - 12, y + 25, 24, 2, fg, 0)
                if j == 3 and not used:
                    svg.append(f'<circle cx="{x+30}" cy="{y+10}" r="4" fill="none" stroke="{fg}" stroke-width="1.5"/>')

    rect(20, 757, 1000, 1, "#bacdda", 0)
    text(20, 785, "“两段相加”将高点到中点、中点到低点的两次差值回答相加。“读数相减”先分别读取高点和低点，再相减。",
         16, MUTED, anchor="start")
    text(20, 816, "绿底表示正确，橙底下划线表示错误，横线表示无有效数值。校验后列的空心圆表示该题未采用像素校验。",
         16, MUTED, anchor="start")
    svg.append("</g></svg>")
    data = ("\n".join(svg) + "\n").encode("utf-8")
    ElementTree.fromstring(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    archive(args.root/"scores", {"routes.svg": routes(args.root)}, args.replay)
