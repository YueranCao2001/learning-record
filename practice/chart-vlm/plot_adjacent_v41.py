"""Render only the 16 original-scale v41 scenes from a scored study."""
import argparse
from collections import Counter
from html import escape
from pathlib import Path

from transfer_layout_v19 import archive, check, load

MODELS = (("parent", "v35", 420), ("vision", "v40", 665))
VARIANTS = ("anchor", "high", "low")
INK, DIM = "#142D45", "#435C71"
GREEN, BLUE, RUST = "#006C55", "#2058AF", "#AF4700"


def cells(study):
    scenes = sorted((s for s in study["scenes"] if s["step"] in (10, 20)), key=lambda s: s["scene"])
    check(Counter(s["step"] for s in scenes) == {10: 8, 20: 8} and
          len({s["scene"] for s in scenes}) == 16, "wrong primary panel")
    result = {}
    for model, _, _ in MODELS:
        counts = Counter()
        for scene in scenes:
            anchor = scene["images"]["anchor"]["models"][model]["values"]["diff"]
            for variant in VARIANTS:
                image = scene["images"][variant]
                truth, score = image["truth"], image["models"][model]
                values = score["values"]
                value = values["diff"]
                check(value is None or type(value) is int, "bad answer")
                both = all(values[r] == truth[r] for r in ("high", "low"))
                hit = value == truth["diff"]
                check(hit == score["direct"] and both == score["both"] and
                      (hit and both) == score["all_three"], "answer flags disagree")
                follows = False
                if variant != "anchor":
                    delta = truth["diff"] - scene["images"]["anchor"]["truth"]["diff"]
                    follows = value is not None and anchor is not None and value-anchor == delta
                    check(delta == scene["delta"] and follows == scene["moves"][variant][model]["gap_exact"],
                          "movement mismatch")
                counts.update(both=both, direct=hit, all_three=both and hit, gap_exact=follows)
                result[scene["scene"], model, variant] = value, both, hit, follows
        summary = study["primary"]["overall"][model]
        moves = study["primary"]["movement"][model]
        check(summary["n"] == 48 and moves["n"] == 32 and moves["gap_exact"] == counts["gap_exact"]
              and all(summary[k] == counts[k] for k in ("both", "direct", "all_three")), "summary mismatch")
    return scenes, result


def render(study):
    scenes, data = cells(study)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="812" height="922" viewBox="0 0 812 922" '
           'font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif" text-anchor="middle">',
           '<title>主组 16 个场景的真实差值、v35 与 v40 直接回答</title>']

    def box(x, y, w, h, color, r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def text(x, y, value, size=15, color=INK, bold=False, align="middle"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(str(value))}</text>')

    def tick(x, y):
        out.append(f'<path d="M{x-4} {y}l3 3 6 -7" fill="none" stroke="{GREEN}" stroke-width="2.3"/>')

    def dot(x, y):
        out.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{BLUE}"/>')

    box(0, 0, 812, 922, "#FFFFFF")
    text(22, 35, "移动一个端点后，求差答案跟着变了吗？", 23, INK, True, "start")
    text(790, 34, "v41  /  主组 16 个场景", 15, DIM, False, "end")
    box(19, 51, 774, 99, "#F0F5FA", 8)
    for x, title in zip((82, 221, 372, 522, 687), ("模型", "两端都读对", "直接求差正确", "三问全对", "差值变化量正确")):
        text(x, 75, title, 15, DIM)
    for j, (model, label, _) in enumerate(MODELS):
        y = 105 + 31*j
        text(82, y, label, 17, INK, True)
        summary = study["primary"]["overall"][model]
        for k, x in zip(("both", "direct", "all_three"), (221, 372, 522)):
            text(x, y, f"{summary[k]} / 48", 17, INK, True)
        text(687, y, f'{study["primary"]["movement"][model]["gap_exact"]} / 32', 17, INK, True)
    text(22, 178, "每组独立改动两次，分别抬高高点或降低低点。每次都和原图比较，单位为人。", 15, DIM, False, "start")
    tick(29, 201)
    dot(157, 201)
    box(320, 200, 24, 3, RUST, 1)
    for x, key in ((46, "差值答对"), (171, "两个点都读对"), (353, "差值变化量正确，答值仍可能错误"), (660, "—   无有效答值")):
        text(x, 206, key, 15, INK, False, "start")

    for x, width, title in ((19, 132, "场景"), (152, 147, "真实差值"), (300, 240, "v35   直接回答"),
                             (541, 252, "v40   直接回答")):
        box(x, 225, width, 31, INK)
        text(x+width//2, 246, title, 15, "#FFFFFF", True)
    for x, key in ((41, "组"), (80, "图"), (125, "步长")):
        text(x, 278, key, 14, DIM)
    for x, dx in ((225, 49), (420, 78), (665, 78)):
        for i, title in enumerate(("原图", "高点升", "低点降")):
            text(x+(i-1)*dx, 278, title, 14, DIM)

    for j, scene in enumerate(scenes):
        y = 305 + 38*j
        if j % 2 == 0:
            box(19, y-18, 774, 38, "#F5F8FB")
        if j == 8:
            box(19, y-19, 774, 2, "#B7C9D7")
        for x in (151, 299, 540):
            box(x, y-18, 1, 38, "#CCD9E3")
        text(41, y+6, f'{scene["scene"]:02}', 15, INK, True)
        text(80, y+6, {"bar": "柱", "line": "线"}[scene["chart"]], 15, DIM)
        text(125, y+6, scene["step"], 15, DIM)
        for i, variant in enumerate(VARIANTS):
            text(225+49*(i-1), y+6, scene["images"][variant]["truth"]["diff"], 17, INK, True)
            for model, _, center in MODELS:
                x = center+78*(i-1)
                value, both, hit, follows = data[scene["scene"], model, variant]
                if hit:
                    box(x-34, y-13, 68, 27, "#D7F2E8", 5)
                    tick(x-24, y)
                if both:
                    dot(x+25, y)
                if follows:
                    box(x-15, y+12, 30, 3, RUST, 1)
                text(x, y+6, value if value is not None else "—", 17, GREEN if hit else INK, hit)
    out.append("</svg>")
    return ("\n".join(out)+"\n").encode("utf-8")


def plot(root, replay):
    folder = root / "scores"
    archive(folder, {"responses.svg": render(load(folder/"study.json"))}, replay)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    plot(args.root, args.replay)
