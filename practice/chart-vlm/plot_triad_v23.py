"""Render the archived v21 seen-scene audit for v23, without any inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
from xml.etree import ElementTree as ET

GAPS = ("hl", "hm", "ml")
ARMS = ("parent", "cross", "triad")
KEY = {
    "triad_correct": ("全对", "#b7efdf", "#00594c", "✓"),
    "consistent_wrong": ("自洽但错", "#ffe2a1", "#744000", "="),
    "inconsistent": ("不自洽", "#eef2f8", "#354764", "≠"),
    "unusable_triads": ("不可用", "#fbd4dd", "#8a1741", "×"),
}
INK, MUTED, BLUE = "#142a46", "#435973", "#174bb7"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def gaps(values):
    return tuple(values[k] for k in GAPS)


def classify(row, arm):
    """Recompute the three direct answers independently of the point probes."""
    model = row[arm]
    invalid = set(model["invalid"]) | set(model["wrong_unit"])
    values = tuple(v if type(v) is int and k not in invalid else None
                   for k, v in zip(GAPS, gaps(model["values"]), strict=True))
    hl, hm, ml = values
    residual = None if None in values else hm + ml - hl
    exact = values == gaps(row["expected"])
    check(model["residual"] == residual and model["triad_correct"] is exact, "answer drift")
    if residual is None:
        status = "unusable_triads"
    elif exact:
        status = "triad_correct"
    elif residual == 0:
        status = "consistent_wrong"
    else:
        status = "inconsistent"
    return status, values


def grid(report):
    cells = {}
    truth = {}
    for view in ("axis", "labels"):
        rows = report["scenes"][view]
        check(sorted(r["scene"] for r in rows) == list(range(1, 17)), "scene coverage")
        for row in rows:
            scene, expected = row["scene"], row["expected"]
            target = gaps(expected)
            check(all(expected[a] - expected[b] == expected[a+b] > 0 for a,b in GAPS)
                  and truth.setdefault(scene, expected) == expected, "truth mismatch")
            cells[view, scene, "true"] = None, target
            for arm in ARMS:
                cells[view, scene, arm] = classify(row, arm)
        for arm in ARMS:
            counts = Counter(cells[view, i, arm][0] for i in range(1, 17))
            group = report["groups"][view][arm]
            check(all(counts[k] == group[k] for k in KEY), "tally drift")
    return cells


def plot(report):
    cells = grid(report)
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 974" '
             'width="1200" height="974" role="img">',
             '<title>v23 三组模型在 v21 已见场景的三道求差题表现</title>',
             '<desc>每行同一场景，左边无标注，右边全标注。按高减低、高减中、中减低排列。'
             '第 11 行蓝框标出。每格符号与背景色表示三题是否全对、是否自洽。</desc>',
             '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def box(x, y, w, h, color, stroke="none", radius=5):
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                     f'fill="{color}" stroke="{stroke}" stroke-width="2"/>')

    def text(x, y, label, size=18, color=INK, bold=False, anchor="middle"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 500}" '
                     f'fill="{color}" text-anchor="{anchor}">{label}</text>')

    box(0, 0, 1200, 974, "#ffffff", radius=0)
    text(28, 47, "三道求差题，能否同时答对？", 30, INK, True, "start")
    text(1172, 44, "v23   /   v21 已见场景复盘   ·   仅作诊断", 18, MUTED, False, "end")
    text(28, 91, "每格依次为  高−低 (hl)  /  高−中 (hm)  /  中−低 (ml)", 18, INK, False, "start")
    for x, (name, bg, color, mark) in zip((644, 757, 914, 1057), KEY.values(), strict=True):
        box(x, 67, 31, 31, bg)
        text(x+15, 89, mark, 20, color, True)
        text(x+39, 89, name, 18, INK, False, "start")

    for x, view, name in ((28, "axis", "无标注"), (612, "labels", "全标注")):
        box(x, 121, 560, 49, INK, radius=7)
        text(x+16, 154, name, 22, "#ffffff", True, "start")
        text(x+544, 152, "16 个场景   /   48 道独立求差题", 17, "#e6edf8", False, "end")
        text(x+25, 198, "场景", 16, MUTED, True)
        for j, title in enumerate(("真值", *ARMS)):
            text(x+106+129*j, 198, title, 18, INK, True)
        for scene in range(1, 17):
            y = 211 + 38*(scene-1)
            focus = scene == 11
            if focus:
                box(x, y-2, 560, 36, "#eff5ff", BLUE, radius=7)
                box(x+3, y+1, 41, 30, BLUE)
            text(x+24, y+22, f"{scene:02}", 17, "#ffffff" if focus else MUTED, True)
            for j, arm in enumerate(("true", *ARMS)):
                center = x + 106 + 129*j
                status, values = cells[view, scene, arm]
                color = BLUE if focus else INK
                if status:
                    label, bg, color, mark = KEY[status]
                    lines.append(f'<g><title>{name} · 场景 {scene} · {arm} · {label}</title>')
                    box(center-59, y+1, 121, 30, bg)
                    text(center-45, y+23, mark, 18, color, True)
                    center += 10
                for offset, value in zip((-34, 0, 34), values, strict=True):
                    text(center+offset, y+22, value if value is not None else "—", 18, color,
                         focus or not status or status=="triad_correct")
                if status:
                    lines.append("</g>")
        box(x, 828, 560, 43, "#eaf1ff")
        text(x+18, 856, "三题全对场景数", 17, BLUE, True, "start")
        for i, arm in enumerate(ARMS):
            hits = report["groups"][view][arm]["triad_correct"]
            text(x+235+i*129, 856, f"{hits} / 16", 19, BLUE, True)

    text(28, 910, "场景 11", 19, BLUE, True, "start")
    target = cells["labels", 11, "true"][1]
    observed = cells["labels", 11, "triad"][1]
    check(None not in observed, "scene 11 needs three unit-valid answers")
    def equation(t):
        hl, hm, ml = t
        return f"{hm} + {ml} {'=' if hm+ml == hl else '≠'} {hl}"

    text(129, 910, f"全标注图中，真值满足 {equation(target)}。triad 的三次独立回答为 {equation(observed)}。"
                    "（按 hm + ml 与 hl 比较）", 18, INK, False, "start")
    text(28, 949, "自洽要求 hm + ml = hl，全对还要求三个答案和单位都正确。"
                   "缺少有效整数或单位有误时记为不可用。", 17, MUTED, False, "start")
    lines.append("</g></svg>")
    data = ("\n".join(lines)+"\n").encode("utf-8")
    ET.fromstring(data)
    return data


def render(root, replay):
    folder = root / "scores"
    payload = plot(json.loads((folder/"seen.json").read_text(encoding="utf-8")))
    out = folder/"seen.svg"
    if replay:
        check(out.read_bytes() == payload, "replay mismatch: seen.svg")
    else:
        with out.open("xb") as handle:
            handle.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    render(args.root, args.replay)
