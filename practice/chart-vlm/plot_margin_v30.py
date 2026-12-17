"""Compact SVG for the seen-panel v30 diagnostic. No files or external resources."""
from xml.etree import ElementTree as ET


def svg(data):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height="810",
                      viewBox="0 0 840 810", role="img")
    ET.SubElement(root, "title").text = "v30 跨刻度求差与读数变化"
    ET.SubElement(root, "desc").text = "分别列出旧图上每组正确题数，以及 margin 相对起点、普通组的新增与失去题数。"
    g = ET.SubElement(root, "g", {"font-family": "Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"})
    ink, muted, green, red = "#142F44", "#456075", "#006657", "#A1361B"
    arms = ("parent", "plain", "margin")

    def box(x, y, w, h, fill):
        ET.SubElement(g, "rect", x=str(x), y=str(y), width=str(w), height=str(h), rx="4", fill=fill)

    def text(x, y, value, size=15, color=ink, bold=False, anchor="middle"):
        ET.SubElement(g, "text", {"x": str(x), "y": str(y), "font-size": str(size), "fill": color,
                      "font-weight": "700" if bold else "400", "text-anchor": anchor}).text = str(value)

    def header(y, centers, titles):
        box(24, y, 792, 35, ink)
        for x, title in zip(centers, titles, strict=True):
            text(x, y+23, title, 14, "#FFFFFF", True)

    box(0, 0, 840, 810, "#FFFFFF")
    text(24, 39, "差值不到一格时，模型答对了多少题？", 25, ink, True, "start")
    text(816, 39, "v30  /  已见题复查", 15, muted, False, "end")
    text(24, 72, "16 组数列各问三道求差题，再分别看无标注图和全标注图。每个版本有 38 题小于一格、10 题至少一格。",
         14, muted, False, "start")
    first = (121, 260, 355, 450, 584, 736)
    header(93, first, ("求差条件", "起点 align", "普通组 plain", "margin", "相对起点", "相对普通组"))
    info = (("axis", "无标注"), ("labels", "全标注"), ("both_views", "两版都答对"))
    for i, (view, title) in enumerate(info):
        for j, (bucket, label) in enumerate((("sub_tick", "小于一格"), ("at_least_one", "至少一格"))):
            y = 153 + (2*i+j)*35
            panel = data["both_views"][bucket] if i == 2 else data["gaps"][view][bucket]
            field = "both_correct" if i == 2 else "correct"
            totals = {m: panel["models"][m][field] for m in arms}
            if not j:
                box(24, y-23, 792, 33, "#EAF2FB")
            text(first[0], y, f"{title} · {label}", 14, ink, not j)
            for x, m in zip(first[1:4], arms, strict=True):
                text(x, y, f'{totals[m]} / {panel["n"]}', 15, ink, m == "margin")
            for x, m in zip(first[4:], arms[:2], strict=True):
                d = panel["comparisons"][m+"_to_margin"]
                if d["gained"]-d["lost"] != totals["margin"]-totals[m]:
                    raise ValueError("paired delta mismatch")
                text(x-26, y, f'+{d["gained"]}', 16, green, True)
                text(x+26, y, f'−{d["lost"]}', 16, red, True)
    text(24, 369, "绿色加号表示 margin 新增答对，红色减号表示失去正确答案。两版都答对要求同一道题在两版图上均正确。",
         14, muted, False, "start")
    text(24, 411, "读对单点和算对三道差值，是两项独立检查", 21, ink, True, "start")
    second = (84, 180, 302, 438, 590, 739)
    header(431, second, ("图表", "模型", "读对单点 / 48", "直接求差对 / 48", "三差全对 / 16", "自洽但错 / 16"))
    for i, (view, name) in enumerate(info[:2]):
        for j, (m, label) in enumerate(zip(arms, ("align", "plain", "margin"), strict=True)):
            y = 491 + (3*i+j)*33
            row = data["groups"][view][m]
            if j == 2:
                box(24, y-22, 792, 31, "#EAF2FB")
            values = (name, label, row["read_correct"], row["direct_correct"], row["triad_correct"],
                      row["consistent_wrong"])
            for x, value in zip(second, values, strict=True):
                text(x, y, value, 15, ink, j == 2)
    box(24, 683, 792, 68, "#F0F5F8")
    text(38, 711, "每张图独立问三个点的值和三道差值。自洽但错指两段差值之和等于总差，但至少一道答案错误。",
         14, ink, False, "start")
    text(38, 737, "求差和读数均核对整数及单位。分母 48 表示题数，16 表示图数。", 14, ink, False, "start")
    text(24, 784, "复用 v29 的 192 道旧题，结果只用于分析，不能替代新图迁移验收。", 14, muted, False, "start")
    return ET.tostring(root, encoding="utf-8") + b"\n"
