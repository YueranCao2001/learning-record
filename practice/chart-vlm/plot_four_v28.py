"""Render the frozen parent on four chart colours. No file or model access."""
from html import escape


COLORS = (("蓝", "#184F79"), ("红", "#913D26"), ("绿", "#206855"), ("紫", "#71428D"))
IDENTITY = ("scene", "tick_step", "position", "operands", "expected", "unit", "question")


def _join(original, alt):
    if len(original) != 24 or len(alt) != 24:
        raise ValueError("expected 24 scenes per panel")
    for i, (q, other) in enumerate(zip(original, alt, strict=True), 1):
        if q["scene"] != i or any(q[k] != other[k] for k in IDENTITY):
            raise ValueError("different question, order or scale")
        high, low = q["operands"]
        if high <= low or high - low != q["expected"] or q["position"] not in ("tick", "midpoint"):
            raise ValueError("invalid scene truth")
        cells = [s["parent"][v] for s in (q, other) for v in ("a", "b")]
        for cell in cells:
            for key, truth in (("diff", high - low), ("high", high), ("low", low)):
                value = cell["values"][key]
                if (value is not None and type(value) is not int) or cell["correct"][key] is not (value == truth):
                    raise ValueError("inconsistent answer")
            if cell["both_reads"] is not (cell["correct"]["high"] and cell["correct"]["low"]):
                raise ValueError("inconsistent endpoint flags")
        yield q, cells


def svg(original, alt):
    """Return a standalone 840px UTF-8 SVG for two lists of paired pilot scenes."""
    rows = list(_join(original, alt))
    hits = [sum(c["correct"]["diff"] for c in cells) for _, cells in rows]
    ink, muted, good, bad = "#142F44", "#49637A", "#006353", "#9B3720"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="1080" '
           'viewBox="0 0 840 1080" role="img">',
           '<title>同题换四种颜色，直接求差和端点读数的变化</title>',
           '<desc>逐行列出真值及蓝、红、绿、紫四图的直接答案。每格右侧两点依次表示高值和低值是否读对。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def rect(x, y, w, h, fill, r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def text(x, y, message, size=15, color=ink, bold=False, anchor="middle"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                   f'font-weight="{700 if bold else 400}">{escape(str(message))}</text>')

    def dot(x, y, ok):
        fill = good if ok else "#FFFFFF"
        out.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{fill}" stroke="{good if ok else muted}" '
                   'stroke-width="1.5"/>')

    rect(0, 0, 840, 1080, "#FFFFFF")
    text(24, 40, "同一道求差题，换色后还能答对吗？", 25, ink, True, "start")
    text(816, 40, "v28  /  起点模型 digit", 15, muted, False, "end")
    text(24, 70, "24 个场景，每题只改变图表颜色。数字为模型直接回答的差值，横线表示答案无效。", 15, muted, False, "start")
    for j, (label, n, fill, color) in enumerate((
            ("四色均对", hits.count(4), "#DEF3EA", good),
            ("部分颜色答对", sum(0 < x < 4 for x in hits), "#E9F0F8", ink),
            ("四色均错", hits.count(0), "#FDEDE5", bad))):
        x = 24 + 267*j
        rect(x, 90, 258, 54, fill, 6)
        text(x+15, 123, label, 16, color, True, "start")
        text(x+241, 124, f"{n} 组", 21, color, True, "end")
    rect(24, 161, 18, 17, "#DEF3EA", 3)
    text(50, 175, "求差对", 14, good, True, "start")
    rect(115, 161, 18, 17, "#FDEDE5", 3)
    text(141, 175, "求差错", 14, bad, True, "start")
    text(233, 175, "两点从左到右表示高值、低值", 14, muted, False, "start")
    dot(454, 170, True)
    text(465, 175, "读对", 14, muted, False, "start")
    dot(519, 170, False)
    text(530, 175, "读错", 14, muted, False, "start")
    text(816, 175, "整 / 半指整刻度或半刻度", 14, muted, False, "end")

    centers = (396, 516, 636, 756)
    for x, label in ((456, "原配色"), (696, "追加配色")):
        text(x, 204, label, 14, muted, True)
    rect(24, 213, 310, 32, "#EAF0F6", 4)
    for x, title in zip((52, 112, 210, 303), ("场景", "步长", "高值 − 低值", "真值"), strict=True):
        text(x, 235, title, 14, ink, True)
    for x, (label, color) in zip(centers, COLORS, strict=True):
        rect(x-58, 213, 116, 32, color, 4)
        text(x, 235, label, 15, "#FFFFFF", True)
    for n, (q, cells) in enumerate(rows):
        y = 249 + 28*n
        if n % 2:
            rect(24, y, 310, 26, "#F2F6FA")
        high, low = q["operands"]
        text(52, y+18, f'{q["scene"]:02}', 14, muted)
        text(112, y+18, str(q["tick_step"]) + ("整" if q["position"] == "tick" else "半"), 14, muted)
        text(210, y+18, f"{high} − {low}", 15)
        text(303, y+18, q["expected"], 16, ink, True)
        for x, c, (name, _) in zip(centers, cells, COLORS, strict=True):
            ok, direct = c["correct"]["diff"], c["values"]["diff"]
            out.append(f'<g><title>{escape(q["question"])} · {name}图 · 求差{"对" if ok else "错"}</title>')
            rect(x-58, y, 116, 26, "#DEF3EA" if ok else "#FDEDE5", 3)
            text(x-15, y+18, direct if direct is not None else "—", 16, good if ok else bad, ok)
            dot(x+22, y+13, c["correct"]["high"])
            dot(x+38, y+13, c["correct"]["low"])
            out.append("</g>")
    rect(24, 934, 792, 94, "#EAF0F6", 5)
    for j, title in enumerate(("直接求差正确", "两个端点都读对", "两端读对但求差错")):
        y = 956 + 30*j
        text(38, y, title, 15, ink, True, "start")
        for i, x in enumerate(centers):
            column = (cells[i] for _, cells in rows)
            n = sum((c["correct"]["diff"], c["both_reads"],
                     c["both_reads"] and not c["correct"]["diff"])[j] for c in column)
            text(x, y, f"{n} / 24", 15, COLORS[i][1], True)
    text(24, 1059, "每张图分三次独立提问。端点读数只用于分析，求差按直接回答的整数和单位计分。", 15, muted, False, "start")
    out.append("</g></svg>")
    return ("\n".join(out) + "\n").encode("utf-8")
