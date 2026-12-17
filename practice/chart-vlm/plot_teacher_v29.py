"""Draw per-view changes, not a ranking or a release verdict."""

from html import escape


def svg(report):
    scenes, views, changes = report["scenes"], report["views"], report["comparisons"]
    if [s["scene"] for s in scenes] != list(range(1, 25)):
        raise ValueError("missing or reordered scenes")
    ink, muted, green, red = "#132F46", "#466078", "#006455", "#A63218"
    # Keys are (before, after), both strict direct-correctness flags.
    keys = {(False, True): ("gained", "新增", "+", "#AEEDDA", green),
            (True, False): ("lost", "失去", "−", "#FFD8C8", red),
            (True, True): ("kept", "保住", "=", "#DAE7FA", "#214F89"),
            (False, False): ("missed", "仍错", "·", "#EEF1F5", muted)}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="834" '
           'viewBox="0 0 840 834" role="img">',
           '<title>v29 同题求差对比</title>',
           '<desc>固定起点模型的读数分组。表格列出三组正确数，色块追踪对齐组逐图新增与失去的正确答案。</desc>',
           '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def text(x, y, value, size=15, color=ink, bold=False, anchor="middle"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                   f'font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    def box(x, y, w, h, color, radius=4):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    box(0, 0, 840, 834, "#FFFFFF", 0)
    text(24, 39, "起点已读对两端，训练后能否算对差值？", 24, ink, True, "start")
    text(816, 39, "v29  /  已见题诊断", 15, muted, False, "end")
    text(24, 72, "24 个场景各有蓝图和红图。先按起点模型能否同时读对高值和低值分组，三个模型都在同一组图上比较。",
         14, muted, False, "start")
    box(24, 95, 792, 45, ink)
    cols = (96, 218, 334, 453, 595, 743)
    labels = ("模型", "直接求差", "起点读对两端", "起点其余图", "自身读对两端", "两色求差均对")
    for x, title in zip(cols, labels, strict=True):
        text(x, 123, title, 14, "#FFFFFF", True)
    for j, (m, label) in enumerate((("parent", "起点 digit"), ("plain", "普通组 plain"), ("align", "对齐组 align"))):
        y = 166 + 38*j
        if j == 2:
            box(24, y-24, 792, 35, "#EAF2FC")
        values = [label] + [f'{views[k][m]["direct_correct"]} / {views[k][m]["n"]}'
                            for k in ("all", "parent_both", "parent_other")]
        values.extend((f'{views["all"][m]["both_reads"]} / 48',
                       f'{report["groups"]["all"][m]["both_correct"]} / 24'))
        for x, value in zip(cols, values, strict=True):
            text(x, y, value, 15, ink, j == 2)
    text(24, 280, "中间两列统计固定分组内的直接求差正确数。自身读数单独计分，手算结果不替代模型的回答。",
         14, muted, False, "start")

    text(24, 324, "对齐组新增了哪些正确答案，又失去了哪些？", 20, ink, True, "start")
    text(816, 324, "逐图计数，末行按场景计数", 14, muted, False, "end")
    for j, (baseline, name) in enumerate((("parent", "相对起点"), ("plain", "相对普通组"))):
        left = 24 + 402*j
        box(left, 343, 390, 34, "#EAF0F6")
        for dx, title in zip((73, 179, 260, 340), (name, "新增", "失去", "净变化"), strict=True):
            text(left+dx, 366, title, 15, ink, True)
        diff = changes[baseline+"_to_align"]
        for k, (key, label) in enumerate((("all", "全部图"), ("parent_both", "起点读对两端"),
                                          ("parent_other", "起点其余图"), ("both_colours", "两色均对"))):
            y, d = 400 + k*31, diff[key]
            if d["gained"]-d["lost"] != d["net"]:
                raise ValueError("net change mismatch")
            if k == 3:
                box(left, y-22, 390, 30, "#F3F6F9")
            text(left+73, y, label, 15)
            text(left+179, y, d["gained"], 16, green, True)
            text(left+260, y, d["lost"], 16, red, True)
            text(left+340, y, f'{d["net"]:+d}' if d["net"] else "0", 16, ink, True)

    text(24, 547, "逐图追踪直接求差", 20, ink, True, "start")
    for j, (_, name, mark, bg, fg) in enumerate(keys.values()):
        x = 440+96*j
        box(x, 525, 28, 27, bg)
        text(x+14, 545, mark, 19, fg, True)
        text(x+52, 545, name, 14)
    text(75, 582, "场景", 14, muted, True)
    for n in range(24):
        text(146+28.5*n, 582, f"{n+1:02}", 13, muted)
    for j, (baseline, label) in enumerate((("parent", "相对起点"), ("plain", "相对普通组"))):
        tally = {k: 0 for k in keys}
        for i, (v, color, tag) in enumerate((("a", "#184F79", "蓝"), ("b", "#913D26", "红"))):
            y = 592+81*j+36*i
            text(58, y+21, label, 14, ink)
            text(108, y+21, tag, 14, color, True)
            for n, s in enumerate(scenes):
                x = 133 + 28.5*n
                a, b = s[baseline][v], s["align"][v]
                status = (a["correct"]["diff"], b["correct"]["diff"])
                tally[status] += 1
                _, name, mark, bg, fg = keys[status]
                tip = (f'{s["scene"]:02} {tag}图 · 真值 {s["expected"]} · {name} · '
                       f'{a["values"]["diff"]} → {b["values"]["diff"]}')
                out.append(f'<g><title>{escape(tip)}</title>')
                box(x, y, 26, 31, bg)
                text(x+13, y+20, mark, 18, fg, True)
                if s["parent"][v]["both_reads"]:
                    box(x+5, y+26, 16, 2, ink, 1)
                out.append("</g>")
        if any(n != changes[baseline+"_to_align"]["all"][keys[k][0]] for k, n in tally.items()):
            raise ValueError("per-view changes do not match table")
    text(24, 779, "深色短线标出起点已读对两端的图。颜色和符号表示对齐组与该行基准相比，直接答案的正误变化。",
         14, muted, False, "start")
    text(24, 808, "求差和读数均要求整数与单位准确。图中使用 v28 旧题，仅供诊断，不参与选型或发布判断。",
         14, muted, False, "start")
    out.append("</g></svg>")
    return ("\n".join(out) + "\n").encode("utf-8")
